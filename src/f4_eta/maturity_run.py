"""O5 independent older calibration cohorts; no model refit or test prediction."""

from dataclasses import replace
from pathlib import Path
import gc
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .baseline_run import project_output, write_json
from .calibration import CalibrationSpec, ResidualCalibrator
from .calibration_run import assert_scores
from .contracts import ContractError, LABEL
from .evaluation import PROJECT_ROOT
from .final_protocol import seal_protocol
from .final_run import read_float_csv, normalize
from .frozen_run import canonical_hash
from .fusion_run import read_json, load_window, score_aligned, SCORES
from .history_run import load_remaining_reference
from .profiling import sha256
from .quantile_features import RAW_COLUMNS, NUM_COLUMNS, raw_inputs
from .quantile_model import promise
from .quantile_run import load_parcels
from .remaining_run import runtime, write_scores
from .temporal import Window

SPEC = {"control": "raw_m14_total_hours", "mature_min_age_days": 21,
        "mature_issue_lower_exclusive": "fit_cut-14days", "known_sign": "strictly before validation_start",
        "calibrator": {"mode": "provider", "shrinkage": 1000, "min_count": 100,
                       "lower": 0.0, "upper": 48.0, "margin": 6.0},
        "original_min_age_days": 7, "no_training": True}
METHODS = ("raw", "original_cal", "mature_cal", "remaining_reference", "B2")
CODE_FILES = ("maturity_run.py", "calibration.py", "history_run.py", "remaining_run.py", "fusion_run.py",
              "ablation_model.py", "quantile_model.py", "quantile_features.py", "quantile_run.py",
              "calibration_run.py", "final_run.py", "final_protocol.py", "frozen_run.py", "baseline_run.py",
              "evaluation.py", "contracts.py", "profiling.py", "temporal.py", "data.py")


def prepare_maturity(config_path):
    config_path = Path(config_path).resolve()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(cfg) != {"data", "run"} or set(cfg["data"]) != {"previous_summary"} or set(cfg["run"]) != {"lock_file", "output_dir"}:
        raise ContractError("O5 fixes one calibration cohort comparison")
    previous_path = project_output(cfg["data"]["previous_summary"])
    prior = read_json(previous_path)
    lock = read_json(previous_path.parent/"protocol.json")
    p = lock["payload"]
    if (canonical_hash(p) != lock["payload_sha256"] or prior["state"] != "complete" or
            read_json(previous_path.parent/"status.json")["state"] != "complete" or
            not read_json(previous_path.parent/"verification.json")["passed"] or not prior["verification_passed"] or
            prior["frozen_evaluated"] or prior["test_predictions_generated"] or prior["P5_replaced"]):
        raise ContractError("O5 requires completed verified development-only O4")
    if read_json(project_output(p["config"]["run"]["lock_file"])) != lock:
        raise ContractError("O4 lock differs from execution snapshot")
    refs = {}
    def track(path, expected=None):
        digest = sha256(path)
        if expected is not None and digest != expected: raise ContractError(f"O5 dependency changed: {path.name}")
        refs[str(path.relative_to(PROJECT_ROOT))] = digest
    for name, digest in p["references"].items(): track(project_output(name), digest)
    for name, digest in p["code_sha256"].items(): track(PROJECT_ROOT/"src/f4_eta"/name, digest)
    for name, digest in prior["artifacts_sha256"].items(): track(previous_path.parent/name, digest)
    for path in (previous_path, previous_path.parent/"status.json", previous_path.parent/"verification.json",
                 project_output(p["config"]["run"]["lock_file"]), config_path,
                 PROJECT_ROOT/"scripts/run_o5_maturity.py", PROJECT_ROOT/"scripts/run_o5_maturity.ps1"):
        track(path)
    context = {k:p[k] for k in ("source", "windows", "raw_train", "raw_train_sha256", "chunk_size", "control_models", "runtime", "previous_directory", "protected_final_summary")}
    if runtime() != context["runtime"]: raise ContractError("O5 runtime differs from control")
    if len(p["windows"]) != 2 or any(w["purpose"] != "development" for w in p["windows"]): raise ContractError("O5 development windows only")
    for stat in p["windows"]: calibration_window(stat, "mature_cal")
    output = project_output(cfg["run"]["output_dir"])
    for protected in (previous_path.parent, project_output(p["source"]), project_output(p["control_models"]).parent,
                      project_output(p["previous_directory"]), project_output(p["protected_final_summary"]).parent):
        if output.is_relative_to(protected) or protected.is_relative_to(output): raise ContractError("O5 overlaps protected evidence")
    lockpath = project_output(cfg["run"]["lock_file"])
    if lockpath.is_relative_to(output) or lockpath in (previous_path, project_output(p["protected_final_summary"])):
        raise ContractError("O5 lock overlaps evidence")
    return seal_protocol(lockpath, {**context, "config":cfg, "spec":SPEC, "references":refs,
        "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
        "selection_rule":"raw/original_cal/mature_cal eligible only if both windows no worse than raw; lowest mean then worst; raw wins ties; O3 and B2 references only"})


def calibration_window(stat, candidate):
    w = Window.from_config(stat)
    if candidate == "original_cal": return w
    if candidate != "mature_cal": raise ContractError("Unknown calibration cohort")
    lower = w.fit_cut-pd.Timedelta(days=14)
    upper = w.validation_start-pd.Timedelta(days=21)
    if lower >= upper or upper >= w.fit_cut: raise ContractError("No isolated mature calibration interval")
    return replace(w, fit_cut=lower+pd.Timedelta(1, "ns"), calibration_end=upper+pd.Timedelta(1, "ns"))


def cohort(frame, stat, candidate):
    w = calibration_window(stat, candidate)
    issue = pd.to_datetime(frame.issue_time)
    sign = pd.to_datetime(frame.sign_time)
    if issue.isna().any() or sign.isna().any() or frame.pkg_no.duplicated().any(): raise ContractError("Invalid source cohort")
    selected = frame.loc[(issue >= w.fit_cut) & (issue < w.calibration_end)].copy().reset_index(drop=True)
    if selected.empty: raise ContractError("Calibration cohort empty")
    selected["known"] = selected.sign_time < w.validation_start
    audit = {"candidate":candidate, "issue_lower_inclusive":str(w.fit_cut), "issue_upper_exclusive":str(w.calibration_end),
             "as_of":str(w.validation_start), "cohort_rows":len(selected), "known_rows":int(selected.known.sum()),
             "unavailable_rows":int((~selected.known).sum()), "unavailable_fraction":float((~selected.known).mean()),
             "selection_bias_remaining":True}
    return selected, audit


def fit_calibrator(known, stat, candidate):
    w = calibration_window(stat, candidate)
    age = 21 if candidate == "mature_cal" else 7
    return ResidualCalibrator(CalibrationSpec(candidate, min_age_days=age, **SPEC["calibrator"])).fit(known, w)


def select_maturity(table):
    if (set(table.candidate) != set(METHODS) or table.window.nunique() != 2 or
            table.duplicated(["window", "candidate"]).any() or not table.groupby("candidate").size().eq(2).all()):
        raise ContractError("O5 requires five methods on two windows")
    raw = table[table.candidate.eq("raw")].set_index("window").A
    rows = []
    for name, group in table.groupby("candidate"):
        delta = group.set_index("window").A-raw
        rows.append({"candidate":name, **{k:float(group[k].mean()) for k in SCORES},
                     "worst_window_A":float(group.A.max()), "worst_delta_vs_raw":float(delta.max()),
                     "eligible":bool(name in METHODS[:3] and (delta <= 1e-8).all()), "prefer_raw":0 if name == "raw" else 1})
    rank = pd.DataFrame(rows).sort_values(["eligible", "A", "worst_window_A", "prefer_raw", "candidate"], ascending=[False, True, True, True, True]).reset_index(drop=True)
    return str(rank.iloc[0].candidate), rank


def run_maturity(config_path):
    started = time.monotonic()
    lock = prepare_maturity(config_path)
    p = lock["payload"]
    output = project_output(p["config"]["run"]["output_dir"])
    if output.exists(): raise ContractError("O5 output exists; verify instead of overwriting")
    trainpath = project_output(p["raw_train"])
    print("O5 checking raw fingerprint; fixed models reused, no training", flush=True)
    if sha256(trainpath) != p["raw_train_sha256"]: raise ContractError("Raw input changed")
    output.mkdir(parents=True)
    for name in ("metrics", "models", "predictions", "cohorts"): (output/name).mkdir()
    write_json(output/"protocol.json", lock)
    write_json(output/"status.json", {"state":"running"})
    try:
        full = load_parcels(trainpath, "train", p["chunk_size"])
        records, services, audits, availability = [], [], [], []
        for stat in p["windows"]:
            name = stat["name"]
            write_json(output/"status.json", {"state":"running", "stage":name})
            directory = project_output(p["control_models"])/name/"no_dates_m14"
            model = AblationBundle.load(directory)
            training_keys = read_float_csv(directory/"training_keys.csv").pkg_no
            cached, b2 = load_window(project_output(p["source"]), stat)
            candidates = [("raw", cached.base_hours.to_numpy())]
            for candidate in METHODS[1:3]:
                all_rows, audit = cohort(full, stat, candidate)
                if all_rows.pkg_no.isin(training_keys).any(): raise ContractError("Calibration overlaps actual training keys")
                known = all_rows.loc[all_rows.known].copy().reset_index(drop=True)
                if known.empty: raise ContractError("No available independent calibration labels")
                q, _ = model.predict(raw_inputs(known))
                known["base_hours"] = promise(q, "Q90_Q97")
                snapshot = all_rows.loc[:, ["pkg_no", "lgs_company_nm", "issue_time", "sign_time", "known"]].copy()
                snapshot[LABEL] = snapshot.pkg_no.map(known.set_index("pkg_no")[LABEL])
                snapshot["base_hours"] = snapshot.pkg_no.map(known.set_index("pkg_no").base_hours)
                snapshot.to_csv(output/"cohorts"/f"{name}.{candidate}.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
                probe = known.iloc[:2000].loc[:, ["pkg_no", *RAW_COLUMNS]].copy()
                for col in NUM_COLUMNS: probe[col] = probe[col].astype("float64")
                probe.to_csv(output/"predictions"/f"{name}.{candidate}.probe.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
                calibrator = fit_calibrator(known, stat, candidate)
                write_json(output/"models"/f"{name}.{candidate}.json", calibrator.to_dict())
                values, _ = calibrator.predict(cached.lgs_company_nm, cached.base_hours, cached.elapsed_hours)
                candidates.append((candidate, values))
                pd.DataFrame({"pkg_no":cached.pkg_no, "pred_hours":values}).to_csv(output/"predictions"/f"{name}.{candidate}.csv", index=False)
                audit.update(window=name, training_key_overlap=0, eligible_rows=calibrator.audit["eligible_rows"])
                audits.append(audit)
                by_provider = all_rows.groupby("lgs_company_nm", observed=True).known.agg(["size", "sum"]).reset_index().sort_values("lgs_company_nm", key=lambda s:s.astype("string"))
                for r in by_provider.to_dict("records"):
                    availability.append({"window":name, "candidate":candidate, "service_provider":str(r["lgs_company_nm"]),
                        "cohort_rows":int(r["size"]), "known_rows":int(r["sum"]), "unavailable_fraction":float(1-r["sum"]/r["size"])})
                print(f"O5 {name}/{candidate}: {len(known):,}/{len(all_rows):,} labels available", flush=True)
                del all_rows, known, snapshot, q
                gc.collect()
            candidates.extend((("remaining_reference", load_remaining_reference(p, name, cached)), ("B2", b2)))
            rows, groups = write_scores(output, name, cached, candidates)
            records.extend(rows); services.extend(groups)
            del model, cached
            gc.collect()
        del full
        if sha256(trainpath) != p["raw_train_sha256"]: raise ContractError("Raw input changed during O5")
        table = pd.DataFrame(records)
        selected, rank = select_maturity(table)
        table.to_csv(output/"experiment_metrics.csv", index=False)
        rank.to_csv(output/"development_ranking.csv", index=False)
        pd.DataFrame(services).to_csv(output/"service_metrics.csv", index=False)
        pd.DataFrame(availability).to_csv(output/"calibration_availability.csv", index=False)
        write_json(output/"cohort_audit.json", {"cohorts":audits})
        delta = table.copy()
        raw = table[table.candidate.eq("raw")].set_index("window")
        original = table[table.candidate.eq("original_cal")].set_index("window")
        for k in SCORES:
            delta[f"delta_{k}_vs_raw"] = delta[k]-delta.window.map(raw[k])
            delta[f"delta_{k}_vs_original_cal"] = delta[k]-delta.window.map(original[k])
        delta.to_csv(output/"paired_deltas.csv", index=False)
        mature = table[table.candidate.eq("mature_cal")].set_index("window").A
        o3 = table[table.candidate.eq("remaining_reference")].set_index("window").A
        summary = {"state":"pending_verification", "selected_development_candidate":selected,
            "mean_A":float(rank.iloc[0].A), "raw_mean_A":float(raw.A.mean()), "mature_mean_A":float(mature.mean()),
            "original_cal_mean_A":float(original.A.mean()), "O3_reference_mean_A":float(o3.mean()),
            "mature_dominates_O3_both_windows":bool((mature <= o3+1e-8).all()),
            "metric_records":len(records), "model_training_performed":False, "spec":SPEC,
            "frozen_evaluated":False, "test_predictions_generated":False, "P5_replaced":False,
            "artifacts_sha256":{str(f.relative_to(output)):sha256(f) for f in output.rglob("*") if f.is_file() and f.name != "status.json"}}
        write_json(output/"summary.json", summary)
        result = verify_maturity(output)
        summary.update(state="complete", verification_passed=result["passed"], total_elapsed_seconds=time.monotonic()-started)
        write_json(output/"summary.json", summary)
        write_json(output/"status.json", {"state":"complete", "verification_passed":True, "selected_development_candidate":selected})
        return summary
    except Exception as exc:
        write_json(output/"status.json", {"state":"failed", "error":str(exc)})
        raise


def verify_maturity(output):
    output = project_output(str(output))
    lock, summary = read_json(output/"protocol.json"), read_json(output/"summary.json")
    p = lock["payload"]
    if canonical_hash(p) != lock["payload_sha256"] or p["spec"] != SPEC or runtime() != p["runtime"]:
        raise ContractError("O5 protocol/runtime changed")
    if read_json(project_output(p["config"]["run"]["lock_file"])) != lock: raise ContractError("O5 lock differs")
    for name, digest in p["references"].items():
        if sha256(project_output(name)) != digest: raise ContractError(f"O5 dependency changed: {name}")
    for name, digest in p["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name) != digest: raise ContractError(f"O5 code changed: {name}")
    for name, digest in summary["artifacts_sha256"].items():
        if sha256(output/name) != digest: raise ContractError(f"O5 artifact changed: {name}")
    records, availability, audits = [], [], []
    for stat in p["windows"]:
        name = stat["name"]
        cached, b2 = load_window(project_output(p["source"]), stat)
        directory = project_output(p["control_models"])/name/"no_dates_m14"
        model = AblationBundle.load(directory)
        training_keys = read_float_csv(directory/"training_keys.csv").pkg_no
        candidates = [("raw", cached.base_hours.to_numpy())]
        for candidate in METHODS[1:3]:
            frame = read_float_csv(output/"cohorts"/f"{name}.{candidate}.csv")
            for col in (LABEL, "base_hours"):
                if not frame.loc[~frame.known, col].astype("string").eq("").all(): raise ContractError("O5 exports unavailable labels")
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame["issue_time"] = pd.to_datetime(frame.issue_time)
            frame["sign_time"] = pd.to_datetime(frame.sign_time)
            selected, audit = cohort(frame, stat, candidate)
            if len(selected) != len(frame) or frame.pkg_no.isin(training_keys).any() or not np.array_equal(frame.known, selected.known):
                raise ContractError("O5 cohort boundary, availability or isolation mismatch")
            known = frame.loc[frame.known].reset_index(drop=True)
            unknown = frame.loc[~frame.known]
            if not unknown[[LABEL, "base_hours"]].isna().all().all(): raise ContractError("O5 exports unavailable labels")
            calibrator = fit_calibrator(known, stat, candidate)
            if calibrator.to_dict() != read_json(output/"models"/f"{name}.{candidate}.json"): raise ContractError("O5 offsets do not replay")
            probe = read_float_csv(output/"predictions"/f"{name}.{candidate}.probe.csv")
            if tuple(probe.columns) != ("pkg_no", *RAW_COLUMNS) or not np.array_equal(probe.pkg_no, known.pkg_no.iloc[:2000]):
                raise ContractError("O5 model probe keys/schema mismatch")
            q, _ = model.predict(raw_inputs(normalize(probe, "test")))
            if not np.array_equal(promise(q, "Q90_Q97"), known.base_hours.iloc[:len(probe)]): raise ContractError("O5 saved base model probe differs")
            values, _ = calibrator.predict(cached.lgs_company_nm, cached.base_hours, cached.elapsed_hours)
            pred = read_float_csv(output/"predictions"/f"{name}.{candidate}.csv")
            if not np.array_equal(pred.pkg_no, cached.pkg_no) or not np.array_equal(pred.pred_hours, values): raise ContractError("O5 predictions do not replay")
            candidates.append((candidate, values))
            audit.update(window=name, training_key_overlap=0, eligible_rows=calibrator.audit["eligible_rows"])
            audits.append(audit)
            for r in selected.groupby("lgs_company_nm", observed=True).known.agg(["size", "sum"]).reset_index().sort_values("lgs_company_nm", key=lambda s:s.astype("string")).to_dict("records"):
                availability.append({"window":name, "candidate":candidate, "service_provider":str(r["lgs_company_nm"]),
                    "cohort_rows":int(r["size"]), "known_rows":int(r["sum"]), "unavailable_fraction":float(1-r["sum"]/r["size"])})
        candidates.extend((("remaining_reference", load_remaining_reference(p, name, cached)), ("B2", b2)))
        for candidate, values in candidates:
            metrics, groups = score_aligned(cached, values)
            assert_scores(metrics, read_json(output/"metrics"/f"{name}.{candidate}.json"))
            pd.testing.assert_frame_equal(groups, pd.read_csv(output/"metrics"/f"{name}.{candidate}.groups.csv"), check_dtype=False, rtol=1e-10, atol=1e-10)
            records.append({"window":name, "candidate":candidate, **{k:metrics[k] for k in SCORES}})
    if {"cohorts":audits} != read_json(output/"cohort_audit.json"): raise ContractError("O5 cohort audit differs")
    pd.testing.assert_frame_equal(pd.DataFrame(availability), pd.read_csv(output/"calibration_availability.csv"), check_dtype=False, rtol=1e-10, atol=1e-10)
    table = pd.DataFrame(records)
    saved = pd.read_csv(output/"experiment_metrics.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(table, saved.loc[:,table.columns], check_dtype=False, rtol=1e-10, atol=1e-10)
    selected, rank = select_maturity(table)
    if selected != summary["selected_development_candidate"]: raise ContractError("O5 selection does not replay")
    expected_means = {"mean_A":float(rank.iloc[0].A), "raw_mean_A":float(table[table.candidate.eq("raw")].A.mean()),
        "mature_mean_A":float(table[table.candidate.eq("mature_cal")].A.mean()),
        "original_cal_mean_A":float(table[table.candidate.eq("original_cal")].A.mean()),
        "O3_reference_mean_A":float(table[table.candidate.eq("remaining_reference")].A.mean())}
    if any(not np.isclose(summary[k], value, rtol=1e-10, atol=1e-8) for k,value in expected_means.items()):
        raise ContractError("O5 summary means differ")
    mature = table[table.candidate.eq("mature_cal")].set_index("window").A
    o3 = table[table.candidate.eq("remaining_reference")].set_index("window").A
    if (summary["mature_dominates_O3_both_windows"] != bool((mature <= o3+1e-8).all()) or summary["spec"] != SPEC or
            summary["model_training_performed"] or summary["frozen_evaluated"] or summary["test_predictions_generated"] or summary["P5_replaced"]):
        raise ContractError("O5 summary scope differs")
    pd.testing.assert_frame_equal(rank, pd.read_csv(output/"development_ranking.csv"), check_dtype=False, rtol=1e-10, atol=1e-10)
    delta = pd.read_csv(output/"paired_deltas.csv", float_precision="round_trip")
    for ref in ("raw", "original_cal"):
        anchor = table[table.candidate.eq(ref)].set_index("window")
        for k in SCORES: np.testing.assert_allclose(delta[f"delta_{k}_vs_{ref}"], delta[k]-delta.window.map(anchor[k]), rtol=1e-10, atol=1e-8)
    result = {"passed":True, "metric_records":len(records), "selected_development_candidate":selected,
        "scope":"Isolated point-in-time cohorts, censoring counts, refitted offsets, saved raw-model probes, predictions and scores replayed",
        "model_training_performed":False, "frozen_evaluated":False, "test_predictions_generated":False, "P5_replaced":False}
    write_json(output/"verification.json", result)
    return result
