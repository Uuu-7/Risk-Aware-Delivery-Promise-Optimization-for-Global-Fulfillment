"""P4 cached-prediction study. Only development windows enter this module."""

from dataclasses import asdict
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .baseline_run import load_role, project_output, write_json
from .calibration import ResidualCalibrator, controlled_specs
from .contracts import ContractError, LABEL
from .data import iter_batches
from .evaluation import PROJECT_ROOT, evaluate, read_prediction
from .profiling import sha256
from .temporal import Window, parse_time

SCORES = ("A", "B", "ME", "pen_ontime", "pen_severe", "mae")
RAW_COLUMNS = ("pkg_no", "lgs_company_nm", "pay_time", "issue_time", "sign_time", LABEL)
CODE_FILES = ("calibration.py", "calibration_run.py", "calibration_recovery.py", "baseline_run.py", "evaluation.py", "data.py", "temporal.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_saved_prediction(path):
    """Our CSVs store repr(float); read them without a second rounding step.

    Keep the historical source reader unchanged: its parsed values were the
    original experiment inputs. This reader is for our persisted snapshots.
    """
    frame = pd.read_csv(path, dtype={"pkg_no":"string"}, keep_default_na=False, float_precision="round_trip")
    if tuple(frame.columns) != ("pkg_no", "pred_hours"):
        raise ContractError("Prediction columns must be exactly pkg_no,pred_hours")
    return frame


def development_windows(manifest):
    windows = [s for s in manifest["windows"] if s["purpose"] == "development"]
    if len(windows) != 2 or len({s["name"] for s in windows}) != 2:
        raise ContractError("P4 requires exactly two existing development windows")
    for stat in windows:
        Window.from_config(stat)
    return windows


def assert_scores(actual, expected):
    for key in (*SCORES, "actual_mean"):
        if not np.isclose(actual[key], expected[key], rtol=1e-10, atol=1e-8):
            raise ContractError(f"Saved score does not replay: {key}")
    if actual["prediction"]["rows"] != expected["prediction"]["rows"]:
        raise ContractError("Saved score row count differs")


def read_base(data, path, expected_hash):
    if sha256(path) != expected_hash:
        raise ContractError("Cached quantile hash mismatch")
    q = pd.read_csv(path, dtype={"pkg_no":"string"}, keep_default_na=False)
    if tuple(q.columns) != ("pkg_no", "q50", "q90", "q97") or not np.array_equal(q.pkg_no, data.pkg_no):
        raise ContractError("Cached quantile schema/order/key mismatch")
    values = q[["q50", "q90", "q97"]].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all() or (np.diff(values, axis=1) < 0).any():
        raise ContractError("Invalid repaired quantiles")
    frame = data.copy()
    frame["base_hours"] = np.maximum(values[:, 1], values[:, 2]-24)
    frame["elapsed_hours"] = ((frame.issue_time - frame.pay_time).dt.total_seconds()/3600).clip(lower=0).fillna(0)
    if (frame.base_hours.to_numpy() + 1e-7 < frame.elapsed_hours.to_numpy()).any():
        raise ContractError("Cached promise precedes elapsed time")
    return frame


def score_prediction(frame, values):
    return evaluate(frame, pd.DataFrame({"pkg_no":frame.pkg_no, "pred_hours":values}))


def record_score(output, window, role, candidate, frame, values, diagnostic):
    metrics, groups = score_prediction(frame, values)
    metrics.update({"on_time_bad_providers":int((groups.on_time_rate < .90).sum()),
                    "severe_bad_providers":int((groups.severe_rate > .03).sum()), "inference":diagnostic})
    stem = f"{window}.{role}.{candidate}"
    write_json(output/"metrics"/f"{stem}.json", metrics)
    groups.to_csv(output/"metrics"/f"{stem}.groups.csv", index=False)
    return {"window":window, "role":role, "candidate":candidate,
            **{k:metrics[k] for k in SCORES}, "rows":len(frame),
            "prediction_mean":metrics["prediction"]["mean_hours"], "actual_mean":metrics["actual_mean"],
            "on_time_bad_providers":metrics["on_time_bad_providers"],
            "severe_bad_providers":metrics["severe_bad_providers"]}


def process_window(stat, roles, baseline_predictions, output):
    """All calibrators are frozen before this function scores any validation label."""
    window = Window.from_config(stat)
    if window.purpose != "development":
        raise ContractError("P4 cannot process frozen windows")
    models = []
    for spec in controlled_specs():
        model = ResidualCalibrator(spec).fit(roles["calibration"], window)
        path = output/"calibrators"/window.name/f"{spec.name}.json"
        write_json(path, model.to_dict())
        models.append(ResidualCalibrator.from_dict(read_json(path)))
    rows = []
    for role, frame in roles.items():
        frame.to_csv(output/"replay"/f"{window.name}.{role}.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
        for model in models:
            values, diagnostic = model.predict(frame.lgs_company_nm, frame.base_hours, frame.elapsed_hours)
            rows.append(record_score(output, window.name, role, model.spec.name, frame, values, diagnostic))
        baseline = baseline_predictions[role]
        # Official evaluator checks exact unique key set and joins safely.
        metrics, _ = evaluate(frame, baseline)
        aligned = frame[["pkg_no"]].merge(baseline, on="pkg_no", validate="one_to_one").pred_hours
        baseline.to_csv(output/"replay"/f"{window.name}.{role}.B2.csv", index=False)
        row = record_score(output, window.name, role, "B2", frame, aligned, {"cached_reference":True})
        if not np.isclose(row["A"], metrics["A"]):
            raise ContractError("B2 alignment mismatch")
        rows.append(row)
        print(f"P4 {window.name}/{role}: {len(models)} calibrators + B2 scored ({len(frame):,} rows)", flush=True)
    return rows


def rank_candidates(table):
    val = table[table.role.eq("validation")]
    expected = {s.name for s in controlled_specs()} | {"B2"}
    if set(val.candidate) != expected or val.window.nunique() != 2 or val.duplicated(["window", "candidate"]).any():
        raise ContractError("Incomplete two-window P4 comparison")
    if not val.groupby("candidate").size().eq(2).all():
        raise ContractError("Candidates must share both windows")
    raw = val[val.candidate.eq("raw")].set_index("window").A
    rows = []
    for name, group in val.groupby("candidate", sort=True):
        delta = group.set_index("window").A - raw
        rows.append({"candidate":name, **{k:float(group[k].mean()) for k in SCORES},
                     "worst_window_A":float(group.A.max()), "std_A":float(group.A.std(ddof=0)),
                     "worst_delta_vs_raw":float(delta.max()), "mean_delta_vs_raw":float(delta.mean()),
                     "eligible":bool(name != "B2" and (delta <= 1e-8).all()),
                     "prefer_raw_on_tie":0 if name == "raw" else 1})
    ranking = pd.DataFrame(rows).sort_values(["eligible", "A", "worst_window_A", "prefer_raw_on_tie", "candidate"],
                                           ascending=[False, True, True, True, True], kind="stable").reset_index(drop=True)
    return str(ranking.iloc[0].candidate), ranking


def read_replay(path):
    frame = pd.read_csv(path, dtype={"pkg_no":"string", "lgs_company_nm":"string"}, keep_default_na=False,
                        float_precision="round_trip")
    for c in ("issue_time", "sign_time", "pay_time"):
        frame[c] = parse_time(frame[c])
    return frame


def diagnostics(output, windows, selected):
    provider_rows, daily_rows, tail_rows, offset_rows = [], [], [], []
    for stat in windows:
        name = stat["name"]
        for spec in controlled_specs():
            model = ResidualCalibrator.from_dict(read_json(output/"calibrators"/name/f"{spec.name}.json"))
            identity = spec.mode == "none" or model.audit["empty_age_cohort_identity_fallback"]
            global_offset = 0.0 if identity else model._bound(model.global_target)
            offset_rows.append({"window":name, "candidate":spec.name, "provider":"__GLOBAL_FALLBACK__",
                                "count":model.audit["eligible_rows"], "weight":0.,
                                "target_hours":model.global_target, "offset_hours":global_offset})
            for provider, record in model.providers.items():
                offset_rows.append({"window":name, "candidate":spec.name, "provider":provider, **record,
                                    "offset_hours":record["offset_hours"] if spec.mode == "provider" else global_offset})
        raw_groups = pd.read_csv(output/"metrics"/f"{name}.validation.raw.groups.csv").set_index("service_provider")
        frame = read_replay(output/"replay"/f"{name}.validation.csv")
        for candidate in dict.fromkeys(("raw", selected, "B2")):
            group = pd.read_csv(output/"metrics"/f"{name}.validation.{candidate}.groups.csv")
            for record in group.to_dict("records"):
                g = record["service_provider"]
                record.update(window=name, candidate=candidate,
                              delta_pen_ontime_vs_raw=record["pen_ontime"]-float(raw_groups.loc[g,"pen_ontime"]),
                              delta_pen_severe_vs_raw=record["pen_severe"]-float(raw_groups.loc[g,"pen_severe"]))
                provider_rows.append(record)
            if candidate == "B2":
                pred = read_saved_prediction(output/"replay"/f"{name}.validation.B2.csv")
                values = frame[["pkg_no"]].merge(pred, on="pkg_no", validate="one_to_one").pred_hours.to_numpy()
            else:
                model = ResidualCalibrator.from_dict(read_json(output/"calibrators"/name/f"{candidate}.json"))
                values, _ = model.predict(frame.lgs_company_nm, frame.base_hours, frame.elapsed_hours)
            if candidate == selected:
                pd.DataFrame({"pkg_no":frame.pkg_no, "pred_hours":values}).to_csv(output/"predictions"/f"{name}.selected.csv", index=False)
            y = frame[LABEL].to_numpy(dtype=float)
            detail = pd.DataFrame({"date":frame.issue_time.dt.strftime("%Y-%m-%d"), "provider":frame.lgs_company_nm,
                                   "on_time":y<=values, "severe":y-values>24, "signed_error":values-y})
            daily = detail.groupby(["date", "provider"], sort=True).agg(count=("on_time","size"),
                         on_time_rate=("on_time","mean"), severe_rate=("severe","mean"), mean_signed_error=("signed_error","mean")).reset_index()
            daily["window"], daily["candidate"] = name, candidate
            daily_rows.extend(daily.to_dict("records"))
            cut = float(np.quantile(y, .99))
            tail = y >= cut
            tail_rows.append({"window":name, "candidate":candidate, "true_q99_hours":cut, "tail_rows":int(tail.sum()),
                              "tail_on_time_rate":float((y[tail]<=values[tail]).mean()),
                              "tail_severe_rate":float((y[tail]-values[tail]>24).mean())})
    pd.DataFrame(provider_rows).to_csv(output/"service_metrics.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(output/"daily_stability.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(output/"tail_diagnostics.csv", index=False)
    offsets = pd.DataFrame(offset_rows)
    offsets.to_csv(output/"calibration_offsets.csv", index=False)
    stability = offsets.groupby(["candidate", "provider"], sort=True).agg(
        windows=("window","nunique"), min_count=("count","min"), min_offset=("offset_hours","min"),
        max_offset=("offset_hours","max")).reset_index()
    stability["offset_range_hours"] = stability.max_offset-stability.min_offset
    stability.to_csv(output/"offset_stability.csv", index=False)


def run_calibration(config_path):
    started = time.monotonic()
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    d = config["data"]
    if set(config) != {"data", "run"} or type(d["chunk_size"]) is not int or d["chunk_size"] <= 0:
        raise ContractError("Invalid P4 plan")
    output = project_output(config["run"]["output_dir"])
    if output.exists():
        raise ContractError("P4 output already exists; verify it or use a fresh output_dir")
    source_path, p1_path = project_output(d["ablation_summary"]), project_output(d["split_manifest"])
    source, p1 = read_json(source_path), read_json(p1_path)
    verification_path = source_path.parent/"verification.json"
    verification = read_json(verification_path)
    if (source["state"] != "complete" or p1["state"] != "complete" or source["smoke_only"] or not verification["passed"] or verification["smoke_only"] or
            source["frozen_evaluated"] or source["test_predictions_generated"] or
            verification["best_development_candidate"] != source["best_development_candidate"] or
            source["best_development_candidate"]["variant"] != "no_dates_m14" or
            source["best_development_candidate"]["policy"] != "Q90_Q97"):
        raise ContractError("Verified development m14/Q90_Q97 source required")
    windows = development_windows(p1)
    if sha256(p1_path) != source["reference_sha256"].get(str(p1_path.relative_to(PROJECT_ROOT))):
        raise ContractError("P1 differs from the development source")
    for name, digest in source["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name) != digest:
            raise ContractError(f"P3 source changed: {name}")
    references = {}
    def track(path, expected=None):
        value = sha256(path)
        if expected is not None and value != expected:
            raise ContractError(f"Source hash mismatch: {path.name}")
        references[str(path.relative_to(PROJECT_ROOT))] = value
        return value
    for path in (source_path, p1_path, verification_path, Path(config_path).resolve(), PROJECT_ROOT/"tools/score.py"):
        track(path)
    train_path = project_output(d["train"])
    print("P4 checking raw input fingerprint; then reading only key/provider/times/label", flush=True)
    if track(train_path, source["input_sha256"]) != p1["inputs"]["train"]["sha256"]:
        raise ContractError("P1/source raw input mismatch")
    v1_path = project_output(source["config"]["data"]["v1_summary"])
    track(v1_path, source["reference_sha256"][str(v1_path.relative_to(PROJECT_ROOT))])
    v1 = v1_path.parent
    for stat in windows:
        for role in ("calibration", "validation"):
            track(project_output(stat["roles"][role]["path"]), stat["roles"][role]["sha256"])
            stem = f"{stat['name']}.no_dates_m14.{role}"
            diagpath = source_path.parent/"metrics"/f"{stem}.diagnostics.json"
            track(diagpath)
            track(source_path.parent/"predictions"/f"{stem}.quantiles.csv", read_json(diagpath)["quantile_file_sha256"])
            track(source_path.parent/"metrics"/f"{stem}.Q90_Q97.metrics.json")
            for suffix in ("metrics.json", "pred.csv"):
                path = v1/f"{stat['name']}.{role}.B2_hierarchy.{suffix}"
                expected = source["reference_sha256"][str(path.relative_to(PROJECT_ROOT))] if suffix == "metrics.json" else None
                track(path, expected)
    output.mkdir(parents=True)
    for directory in ("metrics", "replay", "predictions"):
        (output/directory).mkdir()
    protocol = {"config":config, "specs":[asdict(s) for s in controlled_specs()], "windows":windows,
                "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
                "reference_sha256":references, "raw_input_path":str(train_path.relative_to(PROJECT_ROOT)),
                "selection_rule":"Lowest mean validation A among candidates no worse than raw in EACH development window; ties prefer raw; B2 reference only",
                "frozen_evaluated":False, "test_predictions_generated":False,
                "independent_acceptance_pending":True}
    write_json(output/"protocol.json", protocol)
    write_json(output/"status.json", {"state":"running", "stage":"loading"})
    try:
        parts = []
        for batch in iter_batches(train_path, "train", columns=RAW_COLUMNS, chunk_size=d["chunk_size"]):
            for c in ("issue_time", "sign_time", "pay_time"):
                batch[c] = parse_time(batch[c])
            batch[LABEL] = pd.to_numeric(batch[LABEL], errors="coerce")
            parts.append(batch)
        frame = pd.concat(parts, ignore_index=True)
        del parts
        y = frame[LABEL].to_numpy(dtype=float)
        if not (np.isfinite(y) & (y > 0) & (y < 2160)).all() or frame[["issue_time", "sign_time"]].isna().any().any():
            raise ContractError("Source truth/time contract failed")
        frame.lgs_company_nm = frame.lgs_company_nm.astype("category")
        rows, cohort_rows, unknown_rows = [], [], []
        for stat in windows:
            name, window = stat["name"], Window.from_config(stat)
            write_json(output/"status.json", {"state":"running", "stage":name})
            available = window.masks(frame.issue_time, frame.sign_time)
            cohort = (frame.issue_time >= window.fit_cut) & (frame.issue_time < window.calibration_end)
            counts = pd.DataFrame({"provider":frame.loc[cohort,"lgs_company_nm"],
                                   "available":available["calibration"][cohort]})
            for provider, group in counts.groupby("provider", observed=True):
                n, observed = len(group), int(group.available.sum())
                cohort_rows.append({"window":name, "provider":str(provider), "cohort_rows":n,
                                    "available_rows":observed, "unavailable_rows":n-observed,
                                    "unavailable_fraction":(n-observed)/n})
            roles, baselines = {}, {}
            for role in ("calibration", "validation"):
                data = load_role(frame, stat, role)
                stem = f"{name}.no_dates_m14.{role}"
                diag = read_json(source_path.parent/"metrics"/f"{stem}.diagnostics.json")
                roles[role] = read_base(data, source_path.parent/"predictions"/f"{stem}.quantiles.csv", diag["quantile_file_sha256"])
                actual, _ = score_prediction(roles[role], roles[role].base_hours)
                assert_scores(actual, read_json(source_path.parent/"metrics"/f"{stem}.Q90_Q97.metrics.json"))
                baselines[role] = read_prediction(v1/f"{name}.{role}.B2_hierarchy.pred.csv")
                actual, _ = evaluate(data, baselines[role])
                assert_scores(actual, read_json(v1/f"{name}.{role}.B2_hierarchy.metrics.json"))
                unknown_rows.extend({"window":name, "role":role, "feature":k, "unknown_rows":v, "rows":len(data)}
                                    for k,v in diag["unknown_category_counts"].items())
            rows.extend(process_window(stat, roles, baselines, output))
            del roles, baselines
        del frame
        pd.DataFrame(cohort_rows).to_csv(output/"calibration_availability.csv", index=False)
        pd.DataFrame(unknown_rows).to_csv(output/"unknown_category_counts.csv", index=False)
        table = pd.DataFrame(rows)
        table.to_csv(output/"experiment_metrics.csv", index=False)
        selected, ranking = rank_candidates(table)
        ranking.to_csv(output/"development_ranking.csv", index=False)
        val = table[table.role.eq("validation")]
        anchor = val[val.candidate.eq("raw")].set_index("window")
        deltas = val.copy()
        for key in SCORES:
            deltas[f"delta_{key}_vs_raw"] = deltas[key] - deltas.window.map(anchor[key])
        deltas.to_csv(output/"paired_deltas.csv", index=False)
        diagnostics(output, windows, selected)
        summary = {"state":"complete", "config":config, "selected_candidate":selected,
                   "selected_spec":asdict(next(s for s in controlled_specs() if s.name == selected)),
                   "mean_validation_A":float(ranking.iloc[0].A), "worst_validation_A":float(ranking.iloc[0].worst_window_A),
                   "raw_mean_A":float(anchor.A.mean()), "B2_mean_A":float(val[val.candidate.eq("B2")].A.mean()),
                   "calibration_improves_both_windows":bool((val[val.candidate.eq(selected)].set_index("window").A < anchor.A-1e-8).all()),
                   "development_windows":[s["name"] for s in windows],
                   "candidate_count":len(controlled_specs()), "metric_records":len(rows),
                   "frozen_evaluated":False, "test_predictions_generated":False, "final_model_retrained":False,
                   "independent_acceptance_pending":True, "selection_scope":"development exploration only; previously consumed frozen window is not a new holdout",
                   "elapsed_seconds":time.monotonic()-started}
        summary["output_sha256"] = {str(p.relative_to(output)):sha256(p) for p in output.rglob("*") if p.is_file() and p.name != "status.json"}
        write_json(output/"summary.json", summary)
        verification = verify_calibration(output)
        write_json(output/"status.json", {"state":"complete", "selected_candidate":selected, "verification_passed":verification["passed"]})
        return summary
    except Exception as exc:
        write_json(output/"status.json", {"state":"failed", "error":str(exc)})
        raise


def verify_calibration(output):
    """Replay every saved candidate without retraining or rescanning raw input."""
    output = project_output(str(output))
    summary, protocol = read_json(output/"summary.json"), read_json(output/"protocol.json")
    for name, digest in summary["output_sha256"].items():
        if sha256(output/name) != digest:
            raise ContractError(f"P4 artifact changed: {name}")
    for name, digest in protocol["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name) != digest:
            raise ContractError(f"P4 code changed: {name}")
    for name, digest in protocol["reference_sha256"].items():
        if name != protocol["raw_input_path"] and sha256(project_output(name)) != digest:
            raise ContractError(f"P4 dependency changed: {name}")
    if summary["frozen_evaluated"] or summary["test_predictions_generated"]:
        raise ContractError("P4 must remain development-only")
    records = []
    for stat in protocol["windows"]:
        if stat["purpose"] != "development":
            raise ContractError("Unexpected frozen window in replay")
        name, window = stat["name"], Window.from_config(stat)
        calibration = read_replay(output/"replay"/f"{name}.calibration.csv")
        models = {}
        for spec in controlled_specs():
            saved = read_json(output/"calibrators"/name/f"{spec.name}.json")
            fitted = ResidualCalibrator(spec).fit(calibration, window)
            if fitted.to_dict() != saved:
                raise ContractError("Calibrator cannot be reproduced from independent labels")
            models[spec.name] = fitted
        for role in ("calibration", "validation"):
            frame = calibration if role == "calibration" else read_replay(output/"replay"/f"{name}.{role}.csv")
            if len(frame) != stat["roles"][role]["rows"] or not window.masks(frame.issue_time, frame.sign_time)[role].all():
                raise ContractError("Replay time role/count mismatch")
            for candidate in [*models, "B2"]:
                if candidate == "B2":
                    pred = read_saved_prediction(output/"replay"/f"{name}.{role}.B2.csv")
                    metrics, groups = evaluate(frame, pred)
                else:
                    values, _ = models[candidate].predict(frame.lgs_company_nm, frame.base_hours, frame.elapsed_hours)
                    metrics, groups = score_prediction(frame, values)
                    if role == "validation" and candidate == summary["selected_candidate"]:
                        selected_file = read_saved_prediction(output/"predictions"/f"{name}.selected.csv")
                        aligned = frame[["pkg_no"]].merge(selected_file, on="pkg_no", validate="one_to_one")
                        if len(selected_file) != len(frame) or len(aligned) != len(frame) or not np.allclose(values, aligned.pred_hours, rtol=1e-12, atol=1e-10):
                            raise ContractError("Selected prediction file does not replay")
                stem = f"{name}.{role}.{candidate}"
                saved = read_json(output/"metrics"/f"{stem}.json")
                assert_scores(metrics, saved)
                expected = pd.read_csv(output/"metrics"/f"{stem}.groups.csv")
                pd.testing.assert_frame_equal(groups, expected, check_dtype=False, rtol=1e-10, atol=1e-10)
                records.append({"window":name, "role":role, "candidate":candidate, **{k:metrics[k] for k in SCORES}})
    table = pd.DataFrame(records)
    stored = pd.read_csv(output/"experiment_metrics.csv")
    if len(stored) != len(table) or not np.allclose(stored[list(SCORES)], table[list(SCORES)], rtol=1e-10, atol=1e-8):
        raise ContractError("Experiment table does not replay")
    selected, _ = rank_candidates(table)
    if selected != summary["selected_candidate"] or protocol["specs"] != [asdict(s) for s in controlled_specs()]:
        raise ContractError("Selection/plan does not replay")
    result = {"passed":True, "metric_records":len(records), "selected_candidate":selected,
              "scope":"All calibrators refitted from saved independent calibration labels; all official scores/groups replayed; input hashes verified at run time, no new raw scan",
              "frozen_evaluated":False, "test_predictions_generated":False}
    write_json(output/"verification.json", result)
    return result
