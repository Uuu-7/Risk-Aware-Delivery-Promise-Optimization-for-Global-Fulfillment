"""Sealed O5 final roles. Preparation and audit never train or predict."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .baseline_run import project_output, write_json
from .calibration import CalibrationSpec
from .contracts import ContractError, LABEL, check_features
from .data import iter_batches
from .evaluation import PROJECT_ROOT
from .final_protocol import seal_protocol
from .final_run import read_keys, verify_seal
from .frozen_run import canonical_hash
from .fusion_run import read_json
from .maturity_recovery import recovery_evidence
from .maturity_run import SPEC, calibration_window
from .profiling import sha256
from .quantile_features import RAW_COLUMNS
from .quantile_model import sample_fit
from .remaining_run import runtime
from .temporal import parse_time

PLAN = {"name":"o5_final_m14_mature21_v1", "as_of":"2026-09-21 00:00:00",
        "base_fit_cut":"2026-09-07 00:00:00", "training_maturity_days":14,
        "calibration_min_age_days":21, "apply_calibration":True, "policy":"Q90_Q97"}
AUDIT_COLUMNS = ("pkg_no", "lgs_company_nm", "issue_time", "sign_time", LABEL)
ROLES = ("fit_eligible", "fit_unavailable", "calibration", "calibration_unavailable", "unused")
FILES = ("fit_eligible", "fit_sample", "calibration_cohort", "calibration")
CODE_FILES = ("maturity_protocol.py", "maturity_run.py", "maturity_recovery.py", "final_protocol.py", "final_run.py",
    "ablation_model.py", "quantile_features.py", "quantile_model.py", "quantile_run.py", "calibration.py",
    "baseline_run.py", "contracts.py", "data.py", "evaluation.py", "profiling.py", "temporal.py", "frozen_run.py")


def plan_times(plan):
    if plan != PLAN or type(plan.get("apply_calibration")) is not bool:
        raise ContractError("O5 final v1 fixes dates, model and calibration; changes need a new protocol")
    as_of, fit_cut = pd.Timestamp(plan["as_of"]), pd.Timestamp(plan["base_fit_cut"])
    fit_issue_max = fit_cut-pd.Timedelta(days=14)
    cal_issue_max = as_of-pd.Timedelta(days=21)
    if not fit_issue_max < cal_issue_max < fit_cut < as_of:
        raise ContractError("Invalid isolated O5 final role boundaries")
    return as_of, fit_cut, fit_issue_max, cal_issue_max


def role_masks(frame, plan=PLAN):
    as_of, fit_cut, lower, upper = plan_times(plan)
    issue, sign = pd.to_datetime(frame.issue_time), pd.to_datetime(frame.sign_time)
    if issue.isna().any() or sign.isna().any(): raise ContractError("Invalid O5 role timestamps")
    old, cal = issue <= lower, (issue > lower) & (issue <= upper)
    masks = {"fit_eligible":old & (sign < fit_cut), "fit_unavailable":old & ~(sign < fit_cut),
        "calibration":cal & (sign < as_of), "calibration_unavailable":cal & ~(sign < as_of), "unused":~(old | cal)}
    if (np.stack([m.to_numpy() for m in masks.values()]).sum(axis=0) != 1).any():
        raise ContractError("O5 roles must partition source rows without overlap")
    return masks


def prepare_protocol(config_path):
    config_path = Path(config_path).resolve()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if (set(cfg) != {"data", "protocol", "training", "features", "run"} or
            set(cfg["data"]) != {"o5_summary", "p5_executor_lock", "chunk_size"} or
            set(cfg["run"]) != {"lock_file", "audit_dir", "final_output_dir", "submission"}):
        raise ContractError("Invalid O5 final protocol configuration")
    as_of, fit_cut, lower, upper = plan_times(cfg["protocol"])
    if type(cfg["data"]["chunk_size"]) is not int or cfg["data"]["chunk_size"] <= 0: raise ContractError("Invalid chunk size")
    source_path = project_output(cfg["data"]["o5_summary"])
    source = source_path.parent
    recovery = recovery_evidence(source)
    summary, status, receipt = [read_json(source/f"{n}.json") for n in ("summary", "status", "verification")]
    rlock = read_json(source/"recovery/protocol.json")
    parent = read_json(source/"protocol.json")
    pp = parent["payload"]
    if (canonical_hash(pp) != parent["payload_sha256"] or pp["spec"] != SPEC or
            summary["state"] != "complete" or status["state"] != "complete" or not summary["verification_passed"] or not receipt["passed"] or
            any(x["selected_development_candidate"] != "mature_cal" for x in (summary, status, receipt)) or
            not summary["mature_dominates_O3_both_windows"] or receipt["metric_records"] != 10 or
            receipt["recovery_payload_sha256"] != rlock["payload_sha256"] or
            any(summary[k] for k in ("model_training_performed", "frozen_evaluated", "test_predictions_generated", "P5_replaced"))):
        raise ContractError("Accepted recovered development-only O5 mature calibration required")
    original = read_json(source/"recovery/original_summary.json")
    for k in ("mean_A", "mature_mean_A", "original_cal_mean_A", "raw_mean_A", "O3_reference_mean_A", "selected_development_candidate"):
        if summary[k] != original[k]: raise ContractError("Recovery changed O5 selection evidence")
    p5path = project_output(cfg["data"]["p5_executor_lock"])
    p5 = verify_seal(read_json(p5path))
    if cfg["training"] != p5["config"]["training"] or cfg["features"] != p5["config"]["features"]:
        raise ContractError("O5 final must retain accepted model and preprocessing parameters")
    refs = {}
    def track(path, expected=None):
        value = sha256(path)
        if expected is not None and value != expected: raise ContractError(f"O5 final dependency changed: {path.name}")
        refs[str(path.relative_to(PROJECT_ROOT))] = value
    for n, digest in pp["references"].items(): track(project_output(n), digest)
    for n, digest in pp["code_sha256"].items(): track(PROJECT_ROOT/"src/f4_eta"/n, digest)
    for n, digest in summary["artifacts_sha256"].items(): track(source/n, digest)
    for n, digest in recovery["repair_code_sha256"].items(): track(project_output(n), digest)
    for n, digest in recovery["source_sha256"].items(): track(project_output(recovery["source"])/n, digest)
    for n, digest in p5["references"].items(): track(project_output(n), digest)
    for n, digest in p5["code_sha256"].items(): track(PROJECT_ROOT/"src/f4_eta"/n, digest)
    for path in (source_path, source/"status.json", source/"verification.json", source/"recovery/protocol.json",
            project_output(recovery["lock_file"]), p5path, config_path,
            PROJECT_ROOT/"scripts/o5_final_protocol.py", PROJECT_ROOT/"scripts/run_o5_final_role_audit.ps1"):
        track(path)
    enc = None
    for stat in pp["windows"]:
        directory = project_output(pp["control_models"])/stat["name"]/"no_dates_m14"
        model = read_json(directory/"model.json")
        enc = read_json(directory/"encoder.json")
        if (model["training"] != cfg["training"] or model["feature_params"] != cfg["features"] or
                model["ablation_include_day_index"] or enc["ablation_include_day_index"] or len(enc["feature_names"]) != 33):
            raise ContractError("O5 control differs from final raw m14 recipe")
        track(directory/"model.json")
        for n, digest in model["files"].items(): track(directory/n, digest)
    check_features(RAW_COLUMNS)
    raw = p5["raw_inputs"]
    if raw["train"]["sha256"] != pp["raw_train_sha256"] or project_output(raw["train"]["path"]) != project_output(pp["raw_train"]):
        raise ContractError("O5 raw training source differs from accepted P5 source")
    for info in raw.values():
        if project_output(info["path"]).stat().st_size != info["bytes"]: raise ContractError("Raw file size differs")
    if pp["runtime"] != runtime() or p5["runtime"] != runtime(): raise ContractError("O5 final runtime differs")
    profile = read_json(project_output(p5["config"]["data"]["profile_summary"]))
    if pd.Timestamp(profile["test"]["timestamps"]["issue_time"]["min"]) < as_of: raise ContractError("Test issue precedes protocol as-of")
    protected_summary = project_output(pp["protected_final_summary"])
    old_final = read_json(protected_summary)
    old_submission = project_output(old_final["submission"])
    track(protected_summary)
    track(old_submission, old_final["submission_sha256"])
    outputs = [project_output(cfg["run"][k]) for k in ("lock_file", "audit_dir", "final_output_dir", "submission")]
    protected = {project_output(n) for n in refs} | {project_output(v["path"]) for v in raw.values()}
    for i, a in enumerate(outputs):
        if any(a == b or a.is_relative_to(b) or b.is_relative_to(a) for b in outputs[i+1:]): raise ContractError("O5 outputs overlap")
        if any(a == b or a.is_relative_to(b) or b.is_relative_to(a) for b in protected): raise ContractError("O5 output overlaps protected evidence")
        if any(a.is_relative_to(b) or b.is_relative_to(a) for b in (source, protected_summary.parent, project_output(pp["source"]), project_output(pp["control_models"]), project_output(recovery["source"]))):
            raise ContractError("O5 output overlaps historical evidence directory")
    spec = CalibrationSpec("mature_cal", min_age_days=21, **SPEC["calibrator"])
    # Replay the development cohort transform at the final decision anchor.
    final_window = {"name":"o5_final", "purpose":"development", "fit_cut":str(fit_cut),
        "calibration_end":str(fit_cut+pd.Timedelta(days=7)), "validation_start":str(as_of), "validation_end":str(as_of+pd.Timedelta(days=7))}
    cw = calibration_window(final_window, "mature_cal")
    if cw.fit_cut != lower+pd.Timedelta(1, "ns") or cw.calibration_end != upper+pd.Timedelta(1, "ns"):
        raise ContractError("Final calibration boundaries differ from O5 development transform")
    payload = {"protocol_version":1, "config":cfg, "raw_inputs":raw, "runtime":runtime(),
        "roles":{"fit_issue_max_inclusive":str(lower), "fit_sign_before_exclusive":str(fit_cut),
            "calibration_issue_min_exclusive":str(lower), "calibration_issue_max_inclusive":str(upper),
            "calibration_sign_before_exclusive":str(as_of), "calibration_age_days":[21,28],
            "disjoint_from_all_eligible_fit_before_sampling":True, "new_blind_holdout":False},
        "model":{"raw_columns":list(RAW_COLUMNS), "derived_columns":enc["feature_names"], "target":"total_hours", "quantiles":[.5,.9,.97],
            "sample_weights":"none", "include_day_indices":False, "preprocessing_scope":"sampled fit only",
            "sample_rule":"numpy default_rng(seed), uniform without replacement, sorted source-row order"},
        "calibrator":asdict(spec), "calibration_window":final_window,
        "inference":{"base":"max(repaired_Q90,repaired_Q97-24)", "final":"max(base+frozen_offset,elapsed_hours,1e-6)",
            "unknown_provider":"bounded global target plus margin", "labels_or_events_as_features":False,
            "test_rows":raw["test"]["rows"], "submission_columns":["pkg_no","pred_hours"], "csv_floats":"round_trip; explicit blank numeric NA handling"},
        "selection":{"candidate":"raw_m14_total_hours_plus_mature_cal", "apply_calibration":True,
            "selected_before_final_calibration":True, "no_selection_or_tuning_from_final_calibration_scores":True,
            "no_O2_weights_O3_target_O4_history":True, "no_frozen_window_reuse":True, "dev_mean_A":summary["mature_mean_A"]},
        "fallback":{"path":str(old_submission.relative_to(PROJECT_ROOT)), "sha256":old_final["submission_sha256"],
            "rule":"Fail visibly and retain old P5; no identity fallback for empty/invalid calibration; no silent submission replacement"},
        "execution":{"role_audit_required":True, "executor_must_be_sealed_before_training":True,
            "refit_base_from_new_sample":True, "refit_calibrator_on_new_independent_cohort":True,
            "calibrator_frozen_before_test_inference":True, "full_test_model_and_calibrator_replay_required":True,
            "training_started":False, "calibration_fitted":False, "test_predictions_generated":False},
        "limitations":{"reused_development_windows":True, "known_label_selection_bias_remains":True,
            "calendar_shift_and_base_staleness_risk":True, "all_group_targets_not_guaranteed":True,
            "final_test_score_unknown":True, "not_all_available_training_rows_used":True},
        "references":refs, "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES}}
    return seal_protocol(outputs[0], payload)


def audit_roles(config_path):
    started = time.monotonic()
    lock = prepare_protocol(config_path)
    p = lock["payload"]
    cfg = p["config"]
    output = project_output(cfg["run"]["audit_dir"])
    if output.exists(): raise ContractError("O5 role audit exists; do not overwrite")
    for kind, info in p["raw_inputs"].items():
        print(f"O5 final role audit checking {kind} SHA256", flush=True)
        if sha256(project_output(info["path"])) != info["sha256"]: raise ContractError("Raw fingerprint differs before audit")
    output.mkdir(parents=True)
    write_json(output/"protocol.json", lock)
    write_json(output/"status.json", {"state":"running", "purpose":"role audit only"})
    counts = Counter({k:0 for k in (*ROLES, "source_rows")})
    providers = {k:Counter() for k in ROLES}
    try:
        for name in FILES:
            if name != "fit_sample": (output/f"{name}.csv").write_text("row_id,pkg_no\n", encoding="utf-8")
        for batch in iter_batches(project_output(p["raw_inputs"]["train"]["path"]), "train", columns=AUDIT_COLUMNS, chunk_size=cfg["data"]["chunk_size"]):
            offset = counts["source_rows"]
            for name in ("issue_time", "sign_time"): batch[name] = parse_time(batch[name])
            y = pd.to_numeric(batch[LABEL], errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(y) & (y > 0) & (y < 2160)).all(): raise ContractError("Invalid audit source labels")
            masks = role_masks(batch, cfg["protocol"])
            for role, mask in masks.items():
                counts[role] += int(mask.sum())
                providers[role].update(batch.loc[mask, "lgs_company_nm"].value_counts().to_dict())
            for name, mask in (("fit_eligible", masks["fit_eligible"]), ("calibration", masks["calibration"]),
                               ("calibration_cohort", masks["calibration"] | masks["calibration_unavailable"])):
                pd.DataFrame({"row_id":np.arange(offset,offset+len(batch))[mask.to_numpy()], "pkg_no":batch.loc[mask,"pkg_no"].to_numpy()}).to_csv(output/f"{name}.csv", mode="a", header=False, index=False)
            counts["source_rows"] += len(batch)
            if counts["source_rows"] % 1000000 == 0: print(f"O5 role audit scanned {counts['source_rows']:,} rows", flush=True)
        if counts["source_rows"] != p["raw_inputs"]["train"]["rows"] or min(counts["fit_eligible"],counts["calibration"]) == 0:
            raise ContractError("Empty final roles or wrong source rows")
        keys, cal, all_cal = [read_keys(output/f"{n}.csv") for n in ("fit_eligible", "calibration", "calibration_cohort")]
        if len(pd.Index(keys.pkg_no).intersection(all_cal.pkg_no)): raise ContractError("All-fit/calibration-cohort key overlap")
        if not cal.set_index("row_id").pkg_no.equals(all_cal.set_index("row_id").loc[cal.row_id,"pkg_no"]): raise ContractError("Known calibration not in cohort")
        sample = sample_fit(keys, cfg["training"]["max_train_rows"], cfg["training"]["seed"])
        sample.to_csv(output/"fit_sample.csv", index=False)
        pd.testing.assert_frame_equal(sample.reset_index(drop=True),read_keys(output/"fit_sample.csv"),check_dtype=False)
        for kind, info in p["raw_inputs"].items():
            if sha256(project_output(info["path"])) != info["sha256"]: raise ContractError(f"Raw {kind} changed during audit")
        denominator = counts["calibration"]+counts["calibration_unavailable"]
        availability = []
        for provider in sorted(set(providers["calibration"]) | set(providers["calibration_unavailable"])):
            known, unknown = providers["calibration"][provider], providers["calibration_unavailable"][provider]
            availability.append({"service_provider":provider,"known_rows":known,"unavailable_rows":unknown,"unavailable_fraction":unknown/(known+unknown)})
        pd.DataFrame(availability).to_csv(output/"calibration_availability.csv", index=False)
        summary = {"state":"complete", "purpose":"O5 final role audit only", "protocol_sha256":lock["payload_sha256"],
            "counts":dict(counts), "sample_rows":len(sample), "provider_counts":{k:dict(v) for k,v in providers.items()},
            "calibration_unavailable_fraction":counts["calibration_unavailable"]/denominator,
            "role_files_sha256":{f"{n}.csv":sha256(output/f"{n}.csv") for n in (*FILES,"calibration_availability")},
            "all_fit_calibration_cohort_key_overlap":0, "all_roles_checked_before_sampling":True,
            "raw_inputs_unchanged_during_audit":True, "calibration_enabled_in_future_executor":True,
            "training_started":False, "calibration_fitted":False, "test_predictions_generated":False,
            "independent_acceptance_performed":False, "elapsed_seconds":time.monotonic()-started}
        write_json(output/"summary.json", summary)
        write_json(output/"status.json", {"state":"complete", "training_started":False,"calibration_fitted":False,"test_predictions_generated":False})
        return summary
    except Exception as exc:
        write_json(output/"status.json", {"state":"failed", "error":str(exc)})
        raise
