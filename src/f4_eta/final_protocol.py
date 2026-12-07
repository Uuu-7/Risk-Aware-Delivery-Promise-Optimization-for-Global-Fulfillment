"""P5 precommitted final-fit roles; preparation/audit never train or predict."""

from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import tomllib

import numpy as np
import pandas as pd

from .baseline_run import project_output, write_json
from .calibration import controlled_specs
from .contracts import ContractError, LABEL, check_features
from .data import iter_batches
from .evaluation import PROJECT_ROOT
from .frozen_run import canonical_hash, exclusive_json
from .profiling import sha256
from .quantile_features import RAW_COLUMNS
from .quantile_model import sample_fit
from .temporal import parse_time

FIXED_PLAN = {
    "name":"p5_final_m14_raw_v1", "as_of":"2026-09-21 00:00:00", "maturity_days":14,
    "calibration_start":"2026-09-08 00:00:00", "calibration_end":"2026-09-14 00:00:00",
    "calibration_min_age_days":7, "default_model":"no_dates_m14", "policy":"Q90_Q97",
    "apply_calibration":False, "optional_calibrator":"provider_k1000_nonnegative_s6",
}
FALLBACK_SHA256 = "024a34cbcbe5566e72ef6a77b213c13e9a848e4f7a7c0e0f777f895ace4eefbd"
CODE_FILES = ("final_protocol.py", "ablation_model.py", "ablation_run.py", "quantile_features.py", "quantile_model.py",
              "quantile_run.py", "calibration.py", "baseline_run.py", "data.py", "contracts.py", "evaluation.py", "temporal.py",
              "frozen_run.py", "profiling.py")
AUDIT_COLUMNS = ("pkg_no", "lgs_company_nm", "issue_time", "sign_time", LABEL)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_plan(plan):
    if plan != FIXED_PLAN or type(plan.get("apply_calibration")) is not bool:
        raise ContractError("P5 v1 fixes raw m14, dates and parameters; changes require a new protocol version")
    cut = pd.Timestamp(plan["as_of"])
    mature = cut-pd.Timedelta(days=plan["maturity_days"])
    start, end = pd.Timestamp(plan["calibration_start"]), pd.Timestamp(plan["calibration_end"])
    if not (mature < start < end <= cut-pd.Timedelta(days=plan["calibration_min_age_days"])):
        raise ContractError("Final fit and independent calibration times overlap or lack maturity")
    return cut, mature, start, end


def final_role_masks(frame, plan):
    cut, mature, start, end = validate_plan(plan)
    issue, sign = pd.to_datetime(frame.issue_time), pd.to_datetime(frame.sign_time)
    if issue.isna().any() or sign.isna().any():
        raise ContractError("Invalid final role timestamps")
    known = sign < cut
    old = issue <= mature
    cohort = (issue >= start) & (issue < end)
    masks = {"fit_eligible":old & known, "calibration":cohort & known,
             "fit_unavailable":old & ~known, "calibration_unavailable":cohort & ~known}
    if (masks["fit_eligible"] & masks["calibration"]).any():
        raise ContractError("Fit/calibration leakage")
    return masks


def seal_protocol(path, payload):
    lock = {"format_version":1,"payload":payload,"payload_sha256":canonical_hash(payload)}
    if path.exists():
        if read_json(path) != lock:
            raise ContractError("Existing final protocol differs; do not overwrite a locked plan")
    else:
        exclusive_json(path,lock)
    return lock


def prepare_final_protocol(config_path):
    config_path = Path(config_path).resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(config) != {"data", "protocol", "training", "features", "run"}:
        raise ContractError("Invalid P5 sections")
    cut, mature, _, _ = validate_plan(config["protocol"])
    d, run = config["data"], config["run"]
    if type(d["chunk_size"]) is not int or d["chunk_size"] <= 0:
        raise ContractError("Invalid chunk size")
    paths = {name:project_output(d[name]) for name in
             ("split_manifest", "profile_summary", "ablation_summary", "frozen_summary", "p4_summary")}
    p1, profile, source, frozen, p4 = [read_json(paths[k]) for k in paths]
    p4_dir, frozen_dir = paths["p4_summary"].parent, paths["frozen_summary"].parent
    p4_status, p4_verified = read_json(p4_dir/"status.json"), read_json(p4_dir/"verification.json")
    frozen_verified = read_json(frozen_dir/"verification.json")
    if (any(s["state"] != "complete" for s in (p1,profile,source,frozen,p4,p4_status)) or
            not p4_verified["passed"] or not frozen_verified["passed"] or source["smoke_only"] or
            p4["selected_candidate"] != FIXED_PLAN["optional_calibrator"] or
            p4_verified["selected_candidate"] != p4["selected_candidate"] or
            not p4["independent_acceptance_pending"] or p4["frozen_evaluated"] or p4["test_predictions_generated"] or
            frozen["candidate"] != {"variant":"no_dates_m14","policy":"Q90_Q97","maturity_days":14} or
            not frozen["comparison"]["beats_baseline"]):
        raise ContractError("P5 requires accepted frozen raw m14 and verified development-only P4 evidence")
    if config["training"] != source["config"]["training"] or config["features"] != source["config"]["features"]:
        raise ContractError("P5 must retain the accepted training/feature parameters")
    references = {}
    def track(path, expected=None):
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ContractError(f"Reference changed: {path.name}")
        references[str(path.relative_to(PROJECT_ROOT))] = digest
        return digest
    for path in [config_path, *paths.values(), p4_dir/"status.json", p4_dir/"verification.json", frozen_dir/"verification.json",
                 PROJECT_ROOT/"requirements-p3.lock.txt", PROJECT_ROOT/"requirements.lock.txt", PROJECT_ROOT/"tools/score.py"]:
        track(path)
    track(paths["split_manifest"],source["reference_sha256"][str(paths["split_manifest"].relative_to(PROJECT_ROOT))])
    for name,digest in source["code_sha256"].items():
        track(PROJECT_ROOT/"src/f4_eta"/name,digest)
    p4_protocol = read_json(p4_dir/"protocol.json")
    for name,digest in p4_protocol["code_sha256"].items():
        track(PROJECT_ROOT/"src/f4_eta"/name,digest)
    for filename in ("protocol.json", "development_ranking.csv", "experiment_metrics.csv", "paired_deltas.csv", "service_metrics.csv"):
        track(p4_dir/filename,p4["output_sha256"][filename])
    model_dir = project_output(frozen["model_dir"])
    track(model_dir/"model.json",frozen["model_sha256"])
    model = read_json(model_dir/"model.json")
    for filename,digest in model["files"].items():
        track(model_dir/filename,digest)
    encoder = read_json(model_dir/"encoder.json")
    if len(encoder["feature_names"]) != 33 or encoder["ablation_include_day_index"]:
        raise ContractError("Accepted 33-feature no-date model required")
    check_features(RAW_COLUMNS)
    raw_inputs = {}
    for kind in ("train", "test"):
        path = project_output(d[kind])
        info = p1["inputs"][kind]
        if (path.stat().st_size != info["bytes"] or info["sha256"] != profile["inputs"][kind]["sha256"] or
                (kind == "train" and info["sha256"] != source["input_sha256"])):
            raise ContractError("Raw input metadata differs from accepted P1/source")
        raw_inputs[kind] = {"path":str(path.relative_to(PROJECT_ROOT)),"bytes":info["bytes"],
                            "sha256":info["sha256"],"rows":profile[kind]["rows"]}
    if pd.Timestamp(profile["test"]["timestamps"]["issue_time"]["min"]) < cut:
        raise ContractError("Test decisions precede final as-of cutoff")
    fallback = project_output(run["fallback"])
    track(fallback,FALLBACK_SHA256)
    for name in ("lock_file", "audit_dir", "final_output_dir", "submission"):
        project_output(run[name])
    outputs = [project_output(run[k]) for k in ("lock_file","audit_dir","final_output_dir","submission")]
    protected = {project_output(d[k]) for k in ("train","test")} | {fallback} | set(paths.values())
    if len(set(outputs)) != len(outputs) or any(p in protected for p in outputs):
        raise ContractError("Protocol output collides with protected inputs")
    if any(a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(outputs) for b in outputs[i+1:]):
        raise ContractError("Protocol output directories/files must be separate")
    for name in ("audit_dir", "final_output_dir"):
        directory = project_output(run[name])
        if any(path.is_relative_to(directory) for path in protected):
            raise ContractError("Output directory contains protected evidence")
    issue_path = paths["profile_summary"].parent/"train_by_issue_date.csv"
    track(issue_path)
    dates = pd.read_csv(issue_path, dtype={"group":"string"})
    tail = dates[dates['group'].ge("2026-09-22")]
    optional = next(s for s in controlled_specs() if s.name == FIXED_PLAN["optional_calibrator"])
    from dataclasses import asdict
    payload = {"protocol_version":1,"config":config,"raw_inputs":raw_inputs,
               "roles":{"fit_rule":"issue_time <= mature_issue_cut AND sign_time < as_of",
                        "mature_issue_cut":str(mature),"calibration_rule":"start <= issue_time < end AND sign_time < as_of; disjoint from ALL eligible fit rows before sampling",
                        "calibration_is_independent_of_base_fit":True,"calibration_is_new_blind_holdout":False},
               "model":{"raw_columns":list(RAW_COLUMNS),"derived_columns":encoder["feature_names"],"quantiles":[.5,.9,.97],
                        "promise":"max(repaired_Q90, repaired_Q97-24)","preprocessing_fit_scope":"sampled base-fit rows only",
                        "sample_rule":"numpy default_rng(seed), uniform without replacement, sorted source-row order; at most 1,000,000"},
               "optional_calibrator":asdict(optional),
               "selection":{"selected":"raw_m14","calibration_enabled":False,
                            "reason":"P4 gain is development-only; no representative unused holdout is available",
                            "no_selection_from_final_calibration_scores":True,"no_reused_frozen_acceptance":True,
                            "future_calibration_requires_new_evidence_and_protocol":True},
               "fallback":{"path":str(fallback.relative_to(PROJECT_ROOT)),"sha256":FALLBACK_SHA256,
                           "rule":"If final fit/inference/contracts fail, record failure; retain existing B2 artifact, never silently publish it as m14"},
               "limitations":{"late_issue_rows_from_2026_09_22":int(tail['count'].sum()),
                              "late_issue_cohort_is_not_a_representative_new_holdout":True,
                              "calibration_label_availability_bias_remains":True,
                              "not_all_officially_permitted_rows_are_used":True,
                              "final_refit_score_not_yet_measured":True},
               "runtime":{"python":platform.python_version(), **{name:version(name) for name in ("numpy","pandas","lightgbm","scipy")}},
               "references":references,"code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
               "execution":{"raw_fingerprints_must_be_verified_before_role_audit":True,
                            "role_audit_required_before_training":True,"training_executor_code_must_be_sealed_before_training":True,
                            "artifact_float_reading":"round_trip for owned persisted predictions and replay snapshots",
                            "final_score_and_peak_memory_not_yet_measured":True,
                            "expected_test_rows":raw_inputs["test"]["rows"],"submission_columns":["pkg_no","pred_hours"],
                            "training_started":False,"test_predictions_generated":False}}
    lock_path = project_output(run["lock_file"])
    return seal_protocol(lock_path,payload)


def audit_final_roles(config_path):
    started = time.monotonic()
    lock = prepare_final_protocol(config_path)
    p = lock["payload"]
    config = p["config"]
    output = project_output(config["run"]["audit_dir"])
    if output.exists():
        raise ContractError("Role audit directory exists; do not overwrite role evidence")
    for kind,info in p["raw_inputs"].items():
        print(f"P5 role audit checking {kind} SHA256",flush=True)
        if sha256(project_output(info["path"])) != info["sha256"]:
            raise ContractError(f"Raw {kind} fingerprint changed")
    output.mkdir(parents=True)
    write_json(output/"status.json",{"state":"running","purpose":"role audit only; no training"})
    counts = Counter()
    providers = {k:Counter() for k in ("fit_eligible","calibration","fit_unavailable","calibration_unavailable")}
    try:
        # Persist only keys/row IDs. Targets/events remain audit inputs, never features.
        for role in ("fit_eligible","calibration"):
            (output/f"{role}.csv").write_text("row_id,pkg_no\n",encoding="utf-8")
        for batch in iter_batches(project_output(config["data"]["train"]),"train",columns=AUDIT_COLUMNS,chunk_size=config["data"]["chunk_size"]):
            offset = counts["source_rows"]
            for name in ("issue_time","sign_time"):
                batch[name] = parse_time(batch[name])
            y = pd.to_numeric(batch[LABEL],errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(y) & (y > 0) & (y < 2160)).all():
                raise ContractError("Invalid source labels")
            masks = final_role_masks(batch,config["protocol"])
            for role,mask in masks.items():
                counts[role] += int(mask.sum())
                providers[role].update(batch.loc[mask,"lgs_company_nm"].value_counts().to_dict())
                if role in ("fit_eligible","calibration"):
                    pd.DataFrame({"row_id":np.arange(offset,offset+len(batch))[mask.to_numpy()],
                                  "pkg_no":batch.loc[mask,"pkg_no"].to_numpy()}).to_csv(output/f"{role}.csv",index=False,header=False,mode="a")
            counts["source_rows"] += len(batch)
            if counts["source_rows"] % 1000000 == 0:
                print(f"P5 role audit scanned {counts['source_rows']:,} rows",flush=True)
        if counts["source_rows"] != p["raw_inputs"]["train"]["rows"] or min(counts["fit_eligible"],counts["calibration"]) == 0:
            raise ContractError("Empty final roles or source row count mismatch")
        keys = pd.read_csv(output/"fit_eligible.csv",dtype={"row_id":"int64","pkg_no":"string"})
        cal = pd.read_csv(output/"calibration.csv",dtype={"row_id":"int64","pkg_no":"string"})
        if keys.pkg_no.duplicated().any() or cal.pkg_no.duplicated().any() or len(pd.Index(keys.pkg_no).intersection(cal.pkg_no)):
            raise ContractError("Final role key duplication/overlap")
        sample = sample_fit(keys,config["training"]["max_train_rows"],config["training"]["seed"])
        sample.to_csv(output/"fit_sample.csv",index=False)
        # Audit the serialized role files separately from construction masks.
        for name,expected in (("fit_eligible",len(keys)),("calibration",len(cal)),("fit_sample",len(sample))):
            saved = pd.read_csv(output/f"{name}.csv",dtype={"row_id":"int64","pkg_no":"string"})
            if len(saved) != expected or (np.diff(saved.row_id) <= 0).any():
                raise ContractError("Persisted role row order/count failed")
            if name == "fit_sample":
                expected_keys = keys.set_index("row_id").loc[saved.row_id,"pkg_no"].to_numpy()
                if not np.array_equal(expected_keys,saved.pkg_no.to_numpy()):
                    raise ContractError("Saved sample does not belong to eligible fit keys")
        for kind,info in p["raw_inputs"].items():
            if sha256(project_output(info["path"])) != info["sha256"]:
                raise ContractError(f"Raw {kind} changed during role audit")
        files = {f"{name}.csv":sha256(output/f"{name}.csv") for name in ("fit_eligible","calibration","fit_sample")}
        summary = {"state":"complete","purpose":"final fit/calibration role audit only","protocol_sha256":lock["payload_sha256"],
                   "counts":dict(counts),"sample_rows":len(sample),"provider_counts":{k:dict(v) for k,v in providers.items()},
                   "role_files_sha256":files,"fit_calibration_key_overlap":0,"all_roles_checked_before_sampling":True,
                   "raw_inputs_unchanged_during_audit":True,
                   "calibration_enabled":False,"independent_acceptance_performed":False,"training_started":False,
                   "test_predictions_generated":False,"elapsed_seconds":time.monotonic()-started}
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"complete","training_started":False,"test_predictions_generated":False})
        return summary
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","error":str(exc)})
        raise
