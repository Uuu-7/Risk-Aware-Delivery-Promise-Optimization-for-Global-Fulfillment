"""O5 sealed refit, independent calibration, exact full replay and publication."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import gc
import shutil
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .baseline_run import project_output, write_json
from .calibration import CalibrationSpec, ResidualCalibrator
from .contracts import ContractError, LABEL
from .data import iter_batches
from .evaluation import PROJECT_ROOT, validate_prediction
from .final_protocol import seal_protocol
from .final_run import (TRAIN_COLUMNS, TEST_COLUMNS, read_keys, read_float_csv, normalize, combine,
                        key_slice, test_batches, merge_diagnostic, provider_predictions, publish_prediction)
from .frozen_run import canonical_hash, exclusive_json
from .fusion_run import read_json
from .maturity_protocol import prepare_protocol, role_masks, ROLES
from .maturity_run import calibration_window
from .profiling import sha256
from .quantile_features import RAW_COLUMNS, NUM_COLUMNS
from .quantile_model import promise, sample_fit
from .remaining_run import runtime
from .temporal import parse_time

NAME = "o5_final_executor_v1"


def require(condition, message):
    if not condition: raise ContractError(message)


def audit_evidence(protocol):
    p = protocol["payload"]
    directory = project_output(p["config"]["run"]["audit_dir"])
    s, status = read_json(directory/"summary.json"), read_json(directory/"status.json")
    require(read_json(directory/"protocol.json") == protocol, "Audit protocol differs")
    require(s["state"] == status["state"] == "complete" and s["protocol_sha256"] == protocol["payload_sha256"], "Audit incomplete or wrong protocol")
    for data in (s, status):
        require(not any(data[k] for k in ("training_started", "calibration_fitted", "test_predictions_generated")), "Audit scope differs")
    require(s["all_roles_checked_before_sampling"] and s["raw_inputs_unchanged_during_audit"] and s["calibration_enabled_in_future_executor"] and not s["independent_acceptance_performed"], "Missing audit guarantees")
    counts = s["counts"]
    require(set(counts) == set(ROLES)|{"source_rows"} and sum(counts[k] for k in ROLES) == counts["source_rows"] == p["raw_inputs"]["train"]["rows"], "Audit counts do not partition source")
    expected = {"fit_eligible":counts["fit_eligible"], "fit_sample":s["sample_rows"], "calibration":counts["calibration"], "calibration_cohort":counts["calibration"]+counts["calibration_unavailable"]}
    refs = {str((directory/f"{n}.json").relative_to(PROJECT_ROOT)):sha256(directory/f"{n}.json") for n in ("protocol", "summary", "status")}
    keys = {}
    for n, digest in s["role_files_sha256"].items():
        require(sha256(directory/n) == digest, f"Audit file changed: {n}")
        refs[str((directory/n).relative_to(PROJECT_ROOT))] = digest
    require(set(s["role_files_sha256"]) == {f"{n}.csv" for n in (*expected, "calibration_availability")}, "Unexpected audit file list")
    for n, count in expected.items():
        frame = read_keys(directory/f"{n}.csv")
        require(len(frame) == count and frame.row_id.iloc[-1] < counts["source_rows"], f"Invalid audit keys: {n}")
        keys[n] = frame
    fit, cal, cohort = [keys[n] for n in ("fit_eligible", "calibration", "calibration_cohort")]
    require(not len(np.intersect1d(fit.row_id, cohort.row_id, assume_unique=True)) and not len(pd.Index(fit.pkg_no).intersection(cohort.pkg_no)), "All-fit/cohort overlap")
    require(s["all_fit_calibration_cohort_key_overlap"] == 0 and pd.Index(cal.row_id).isin(cohort.row_id).all(), "Calibration outside isolated cohort")
    require(np.array_equal(cal.pkg_no, cohort.set_index("row_id").loc[cal.row_id, "pkg_no"]), "Calibration keys differ from cohort")
    params = p["config"]["training"]
    pd.testing.assert_frame_equal(keys["fit_sample"], sample_fit(fit, params["max_train_rows"], params["seed"]), check_dtype=False)
    return s, keys, refs


def prepare_execution(config_path):
    config_path = Path(config_path).resolve()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    require(set(cfg) == {"protocol", "executor"} and set(cfg["protocol"]) == {"config"} and set(cfg["executor"]) == {"lock_file", "probe_rows"}, "Invalid O5 executor config")
    require(type(cfg["executor"]["probe_rows"]) is int and cfg["executor"]["probe_rows"] == 2000, "O5 fixes at most 2000 serialized probes")
    protocol = prepare_protocol(project_output(cfg["protocol"]["config"]))
    p = protocol["payload"]
    audit, keys, refs = audit_evidence(protocol)
    del keys
    for path in (config_path, PROJECT_ROOT/"scripts/run_o5_final.py", PROJECT_ROOT/"scripts/run_o5_final.ps1"):
        refs[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
    lockpath = project_output(cfg["executor"]["lock_file"])
    forbidden = {project_output(n) for n in {**p["references"], **refs}} | {project_output(v["path"]) for v in p["raw_inputs"].values()}
    forbidden |= {project_output(p["config"]["run"][n]) for n in ("lock_file", "audit_dir", "final_output_dir", "submission")}
    require(not any(lockpath == path or lockpath.is_relative_to(path) or path.is_relative_to(lockpath) for path in forbidden), "Executor lock overlaps input/output evidence")
    identity = canonical_hash({"protocol":protocol["payload_sha256"], "audit_summary":canonical_hash(audit), "executor":NAME})
    return seal_protocol(lockpath, {"name":NAME, "identity":identity, "config":cfg, "protocol":protocol,
        "protocol_sha256":protocol["payload_sha256"], "audit_sample_rows":audit["sample_rows"],
        "audit_calibration_rows":audit["counts"]["calibration"], "references":refs,
        "code_sha256":{"maturity_final.py":sha256(PROJECT_ROOT/"src/f4_eta/maturity_final.py")},
        "training_started":False, "calibration_fitted":False, "test_predictions_generated":False})


def verify_seal(seal):
    e = seal["payload"]
    require(canonical_hash(e) == seal["payload_sha256"] and e["name"] == NAME, "Executor checksum/version differs")
    protocol = e["protocol"]
    p = protocol["payload"]
    require(canonical_hash(p) == protocol["payload_sha256"] == e["protocol_sha256"], "Nested protocol checksum differs")
    require(read_json(project_output(e["config"]["executor"]["lock_file"])) == seal, "Executor seal differs from original")
    require(read_json(project_output(p["config"]["run"]["lock_file"])) == protocol, "Protocol differs from original")
    require(runtime() == p["runtime"], "Runtime changed")
    for name, digest in {**p["references"], **e["references"]}.items():
        require(sha256(project_output(name)) == digest, f"Execution dependency changed: {name}")
    for name, digest in {**p["code_sha256"], **e["code_sha256"]}.items():
        require(sha256(PROJECT_ROOT/"src/f4_eta"/name) == digest, f"Execution code changed: {name}")
    require(sha256(project_output(p["fallback"]["path"])) == p["fallback"]["sha256"], "Old P5 candidate changed")
    return p


def raw_fingerprints(p):
    for kind, info in p["raw_inputs"].items():
        require(sha256(project_output(info["path"])) == info["sha256"], f"Raw {kind} fingerprint changed")


def source_roles(p, keys, model=None, saved_cal=None):
    """Recheck every role against raw source. Retain features or replay all cal."""
    fit_parts, cal_parts, counts, cal_offset = [], [], Counter({n:0 for n in (*ROLES, "source_rows")}), 0
    sample_providers, sample_times, cal_diag = Counter(), [], {}
    for batch in iter_batches(project_output(p["raw_inputs"]["train"]["path"]), "train", columns=TRAIN_COLUMNS, chunk_size=p["config"]["data"]["chunk_size"]):
        offset, rows = counts["source_rows"], len(batch)
        times = pd.DataFrame({n:parse_time(batch[n]) for n in ("issue_time", "sign_time")})
        masks = role_masks(times, p["config"]["protocol"])
        for n, mask in masks.items(): counts[n] += int(mask.sum())
        for name, mask in (("fit_eligible", masks["fit_eligible"]), ("calibration", masks["calibration"]), ("calibration_cohort", masks["calibration"]|masks["calibration_unavailable"])):
            reference = key_slice(keys[name], offset, rows)
            require(np.array_equal(offset+np.flatnonzero(mask.to_numpy()), reference.row_id) and np.array_equal(batch.loc[mask, "pkg_no"], reference.pkg_no), f"Source {name} eligibility/keys differs")
        selected = key_slice(keys["fit_sample"], offset, rows)
        if model is None and len(selected):
            frame = batch.iloc[selected.row_id.to_numpy()-offset]
            require(np.array_equal(frame.pkg_no, selected.pkg_no), "Source fit sample differs")
            fit_parts.append(normalize(frame, "train"))
        elif model is not None and len(selected):
            frame = batch.iloc[selected.row_id.to_numpy()-offset]
            require(np.array_equal(frame.pkg_no, selected.pkg_no), "Source fit sample differs")
            sample_providers.update(frame.lgs_company_nm.value_counts().to_dict())
            t = times.loc[frame.index]
            sample_times.append((t.issue_time.min(),t.issue_time.max(),t.sign_time.max()))
        known = normalize(batch.loc[masks["calibration"]], "train")
        if len(known):
            if model is None:
                cal_parts.append(known)
            else:
                expected = saved_cal.iloc[cal_offset:cal_offset+len(known)]
                for col in ("pkg_no", "lgs_company_nm", "pay_time", "issue_time", "sign_time", LABEL):
                    a = known[col].astype("string") if col == "lgs_company_nm" else known[col]
                    require(np.array_equal(a, expected[col]), f"Calibration source snapshot differs: {col}")
                q, diag = model.predict(known.loc[:, list(RAW_COLUMNS)])
                merge_diagnostic(cal_diag,diag)
                require(np.array_equal(promise(q, "Q90_Q97"), expected.base_hours), "Full calibration model replay differs")
            cal_offset += len(known)
        counts["source_rows"] += rows
    if model is not None:
        require(cal_offset == len(saved_cal), "Incomplete calibration source replay")
        return dict(counts), {"provider_counts":dict(sample_providers),"issue_min":str(min(t[0] for t in sample_times)),
            "issue_max":str(max(t[1] for t in sample_times)),"sign_max":str(max(t[2] for t in sample_times)),"calibration_inference":cal_diag}
    fit, cal = combine(fit_parts), combine(cal_parts)
    require(np.array_equal(fit.pkg_no, keys["fit_sample"].pkg_no) and np.array_equal(cal.pkg_no, keys["calibration"].pkg_no), "Incomplete source role loading")
    return fit, cal, dict(counts)


def save_probe(frame, path, limit):
    probe = frame.iloc[:limit].loc[:, list(TEST_COLUMNS)].copy()
    for col in NUM_COLUMNS: probe[col] = probe[col].astype("float64")
    probe.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")


def fit_calibration(model, cal, p, output, limit):
    q, diag = model.predict(cal.loc[:, list(RAW_COLUMNS)])
    snapshot = cal.loc[:, ["pkg_no", "lgs_company_nm", "pay_time", "issue_time", "sign_time", LABEL]].copy()
    snapshot["base_hours"] = promise(q, "Q90_Q97")
    snapshot["elapsed_hours"] = (cal.issue_time-cal.pay_time).dt.total_seconds()/3600
    spec = CalibrationSpec(**p["calibrator"])
    calibrator = ResidualCalibrator(spec).fit(snapshot, calibration_window(p["calibration_window"], "mature_cal"))
    require(calibrator.audit["eligible_rows"] == len(cal) and not calibrator.audit["empty_age_cohort_identity_fallback"], "Final mature calibration unexpectedly empty or filtered")
    snapshot.to_csv(output/"calibration/known_predictions.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    save_probe(cal, output/"calibration/replay_inputs.csv", limit)
    write_json(output/"calibration/calibrator.json", calibrator.to_dict())
    pd.DataFrame([{"service_provider":k, **v} for k,v in calibrator.providers.items()]).to_csv(output/"calibration/provider_offsets.csv", index=False)
    write_json(output/"calibration_manifest.json", {"rows":len(cal), "issue_min":str(cal.issue_time.min()), "issue_max":str(cal.issue_time.max()),
        "sign_max":str(cal.sign_time.max()), "spec":asdict(spec), "audit":calibrator.audit, "model_inference":diag,
        "final_calibration_scores_used_for_selection":False, "independent_acceptance_performed":False})
    return ResidualCalibrator.from_dict(read_json(output/"calibration/calibrator.json"))


def calibration_snapshot(output):
    # All rows have known numeric labels/base predictions. Unknown labels are
    # represented only by audited keys; no sparse numeric CSV conversion.
    frame = read_float_csv(output/"calibration/known_predictions.csv")
    for col in ("pay_time", "issue_time", "sign_time"): frame[col] = parse_time(frame[col])
    for col in (LABEL, "base_hours", "elapsed_hours"):
        require(pd.api.types.is_numeric_dtype(frame[col]) and np.isfinite(frame[col]).all(), "Calibration numeric snapshot invalid")
    return frame


def write_test(model, calibrator, p, output, limit):
    diagnostic, first, seen, probes = {}, True, 0, []
    for batch in test_batches(p):
        q, diag = model.predict(batch.loc[:, list(RAW_COLUMNS)])
        base = promise(q, "Q90_Q97")
        elapsed = (batch.issue_time-batch.pay_time).dt.total_seconds()/3600
        values, _ = calibrator.predict(batch.lgs_company_nm, base, elapsed)
        merge_diagnostic(diagnostic, diag)
        for frame, filename in ((pd.DataFrame({"pkg_no":batch.pkg_no, "pred_hours":values}), "predictions.csv"),
            (pd.DataFrame({"pkg_no":batch.pkg_no, "q50":q[:,0], "q90":q[:,1], "q97":q[:,2]}), "test_quantiles.csv"),
            (pd.DataFrame({"pkg_no":batch.pkg_no, "lgs_company_nm":batch.lgs_company_nm.astype("string"), "elapsed_hours":elapsed, "base_hours":base}), "test_metadata.csv")):
            frame.to_csv(output/filename, index=False, header=first, mode="w" if first else "a")
        if seen < limit: probes.append(batch.iloc[:limit-seen])
        seen += len(batch); first = False
        print(f"O5 final test predictions: {seen:,}", flush=True)
    require(seen == p["raw_inputs"]["test"]["rows"], "Test row count changed")
    save_probe(combine(probes), output/"replay_inputs.csv", limit)
    meta, pred = read_float_csv(output/"test_metadata.csv"), read_float_csv(output/"predictions.csv")
    _, caldiag = calibrator.predict(meta.lgs_company_nm, meta.base_hours, meta.elapsed_hours)
    diagnostic["calibration"] = caldiag
    provider_predictions(meta, pred.pred_hours).to_csv(output/"provider_predictions.csv", index=False)
    write_json(output/"inference_diagnostics.json", diagnostic)
    return diagnostic


def owned_output(output):
    output = project_output(str(output))
    seal = read_json(output/"execution_seal.json")
    require(project_output(seal["payload"]["protocol"]["payload"]["config"]["run"]["final_output_dir"]) == output, "Not the sealed O5 output directory")
    require(seal["payload"].get("name") == NAME, "Not an O5 execution")
    return output, seal


def _verify(output, seal, require_published):
    p = verify_seal(seal)
    summary = read_json(output/"summary.json")
    require(summary["executor_sha256"] == seal["payload_sha256"] and summary["protocol_sha256"] == seal["payload"]["protocol_sha256"], "Final summary seal differs")
    require(summary["calibration_applied"] and summary["official_test_A"] is None and not summary["frozen_evaluated"] and not summary["new_independent_acceptance_performed"], "Unexpected final score/selection metadata")
    for name, digest in summary["artifacts_sha256"].items(): require(sha256(output/name) == digest, f"Final artifact changed: {name}")
    raw_fingerprints(p)
    audit, keys, _ = audit_evidence(seal["payload"]["protocol"])
    for filename, role in (("model/training_keys.csv", "fit_sample"), ("calibration/known_keys.csv", "calibration"), ("calibration/cohort_keys.csv", "calibration_cohort")):
        require(sha256(output/filename) == audit["role_files_sha256"][f"{role}.csv"], "Final role keys differ")
    model = AblationBundle.load(output/"model")
    require(model.training == p["config"]["training"] and model.feature_params == p["config"]["features"] and not model.include_day_index and model.encoder.feature_names == p["model"]["derived_columns"] and model.fit_rows == audit["sample_rows"], "Model differs from sealed recipe")
    cal = calibration_snapshot(output)
    require(np.array_equal(cal.pkg_no, keys["calibration"].pkg_no) and role_masks(cal, p["config"]["protocol"])["calibration"].all(), "Final calibration roles differ")
    require((cal[LABEL] > 0).all() and (cal[LABEL] < 2160).all() and (cal.base_hours > 0).all() and (cal.base_hours >= cal.elapsed_hours).all(), "Invalid final calibration values")
    require(np.array_equal((cal.issue_time-cal.pay_time).dt.total_seconds()/3600, cal.elapsed_hours), "Calibration elapsed differs")
    expected = ResidualCalibrator(CalibrationSpec(**p["calibrator"])).fit(cal, calibration_window(p["calibration_window"], "mature_cal"))
    saved = read_json(output/"calibration/calibrator.json")
    require(expected.to_dict() == saved and expected.audit["eligible_rows"] == len(cal), "Frozen calibration offsets do not replay")
    offsets = pd.DataFrame([{"service_provider":k, **v} for k,v in expected.providers.items()])
    pd.testing.assert_frame_equal(offsets,pd.read_csv(output/"calibration/provider_offsets.csv",dtype={"service_provider":"string"},float_precision="round_trip"),check_dtype=False,rtol=0,atol=0)
    counts, source_manifest = source_roles(p, keys, model=model, saved_cal=cal)
    require(counts == audit["counts"], "Source role counts differ during full calibration replay")
    manifest = read_json(output/"training_manifest.json")
    for k in ("provider_counts","issue_min","issue_max","sign_max"):
        require(manifest[k] == source_manifest[k], f"Training source manifest differs: {k}")
    require(manifest["trained_rows"] == summary["trained_rows"] == model.fit_rows == audit["sample_rows"] and
        manifest["eligible_rows"] == audit["counts"]["fit_eligible"] and manifest["role_counts_rechecked"] == counts and
        manifest["training_keys_sha256"] == audit["role_files_sha256"]["fit_sample.csv"] and
        manifest["calibration_rows_used_for_base_fit"] == 0 and manifest["training_target"] == "total_hours" and manifest["sample_weights"] == "none", "Training manifest differs from sealed roles")
    cm = read_json(output/"calibration_manifest.json")
    require(cm["rows"] == summary["calibration_rows"] == len(cal) and cm["spec"] == p["calibrator"] and cm["audit"] == expected.audit and
        cm["model_inference"] == source_manifest["calibration_inference"] and
        cm["issue_min"] == str(cal.issue_time.min()) and cm["issue_max"] == str(cal.issue_time.max()) and cm["sign_max"] == str(cal.sign_time.max()) and
        not cm["final_calibration_scores_used_for_selection"] and not cm["independent_acceptance_performed"], "Calibration manifest differs")
    del keys
    limit = seal["payload"]["config"]["executor"]["probe_rows"]
    cp = read_float_csv(output/"calibration/replay_inputs.csv")
    require(tuple(cp.columns) == TEST_COLUMNS and len(cp) == min(limit,len(cal)) and np.array_equal(cp.pkg_no, cal.pkg_no.iloc[:len(cp)]), "Calibration probe schema/keys differ")
    cq, _ = model.predict(normalize(cp, "test").loc[:,list(RAW_COLUMNS)])
    require(np.array_equal(promise(cq,"Q90_Q97"),cal.base_hours.iloc[:len(cp)]), "Serialized calibration probe differs")
    pred, qsaved, meta = [read_float_csv(output/n) for n in ("predictions.csv", "test_quantiles.csv", "test_metadata.csv")]
    rows = p["raw_inputs"]["test"]["rows"]
    require(summary["test_rows"] == rows, "Summary test rows differ")
    require(tuple(pred.columns) == ("pkg_no","pred_hours") and tuple(qsaved.columns) == ("pkg_no","q50","q90","q97") and tuple(meta.columns) == ("pkg_no","lgs_company_nm","elapsed_hours","base_hours"), "Test snapshot schema differs")
    require(all(len(f) == rows for f in (pred,qsaved,meta)) and np.array_equal(pred.pkg_no,qsaved.pkg_no) and np.array_equal(pred.pkg_no,meta.pkg_no), "Test keys/counts differ")
    q = qsaved[["q50","q90","q97"]].to_numpy(dtype=float)
    require((np.isfinite(q)&(q>0)).all() and not (np.diff(q,axis=1)<0).any() and not (q<meta.elapsed_hours.to_numpy()[:,None]).any(), "Invalid repaired total quantiles")
    require(np.array_equal(promise(q,"Q90_Q97"),meta.base_hours), "Base quantile policy differs")
    values, caldiag = expected.predict(meta.lgs_company_nm,meta.base_hours,meta.elapsed_hours)
    require(np.array_equal(values,pred.pred_hours), "Frozen calibration policy differs")
    offset, diagnostic, source_keys = 0, {}, []
    for batch in test_batches(p):
        end = offset+len(batch)
        require(np.array_equal(batch.pkg_no,pred.pkg_no.iloc[offset:end]), "Test source keys/order differ")
        require(np.array_equal(batch.lgs_company_nm.astype("string"),meta.lgs_company_nm.iloc[offset:end]) and np.array_equal((batch.issue_time-batch.pay_time).dt.total_seconds()/3600,meta.elapsed_hours.iloc[offset:end]), "Test provider/elapsed differs from source")
        actual, diag = model.predict(batch.loc[:,list(RAW_COLUMNS)])
        require(np.array_equal(actual,q[offset:end]), "Full test model replay differs at exact float precision")
        native, _ = expected.predict(batch.lgs_company_nm,promise(actual,"Q90_Q97"),meta.elapsed_hours.iloc[offset:end])
        require(np.array_equal(native,pred.pred_hours.iloc[offset:end]), "Full test model+calibrator replay differs")
        merge_diagnostic(diagnostic,diag)
        source_keys.append(batch.pkg_no.astype("string")); offset=end
    diagnostic["calibration"] = caldiag
    require(offset == rows and diagnostic == read_json(output/"inference_diagnostics.json"), "Inference diagnostics differ")
    contract = validate_prediction(pred,pd.concat(source_keys,ignore_index=True))
    pd.testing.assert_frame_equal(provider_predictions(meta,pred.pred_hours),pd.read_csv(output/"provider_predictions.csv",dtype={"service_provider":"string"},float_precision="round_trip"),check_dtype=False,rtol=1e-12,atol=1e-10)
    probe = read_float_csv(output/"replay_inputs.csv")
    require(tuple(probe.columns) == TEST_COLUMNS and len(probe) == min(rows,limit) and np.array_equal(probe.pkg_no,pred.pkg_no.iloc[:len(probe)]), "Test probe schema/keys differ")
    actual, _ = model.predict(normalize(probe,"test").loc[:,list(RAW_COLUMNS)])
    require(np.array_equal(actual,q[:len(probe)]), "Serialized test input probe differs")
    raw_fingerprints(p)
    target = project_output(p["config"]["run"]["submission"])
    published = target.exists()
    require((not require_published or published) and (not published or sha256(target) == sha256(output/"predictions.csv")), "Published submission missing or differs")
    return {"passed":True,"executor_sha256":seal["payload_sha256"],"prediction_contract":contract,"calibration_applied":True,
        "full_calibration_model_replay_rows":len(cal),"full_test_model_and_calibrator_replay_rows":rows,
        "calibration_input_probe_rows":len(cp),"test_input_probe_rows":len(probe),"official_test_A":None,
        "submission_published":published,"submission_sha256":sha256(output/"predictions.csv"),
        "scope":"Sealed inputs, roles and code; all source roles and calibration labels/base predictions, saved offsets, all test predictions and diagnostics replayed exactly; no test truth or new blind acceptance"}


def verify_final(output, require_published=True):
    output, seal = owned_output(output)
    try:
        result = _verify(output,seal,require_published)
        write_json(output/"verification.json",result)
        return result
    except Exception as exc:
        write_json(output/"verification.json",{"passed":False,"error":str(exc)})
        write_json(output/"status.json",{"state":"failed","stage":"verification","error":str(exc)})
        raise


def verify_and_publish(output):
    output, seal = owned_output(output)
    try:
        result = verify_final(output,require_published=False)
        p = seal["payload"]["protocol"]["payload"]
        target = project_output(p["config"]["run"]["submission"])
        require(sha256(output/"predictions.csv") == result["submission_sha256"], "Verified prediction changed before publication")
        digest = publish_prediction(output/"predictions.csv",target)
        require(digest == result["submission_sha256"], "Publication changed prediction")
        result.update(submission_published=True)
        write_json(output/"verification.json",result)
        summary = read_json(output/"summary.json")
        summary.update(state="complete",verification_passed=True,submission=str(target.relative_to(PROJECT_ROOT)),submission_sha256=digest)
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"complete","verification_passed":True,"training_started":True,"calibration_fitted":True,"test_predictions_generated":True,"calibration_applied":True,"submission":str(target.relative_to(PROJECT_ROOT))})
        return summary
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","stage":"verification/publication","error":str(exc)})
        raise


def run_final(config_path):
    started = time.monotonic()
    seal = prepare_execution(config_path)
    p = verify_seal(seal)
    output = project_output(p["config"]["run"]["final_output_dir"])
    target = project_output(p["config"]["run"]["submission"])
    claim = project_output(seal["payload"]["config"]["executor"]["lock_file"]).parent/"final_executions"/f"{seal['payload']['identity']}.claim.json"
    require(not any(path.exists() for path in (claim,output,target)), "O5 execution/output already exists; review or verify-and-publish, do not retrain over it")
    print("O5 final checking original train/test fingerprints",flush=True)
    raw_fingerprints(p)
    exclusive_json(claim,{"identity":seal["payload"]["identity"],"executor_sha256":seal["payload_sha256"]})
    output.mkdir(parents=True)
    write_json(output/"execution_seal.json",seal)
    write_json(output/"status.json",{"state":"running","stage":"loading_source_roles"})
    try:
        audit, keys, _ = audit_evidence(seal["payload"]["protocol"])
        fit, cal, counts = source_roles(p,keys)
        require(counts == audit["counts"], "Raw role counts differ from audit")
        raw_fingerprints(p)
        for n in ("model","calibration"): (output/n).mkdir()
        auditdir = project_output(p["config"]["run"]["audit_dir"])
        for src, dst in (("fit_sample.csv","model/training_keys.csv"),("calibration.csv","calibration/known_keys.csv"),("calibration_cohort.csv","calibration/cohort_keys.csv")):
            shutil.copy2(auditdir/src,output/dst)
        del keys
        manifest = {"trained_rows":len(fit),"eligible_rows":audit["counts"]["fit_eligible"],"issue_min":str(fit.issue_time.min()),"issue_max":str(fit.issue_time.max()),"sign_max":str(fit.sign_time.max()),
            "provider_counts":{str(k):int(v) for k,v in fit.lgs_company_nm.value_counts().items() if v},"role_counts_rechecked":counts,
            "training_keys_sha256":sha256(output/"model/training_keys.csv"),"calibration_rows_used_for_base_fit":0,"training_target":"total_hours","sample_weights":"none"}
        write_json(output/"training_manifest.json",manifest)
        write_json(output/"status.json",{"state":"running","stage":"training","training_started":True})
        print(f"O5 final fitting base model: {len(fit):,} rows",flush=True)
        model = AblationBundle(p["config"]["training"],p["config"]["features"],False).fit(fit.loc[:,list(RAW_COLUMNS)],fit[LABEL])
        model.save(output/"model")
        del fit,model
        gc.collect()
        model = AblationBundle.load(output/"model")
        require(model.encoder.feature_names == p["model"]["derived_columns"], "Feature registry differs")
        write_json(output/"status.json",{"state":"running","stage":"independent_calibration","training_started":True})
        calibrator = fit_calibration(model,cal,p,output,seal["payload"]["config"]["executor"]["probe_rows"])
        del cal
        gc.collect()
        write_json(output/"status.json",{"state":"running","stage":"test_inference","training_started":True,"calibration_fitted":True})
        diag = write_test(model,calibrator,p,output,seal["payload"]["config"]["executor"]["probe_rows"])
        del model,calibrator
        gc.collect()
        summary = {"state":"pending_verification","executor_sha256":seal["payload_sha256"],"protocol_sha256":seal["payload"]["protocol_sha256"],
            "model":"no_dates_m14_plus_mature_cal","policy":"Q90_Q97","trained_rows":manifest["trained_rows"],"calibration_rows":audit["counts"]["calibration"],
            "test_rows":diag["rows"],"calibration_applied":True,"official_test_A":None,"frozen_evaluated":False,"new_independent_acceptance_performed":False,
            "peak_memory_measured":False,"elapsed_before_verification_seconds":time.monotonic()-started,
            "artifacts_sha256":{str(path.relative_to(output)):sha256(path) for path in output.rglob("*") if path.is_file() and path.name not in ("summary.json","status.json","verification.json")}}
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"running","stage":"full_replay","training_started":True,"calibration_fitted":True})
        print("O5 final restoring model/calibrator, replaying all calibration and test predictions before publication",flush=True)
        result = verify_and_publish(output)
        result["total_elapsed_seconds"] = time.monotonic()-started
        write_json(output/"summary.json",result)
        return result
    except Exception as exc:
        previous = read_json(output/"status.json")
        write_json(output/"status.json",{"state":"failed","failed_stage":previous.get("stage"),"error":str(exc),"submission_published":target.exists()})
        raise
