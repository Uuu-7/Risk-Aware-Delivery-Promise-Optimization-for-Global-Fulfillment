"""Sealed P5 raw-m14 training, full inference replay and exclusive publication."""

from collections import Counter
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .baseline_run import project_output, write_json
from .contracts import ContractError, LABEL
from .data import iter_batches
from .evaluation import PROJECT_ROOT, validate_prediction
from .final_protocol import final_role_masks, prepare_final_protocol, read_json, seal_protocol
from .frozen_run import canonical_hash, exclusive_json
from .profiling import sha256
from .quantile_features import CAT_COLUMNS, NUM_COLUMNS, RAW_COLUMNS, raw_inputs
from .quantile_model import promise, sample_fit
from .temporal import parse_time

EXECUTOR_NAME = "p5_final_executor_v2"
CODE_FILES = ("final_run.py", "cli.py")
TRAIN_COLUMNS = ("pkg_no", *RAW_COLUMNS, "sign_time", LABEL)
TEST_COLUMNS = ("pkg_no", *RAW_COLUMNS)


def read_keys(path):
    frame = pd.read_csv(path, dtype={"row_id":"int64", "pkg_no":"string"}, keep_default_na=False)
    if (tuple(frame.columns) != ("row_id", "pkg_no") or frame.empty or
            frame.pkg_no.str.strip().eq("").any() or frame.pkg_no.duplicated().any() or
            frame.row_id.iloc[0] < 0 or (np.diff(frame.row_id) <= 0).any()):
        raise ContractError(f"Invalid role keys: {path.name}")
    return frame


def check_role_evidence(protocol):
    p = protocol["payload"]
    directory = project_output(p["config"]["run"]["audit_dir"])
    summary, status = read_json(directory/"summary.json"), read_json(directory/"status.json")
    if (summary["state"] != "complete" or status["state"] != "complete" or
            summary["protocol_sha256"] != protocol["payload_sha256"] or
            not summary["raw_inputs_unchanged_during_audit"] or not summary["all_roles_checked_before_sampling"] or
            summary["fit_calibration_key_overlap"] != 0 or summary["calibration_enabled"] or
            summary["training_started"] or summary["test_predictions_generated"]):
        raise ContractError("Completed, isolated, untrained P5 role audit required")
    keys, references = {}, {}
    for role in ("fit_eligible", "fit_sample", "calibration"):
        path = directory/f"{role}.csv"
        digest = sha256(path)
        if digest != summary["role_files_sha256"][path.name]:
            raise ContractError(f"Role fingerprint changed: {role}")
        keys[role] = read_keys(path)
        expected = summary["sample_rows"] if role == "fit_sample" else summary["counts"][role]
        if len(keys[role]) != expected or keys[role].row_id.iloc[-1] >= summary["counts"]["source_rows"]:
            raise ContractError("Role row count/bounds mismatch")
        references[str(path.relative_to(PROJECT_ROOT))] = digest
    fit, cal = keys["fit_eligible"], keys["calibration"]
    if len(pd.Index(fit.pkg_no).intersection(cal.pkg_no)) or len(np.intersect1d(fit.row_id,cal.row_id,assume_unique=True)):
        raise ContractError("Fit/calibration leakage")
    training = p["config"]["training"]
    expected_sample = sample_fit(fit, training["max_train_rows"], training["seed"])
    if not keys["fit_sample"].equals(expected_sample):
        raise ContractError("Audited sample does not reproduce")
    if summary["counts"]["source_rows"] != p["raw_inputs"]["train"]["rows"]:
        raise ContractError("Audited source count mismatch")
    for role, counts in summary["provider_counts"].items():
        if sum(counts.values()) != summary["counts"][role]:
            raise ContractError("Audited provider counts mismatch")
    for name in ("summary.json", "status.json"):
        references[str((directory/name).relative_to(PROJECT_ROOT))] = sha256(directory/name)
    return summary, keys, references


def prepare_final_execution(config_path):
    config_path = Path(config_path).resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if (set(config) != {"executor"} or set(config["executor"]) != {"name","protocol_config","lock_file","probe_rows"} or
            config["executor"]["name"] != EXECUTOR_NAME or type(config["executor"]["probe_rows"]) is not int or
            config["executor"]["probe_rows"] != 2000):
        raise ContractError("Executor v2 permits only the fixed protocol and 2,000-row probe; no tuning options")
    e = config["executor"]
    protocol = prepare_final_protocol(project_output(e["protocol_config"]))
    print("P5 checking sealed role fingerprints and deterministic sample",flush=True)
    summary, keys, references = check_role_evidence(protocol)
    del keys
    p = protocol["payload"]
    if p["selection"]["selected"] != "raw_m14" or p["selection"]["calibration_enabled"]:
        raise ContractError("Executor v2 supports only the locked uncalibrated m14")
    protocol_path = project_output(p["config"]["run"]["lock_file"])
    seal_path = project_output(e["lock_file"])
    forbidden = {protocol_path,config_path} | {project_output(p["config"]["run"][k]) for k in ("submission","fallback","final_output_dir","audit_dir")}
    forbidden |= {project_output(v["path"]) for v in p["raw_inputs"].values()}
    if seal_path in forbidden or any(seal_path.is_relative_to(project_output(p["config"]["run"][k])) for k in ("audit_dir","final_output_dir")):
        raise ContractError("Executor seal path collides with protected inputs/outputs")
    references[str(protocol_path.relative_to(PROJECT_ROOT))] = sha256(protocol_path)
    references[str(config_path.relative_to(PROJECT_ROOT))] = sha256(config_path)
    for path in (PROJECT_ROOT/"scripts/f4.py", PROJECT_ROOT/"scripts/run_p5_final.ps1"):
        references[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
    identity = canonical_hash({"protocol":protocol["payload_sha256"], "role_summary":canonical_hash(summary), "executor":EXECUTOR_NAME})
    payload = {"name":EXECUTOR_NAME,"identity":identity,"config":config,
               "protocol_sha256":protocol["payload_sha256"],"protocol":protocol,
               "audit_counts":summary["counts"],"audit_sample_rows":summary["sample_rows"],
               "references":references,
               "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
               "checks":{"source_role_eligibility_rechecked_before_fit":True,"calibration_applied":False,
                         "full_test_model_replay_before_publication":True,"no_existing_submission_overwrite":True,
                         "no_test_truth_or_final_calibration_score_selection":True},
               "training_started":False,"test_predictions_generated":False}
    return seal_protocol(seal_path,payload)


def normalize(frame, kind):
    frame = frame.copy()
    for name in CAT_COLUMNS:
        frame[name] = pd.Categorical(frame[name])
    for name in NUM_COLUMNS:
        frame[name] = pd.to_numeric(frame[name],errors="coerce").astype("float32")
    for name in ("issue_time","pay_time")+(("sign_time",) if kind == "train" else ()):
        frame[name] = parse_time(frame[name])
        if frame[name].isna().any():
            raise ContractError(f"Invalid {name}")
    if (frame.issue_time < frame.pay_time).any():
        raise ContractError("Decision precedes payment")
    if kind == "train":
        frame[LABEL] = pd.to_numeric(frame[LABEL],errors="coerce").astype(float)
        y = frame[LABEL].to_numpy(dtype=float)
        if not (np.isfinite(y) & (y > 0) & (y < 2160)).all():
            raise ContractError("Invalid final-fit labels")
    return frame


def combine(parts):
    if not parts:
        raise ContractError("Empty final sample")
    return pd.DataFrame({name:pd.api.types.union_categoricals([b[name].array for b in parts],sort_categories=True)
                         if name in CAT_COLUMNS else pd.concat([b[name] for b in parts],ignore_index=True)
                         for name in parts[0].columns})


def key_slice(keys, offset, rows):
    lo, hi = np.searchsorted(keys.row_id.to_numpy(),[offset,offset+rows])
    return keys.iloc[lo:hi]


def load_final_sample(protocol, keys):
    """One raw scan: recheck ALL fit/calibration keys and retain sample features only."""
    p = protocol["payload"]
    parts, counts = [], Counter()
    for batch in iter_batches(project_output(p["raw_inputs"]["train"]["path"]),"train",columns=TRAIN_COLUMNS,
                              chunk_size=p["config"]["data"]["chunk_size"]):
        offset, rows = counts["source_rows"], len(batch)
        times = pd.DataFrame({name:parse_time(batch[name]) for name in ("issue_time","sign_time")})
        masks = final_role_masks(times,p["config"]["protocol"])
        for role,mask in masks.items():
            counts[role] += int(mask.sum())
            if role in ("fit_eligible","calibration"):
                reference = key_slice(keys[role],offset,rows)
                ids = offset+np.flatnonzero(mask.to_numpy())
                if (not np.array_equal(ids,reference.row_id.to_numpy()) or
                        not np.array_equal(batch.loc[mask,"pkg_no"].to_numpy(),reference.pkg_no.to_numpy())):
                    raise ContractError(f"Source key/time eligibility differs from audited {role}")
        reference = key_slice(keys["fit_sample"],offset,rows)
        if len(reference):
            selected = batch.iloc[reference.row_id.to_numpy()-offset]
            if not np.array_equal(selected.pkg_no.to_numpy(),reference.pkg_no.to_numpy()):
                raise ContractError("Sample keys differ from source")
            parts.append(normalize(selected,"train"))
        counts["source_rows"] += rows
        if counts["source_rows"] % 1000000 == 0:
            print(f"P5 source roles rechecked: {counts['source_rows']:,} rows",flush=True)
    frame = combine(parts)
    if not np.array_equal(frame.pkg_no.to_numpy(),keys["fit_sample"].pkg_no.to_numpy()):
        raise ContractError("Loaded sample is incomplete or out of order")
    if not final_role_masks(frame,p["config"]["protocol"])["fit_eligible"].all():
        raise ContractError("Loaded sample is not mature/available")
    return frame,dict(counts)


def test_batches(p):
    cut = pd.Timestamp(p["config"]["protocol"]["as_of"])
    for batch in iter_batches(project_output(p["raw_inputs"]["test"]["path"]),"test",columns=TEST_COLUMNS,
                              chunk_size=p["config"]["data"]["chunk_size"]):
        batch = normalize(batch,"test")
        if (batch.issue_time < cut).any():
            raise ContractError("Test decision predates the locked origin")
        yield batch


def read_float_csv(path):
    # Category codes may look numeric (including leading zeros). Preserve the
    # original strings in serialized probes just as the raw-data reader does.
    return pd.read_csv(path,dtype={"pkg_no":"string", **{name:"string" for name in CAT_COLUMNS}},
                       keep_default_na=False,float_precision="round_trip")


def provider_predictions(metadata, values):
    data = pd.DataFrame({"service_provider":metadata.lgs_company_nm.astype("string"),"pred_hours":np.asarray(values)})
    grouped = data.groupby("service_provider",sort=True).pred_hours
    result = grouped.agg(count="size",min_hours="min",mean_hours="mean",max_hours="max")
    for q in (.01,.5,.9,.97,.99):
        result[f"q{int(q*100)}_hours"] = grouped.quantile(q)
    return result.reset_index()


def merge_diagnostic(total, diag):
    for name in ("raw_crossing_rows","rows","raw_values_below_elapsed"):
        total[name] = total.get(name,0)+int(diag[name])
    dest = total.setdefault("unknown_category_counts",{})
    for name,value in diag["unknown_category_counts"].items():
        dest[name] = dest.get(name,0)+int(value)


def write_predictions(model, p, output, probe_rows):
    diagnostic, probes, first, seen = {}, [], True, 0
    for batch in test_batches(p):
        q, diag = model.predict(raw_inputs(batch))
        values = promise(q,p["config"]["protocol"]["policy"])
        merge_diagnostic(diagnostic,diag)
        pred = pd.DataFrame({"pkg_no":batch.pkg_no,"pred_hours":values})
        metadata = pd.DataFrame({"pkg_no":batch.pkg_no,"lgs_company_nm":batch.lgs_company_nm.astype("string"),
                                "elapsed_hours":((batch.issue_time-batch.pay_time).dt.total_seconds()/3600).to_numpy()})
        quantiles = pd.DataFrame({"pkg_no":batch.pkg_no,"q50":q[:,0],"q90":q[:,1],"q97":q[:,2]})
        for frame,name in ((pred,"predictions.csv"),(metadata,"test_metadata.csv"),(quantiles,"test_quantiles.csv")):
            frame.to_csv(output/name,index=False,header=first,mode="w" if first else "a")
        if seen < probe_rows:
            probe = batch.iloc[:probe_rows-seen].loc[:,list(TEST_COLUMNS)].copy()
            # Expand float32 values before text serialization to preserve their
            # actual binary value at replay, including split thresholds.
            for name in NUM_COLUMNS:
                probe[name] = probe[name].astype("float64")
            probes.append(probe)
        seen += len(batch)
        first = False
        print(f"P5 test predictions: {seen:,}",flush=True)
    if seen != p["raw_inputs"]["test"]["rows"]:
        raise ContractError("Test row count changed")
    probe = pd.concat(probes,ignore_index=True)
    probe.to_csv(output/"replay_inputs.csv",index=False,date_format="%Y-%m-%d %H:%M:%S")
    metadata, pred = read_float_csv(output/"test_metadata.csv"),read_float_csv(output/"predictions.csv")
    provider_predictions(metadata,pred.pred_hours).to_csv(output/"provider_predictions.csv",index=False)
    write_json(output/"inference_diagnostics.json",diagnostic)
    return diagnostic


def verify_seal(seal):
    if seal["payload_sha256"] != canonical_hash(seal["payload"]):
        raise ContractError("Executor seal checksum failed")
    e = seal["payload"]
    protocol = e["protocol"]
    if protocol["payload_sha256"] != canonical_hash(protocol["payload"]) or protocol["payload_sha256"] != e["protocol_sha256"]:
        raise ContractError("Final protocol checksum mismatch")
    if read_json(project_output(e["config"]["executor"]["lock_file"])) != seal:
        raise ContractError("Execution seal differs from its original preparation")
    runtime = {"python":platform.python_version(), **{name:version(name) for name in ("numpy","pandas","lightgbm","scipy")}}
    if runtime != protocol["payload"]["runtime"]:
        raise ContractError("Runtime differs from locked dependencies")
    for name,digest in {**protocol["payload"]["references"],**e["references"]}.items():
        if sha256(project_output(name)) != digest:
            raise ContractError(f"Execution dependency changed: {name}")
    for name,digest in {**protocol["payload"]["code_sha256"],**e["code_sha256"]}.items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name) != digest:
            raise ContractError(f"Execution code changed: {name}")
    return protocol["payload"]


def _verify_final(output, require_published=True):
    output = project_output(str(output))
    seal, summary = read_json(output/"execution_seal.json"),read_json(output/"summary.json")
    p = verify_seal(seal)
    if (summary["executor_sha256"] != seal["payload_sha256"] or summary["calibration_applied"] or
            summary["official_test_A"] is not None):
        raise ContractError("Unexpected final candidate/score metadata")
    for name,digest in summary["artifacts_sha256"].items():
        if sha256(output/name) != digest:
            raise ContractError(f"Final artifact changed: {name}")
    if project_output(p["config"]["run"]["final_output_dir"]) != output:
        raise ContractError("Output does not match the execution seal")
    test_path = project_output(p["raw_inputs"]["test"]["path"])
    if sha256(test_path) != p["raw_inputs"]["test"]["sha256"]:
        raise ContractError("Test source changed")
    model = AblationBundle.load(output/"model")
    if (model.training != p["config"]["training"] or model.feature_params != p["config"]["features"] or
            model.include_day_index or model.encoder.feature_names != p["model"]["derived_columns"] or
            model.fit_rows != seal["payload"]["audit_sample_rows"]):
        raise ContractError("Saved model differs from final plan")
    pred, qsaved, meta = [read_float_csv(output/name) for name in ("predictions.csv","test_quantiles.csv","test_metadata.csv")]
    if (tuple(pred.columns) != ("pkg_no","pred_hours") or tuple(qsaved.columns) != ("pkg_no","q50","q90","q97") or
            tuple(meta.columns) != ("pkg_no","lgs_company_nm","elapsed_hours")):
        raise ContractError("Final snapshot schema mismatch")
    rows = p["raw_inputs"]["test"]["rows"]
    if any(len(frame) != rows for frame in (pred,qsaved,meta)):
        raise ContractError("Final snapshot count mismatch")
    if not np.array_equal(pred.pkg_no,qsaved.pkg_no) or not np.array_equal(pred.pkg_no,meta.pkg_no):
        raise ContractError("Final snapshot key/order mismatch")
    q = qsaved[["q50","q90","q97"]].to_numpy(dtype=float)
    if not (np.isfinite(q) & (q > 0)).all() or (np.diff(q,axis=1)<0).any():
        raise ContractError("Invalid repaired quantiles")
    if (q < meta.elapsed_hours.to_numpy()[:,None]).any() or (pred.pred_hours < meta.elapsed_hours).any():
        raise ContractError("Promise precedes elapsed time")
    if not np.array_equal(promise(q,p["config"]["protocol"]["policy"]),pred.pred_hours.to_numpy()):
        raise ContractError("Final policy does not replay exactly")
    offset, diagnostic, source_keys = 0, {}, []
    for batch in test_batches(p):
        stop = offset+len(batch)
        expected = pred.iloc[offset:stop]
        if not np.array_equal(batch.pkg_no.to_numpy(),expected.pkg_no.to_numpy()):
            raise ContractError("Test keys/order differ from original source")
        provider = batch.lgs_company_nm.astype("string").to_numpy()
        elapsed = ((batch.issue_time-batch.pay_time).dt.total_seconds()/3600).to_numpy()
        if not np.array_equal(provider,meta.lgs_company_nm.iloc[offset:stop]) or not np.array_equal(elapsed,meta.elapsed_hours.iloc[offset:stop]):
            raise ContractError("Test provider/elapsed snapshot differs from source")
        actual, diag = model.predict(raw_inputs(batch))
        if not np.array_equal(actual,q[offset:stop]):
            raise ContractError("Full test model replay differs at exact float precision")
        merge_diagnostic(diagnostic,diag)
        source_keys.append(batch.pkg_no.astype("string"))
        offset = stop
        if offset % 500000 == 0 or offset == rows:
            print(f"P5 full model replay: {offset:,}/{rows:,}",flush=True)
    if offset != rows or diagnostic != read_json(output/"inference_diagnostics.json"):
        raise ContractError("Inference diagnostic/count replay failed")
    contract = validate_prediction(pred,pd.concat(source_keys,ignore_index=True))
    expected_groups = provider_predictions(meta,pred.pred_hours)
    saved_groups = pd.read_csv(output/"provider_predictions.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(expected_groups,saved_groups,check_dtype=False,rtol=1e-12,atol=1e-10)
    probe = read_float_csv(output/"replay_inputs.csv")
    if tuple(probe.columns) != TEST_COLUMNS or len(probe) != min(rows,seal["payload"]["config"]["executor"]["probe_rows"]):
        raise ContractError("Replay probe size/schema mismatch")
    actual, _ = model.predict(raw_inputs(normalize(probe,"test")))
    if not np.array_equal(probe.pkg_no.to_numpy(),pred.pkg_no.iloc[:len(probe)].to_numpy()) or not np.array_equal(actual,q[:len(probe)]):
        raise ContractError("Serialized input probe does not replay")
    if sha256(test_path) != p["raw_inputs"]["test"]["sha256"]:
        raise ContractError("Test source changed during final replay")
    submission = project_output(p["config"]["run"]["submission"])
    published = submission.exists()
    if (require_published and not published) or (published and sha256(submission) != sha256(output/"predictions.csv")):
        raise ContractError("Published submission missing or differs from accepted predictions")
    result = {"passed":True,"executor_sha256":seal["payload_sha256"],"prediction_contract":contract,
              "full_model_replay_rows":rows,"serialized_input_probe_rows":len(probe),"calibration_applied":False,
              "official_test_A":None,"submission_published":published,"submission_sha256":sha256(output/"predictions.csv"),
              "scope":"Sealed inputs/code/roles, saved model, all test predictions and diagnostics replayed; no test truth or new frozen evaluation"}
    write_json(output/"verification.json",result)
    return result


def verify_final(output, require_published=True):
    output = project_output(str(output))
    owner = read_json(output/"execution_seal.json")["payload"]["protocol"]["payload"]
    if project_output(owner["config"]["run"]["final_output_dir"]) != output:
        raise ContractError("Verification directory is not the sealed final output")
    try:
        return _verify_final(output,require_published=require_published)
    except Exception as exc:
        # A failed fresh check must not leave the previous PASS as the current
        # verification receipt. Model/prediction artifacts remain untouched.
        write_json(output/"verification.json",{"passed":False,"error":str(exc)})
        write_json(output/"status.json",{"state":"failed","stage":"verification","error":str(exc)})
        raise


def publish_prediction(source, target):
    """Atomic publication, no replacement of an existing different file."""
    digest = sha256(source)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha256(target) != digest:
            raise ContractError("Submission exists with different content; refusing overwrite")
        return digest
    handle = tempfile.NamedTemporaryFile(dir=target.parent,prefix=".p5_publish_",suffix=".tmp",delete=False)
    temporary = Path(handle.name)
    try:
        with handle, source.open("rb") as inp:
            shutil.copyfileobj(inp,handle)
            handle.flush()
            os.fsync(handle.fileno())
        if sha256(temporary) != digest:
            raise ContractError("Publication copy checksum mismatch")
        if os.name == "nt":
            # Windows rename fails if destination already exists.
            os.rename(temporary,target)
        else:
            os.link(temporary,target)
        if sha256(target) != digest:
            raise ContractError("Published CSV checksum mismatch")
        return digest
    finally:
        if temporary.exists():
            temporary.unlink()


def finalize_publication(output, verification):
    summary = read_json(output/"summary.json")
    seal = read_json(output/"execution_seal.json")
    p = seal["payload"]["protocol"]["payload"]
    if (not verification.get("passed") or verification["executor_sha256"] != seal["payload_sha256"] or
            verification["submission_sha256"] != sha256(output/"predictions.csv")):
        raise ContractError("Publication requires an unchanged verified prediction file")
    target = project_output(p["config"]["run"]["submission"])
    digest = publish_prediction(output/"predictions.csv",target)
    verification["submission_published"] = True
    verification["submission_sha256"] = digest
    write_json(output/"verification.json",verification)
    summary.update(state="complete",verification_passed=True,submission=str(target.relative_to(PROJECT_ROOT)),submission_sha256=digest)
    write_json(output/"summary.json",summary)
    write_json(output/"status.json",{"state":"complete","verification_passed":True,"submission":str(target.relative_to(PROJECT_ROOT)),
                                     "training_started":True,"test_predictions_generated":True,"calibration_applied":False})
    return summary


def verify_and_publish(output):
    """Resume a verification/publication failure; never refit or predict new policy."""
    output = project_output(str(output))
    # Validate ownership before any status write, so a wrong CLI directory can
    # never overwrite a historical run's status file.
    owner = read_json(output/"execution_seal.json")["payload"]["protocol"]["payload"]
    if project_output(owner["config"]["run"]["final_output_dir"]) != output:
        raise ContractError("Recovery directory is not the sealed final output")
    try:
        verification = verify_final(output,require_published=False)
        return finalize_publication(output,verification)
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","stage":"verification/publication","error":str(exc)})
        raise


def run_final(config_path):
    started = time.monotonic()
    seal = prepare_final_execution(config_path)
    e, p = seal["payload"],seal["payload"]["protocol"]["payload"]
    run = p["config"]["run"]
    output, submission = project_output(run["final_output_dir"]),project_output(run["submission"])
    claim = project_output(e["config"]["executor"]["lock_file"]).parent/"final_executions"/f"{e['identity']}.claim.json"
    if claim.exists() or output.exists() or submission.exists():
        raise ContractError("Final execution/output already exists; use verify-final or review the saved failure, never retrain over it")
    print("P5 checking original train/test fingerprints",flush=True)
    for kind,info in p["raw_inputs"].items():
        if sha256(project_output(info["path"])) != info["sha256"]:
            raise ContractError(f"Raw {kind} input changed")
    output.mkdir(parents=True)
    exclusive_json(claim,{"identity":e["identity"],"executor_sha256":seal["payload_sha256"],"output_dir":str(output.relative_to(PROJECT_ROOT))})
    write_json(output/"execution_seal.json",seal)
    write_json(output/"status.json",{"state":"running","stage":"loading_source_roles"})
    try:
        audit, keys, _ = check_role_evidence(e["protocol"])
        fit, source_counts = load_final_sample(e["protocol"],keys)
        if source_counts != audit["counts"]:
            raise ContractError("Source role counts differ from audit")
        for kind,info in p["raw_inputs"].items():
            if sha256(project_output(info["path"])) != info["sha256"]:
                raise ContractError(f"Raw {kind} changed during role loading")
        directory = output/"model"
        directory.mkdir()
        keys["fit_sample"].to_csv(directory/"training_keys.csv",index=False)
        if sha256(directory/"training_keys.csv") != audit["role_files_sha256"]["fit_sample.csv"]:
            raise ContractError("Final training keys differ from sealed sample")
        info = {"trained_rows":len(fit),"eligible_rows":audit["counts"]["fit_eligible"],
                "provider_counts":{str(k):int(v) for k,v in fit.lgs_company_nm.value_counts().items() if v},
                "issue_min":str(fit.issue_time.min()),"issue_max":str(fit.issue_time.max()),"sign_max":str(fit.sign_time.max()),
                "label_mean":float(fit[LABEL].mean()),"role_counts_rechecked":source_counts,
                "training_keys_sha256":sha256(directory/"training_keys.csv"),"calibration_rows_used":0}
        write_json(output/"training_manifest.json",info)
        del keys
        write_json(output/"status.json",{"state":"running","stage":"training","training_started":True})
        print(f"P5 fitting fixed raw m14: {len(fit):,} rows",flush=True)
        model = AblationBundle(p["config"]["training"],p["config"]["features"],include_day_index=False).fit(raw_inputs(fit),fit[LABEL])
        model.save(directory)
        del fit,model
        gc.collect()
        model = AblationBundle.load(directory)
        if model.encoder.feature_names != p["model"]["derived_columns"]:
            raise ContractError("Final feature registry differs from sealed plan")
        write_json(output/"status.json",{"state":"running","stage":"inference","training_started":True})
        diagnostic = write_predictions(model,p,output,e["config"]["executor"]["probe_rows"])
        del model
        gc.collect()
        summary = {"state":"pending_verification","executor_sha256":seal["payload_sha256"],"protocol_sha256":e["protocol_sha256"],
                   "model":"no_dates_m14","policy":"Q90_Q97","trained_rows":info["trained_rows"],
                   "test_rows":diagnostic["rows"],"calibration_applied":False,"official_test_A":None,
                   "frozen_evaluated":False,"new_independent_acceptance_performed":False,
                   "elapsed_before_verification_seconds":time.monotonic()-started,"peak_memory_measured":False,
                   "artifacts_sha256":{str(path.relative_to(output)):sha256(path) for path in output.rglob("*")
                                       if path.is_file() and path.name not in ("status.json","summary.json","verification.json")}}
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"running","stage":"verification","training_started":True})
        print("P5 restoring model and replaying the complete test set before publication",flush=True)
        result = verify_and_publish(output)
        result["total_elapsed_seconds"] = time.monotonic()-started
        write_json(output/"summary.json",result)
        return result
    except Exception as exc:
        previous = read_json(output/"status.json")
        write_json(output/"status.json",{"state":"failed","failed_stage":previous.get("stage"),"error":str(exc),
                                         "training_started":previous.get("training_started",False),
                                         "prediction_staging_exists":(output/"predictions.csv").exists(),
                                         "submission_published":submission.exists()})
        raise
