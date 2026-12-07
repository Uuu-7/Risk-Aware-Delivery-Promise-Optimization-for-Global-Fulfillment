"""Portable competition handoff: frozen inference, verification and refit.

This adapter verifies the transport manifest rather than requiring every
historical experiment referenced by the original execution seal.
"""

from collections import Counter
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import json
import platform
import tempfile

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .baseline_run import project_output, write_json
from .calibration import ResidualCalibrator
from .contracts import BASE_COLUMNS, ContractError, LABEL, header
from .data import iter_batches
from .evaluation import PROJECT_ROOT, validate_prediction
from .final_run import read_keys, read_float_csv, normalize, publish_prediction
from .maturity_final import source_roles, fit_calibration, write_test
from .maturity_protocol import role_masks, ROLES
from .profiling import sha256
from .quantile_features import RAW_COLUMNS
from .quantile_model import promise, sample_fit
from .temporal import parse_time

MANIFEST=PROJECT_ROOT/"artifacts/delivery_manifest.json"


def load_manifest(path=MANIFEST,source_only=False):
    m=json.loads(Path(path).read_text(encoding="utf-8"))
    if m.get("format_version")!=1: raise ContractError("Unsupported delivery format")
    required=set(m.get("required_for_refit",m["files_sha256"])) if source_only else set(m["files_sha256"])
    for relative,digest in m["files_sha256"].items():
        if relative not in required: continue
        if sha256(project_output(relative))!=digest: raise ContractError(f"Delivery artifact changed: {relative}")
    if platform.python_version_tuple()[:2]!=("3","12"): raise ContractError("Python 3.12 is required")
    for package,expected in m["runtime"].items():
        if package!="python" and version(package)!=expected: raise ContractError(f"Install pinned dependency: {package}=={expected}")
    return m


def load_bundle(m):
    run=project_output(m["final_run"])
    model=AblationBundle.load(run/"model")
    cal=ResidualCalibrator.from_dict(json.loads((run/"calibration/calibrator.json").read_text(encoding="utf-8")))
    p=m["recipe"]
    if (model.training!=p["config"]["training"] or model.feature_params!=p["config"]["features"] or model.include_day_index or
            model.encoder.feature_names!=p["model"]["derived_columns"] or cal.to_dict()["spec"]!=p["calibrator"]):
        raise ContractError("Delivery model/calibrator differs from the frozen recipe")
    return model,cal


def infer_file(m,input_path,output_path):
    input_path,output_path=project_output(str(input_path)),project_output(str(output_path))
    if output_path.exists() or str(output_path.relative_to(PROJECT_ROOT)) in m["files_sha256"]:
        raise ContractError("Prediction target exists or overlaps delivered evidence")
    columns=header(input_path)
    required={"pkg_no",*RAW_COLUMNS}
    if not required.issubset(columns) or set(columns)-set(BASE_COLUMNS): raise ContractError("Input must contain only decision-time fields, including pkg_no and the 19 model inputs")
    model,cal=load_bundle(m)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    handle=tempfile.NamedTemporaryFile(dir=output_path.parent,prefix=".f4_infer_",suffix=".csv",delete=False)
    staging=Path(handle.name); handle.close()
    first=True; keys=[]
    try:
        for frame in pd.read_csv(input_path,dtype="string",keep_default_na=False,encoding="utf-8-sig",chunksize=m["recipe"]["config"]["data"]["chunk_size"]):
            batch=normalize(frame.loc[:,["pkg_no",*RAW_COLUMNS]],"test")
            if (batch.issue_time<pd.Timestamp(m["recipe"]["config"]["protocol"]["as_of"])).any(): raise ContractError("Issue time predates the frozen origin")
            q,_=model.predict(batch.loc[:,list(RAW_COLUMNS)])
            elapsed=(batch.issue_time-batch.pay_time).dt.total_seconds()/3600
            values,_=cal.predict(batch.lgs_company_nm,promise(q,"Q90_Q97"),elapsed)
            pd.DataFrame({"pkg_no":batch.pkg_no,"pred_hours":values}).to_csv(staging,index=False,header=first,mode="w" if first else "a")
            keys.append(batch.pkg_no); first=False
        if not keys: raise ContractError("Empty prediction input")
        pred=read_float_csv(staging)
        contract=validate_prediction(pred,pd.concat(keys,ignore_index=True))
        digest=publish_prediction(staging,output_path)
        return {"passed":True,"rows":len(pred),"prediction_contract":contract,"output":str(output_path.relative_to(PROJECT_ROOT)),"sha256":digest,"training_performed":False,"official_test_A":None}
    finally:
        staging.unlink(missing_ok=True)


def verify_delivery(manifest_path=MANIFEST,full=False):
    m=load_manifest(manifest_path)
    model,cal=load_bundle(m)
    run=project_output(m["final_run"])
    pred=read_float_csv(project_output(m["submission"]))
    meta=read_float_csv(run/"test_metadata.csv")
    contract=validate_prediction(pred,meta.pkg_no)
    if sha256(project_output(m["submission"]))!=m["submission_sha256"]: raise ContractError("Submitted CSV fingerprint differs")
    values,diag=cal.predict(meta.lgs_company_nm,meta.base_hours,meta.elapsed_hours)
    if not np.array_equal(values,pred.pred_hours): raise ContractError("Every saved calibrated policy must replay exactly")
    probe=read_float_csv(run/"replay_inputs.csv")
    q,_=model.predict(normalize(probe,"test").loc[:,list(RAW_COLUMNS)])
    actual,_=cal.predict(probe.lgs_company_nm,promise(q,"Q90_Q97"),(parse_time(probe.issue_time)-parse_time(probe.pay_time)).dt.total_seconds()/3600)
    if not np.array_equal(probe.pkg_no,pred.pkg_no.iloc[:len(probe)]) or not np.array_equal(actual,pred.pred_hours.iloc[:len(probe)]): raise ContractError("Native input probes differ")
    replay_rows=len(probe)
    if full:
        test=project_output(m["recipe"]["raw_inputs"]["test"]["path"])
        if sha256(test)!=m["recipe"]["raw_inputs"]["test"]["sha256"]: raise ContractError("Official test CSV fingerprint differs")
        offset=0
        for raw in iter_batches(test,"test",columns=("pkg_no",*RAW_COLUMNS),chunk_size=m["recipe"]["config"]["data"]["chunk_size"]):
            batch=normalize(raw,"test"); stop=offset+len(batch)
            q,_=model.predict(batch.loc[:,list(RAW_COLUMNS)])
            actual,_=cal.predict(batch.lgs_company_nm,promise(q,"Q90_Q97"),(batch.issue_time-batch.pay_time).dt.total_seconds()/3600)
            if not np.array_equal(batch.pkg_no,pred.pkg_no.iloc[offset:stop]) or not np.array_equal(actual,pred.pred_hours.iloc[offset:stop]): raise ContractError("Full native delivery replay differs")
            offset=stop
        if offset!=len(pred): raise ContractError("Incomplete native delivery replay")
        replay_rows=offset
    return {"passed":True,"scope":"Portable manifest, full saved calibrated policies and native probes"+(" plus full official-test native inference" if full else "; raw official data not required"),
        "checked_files":len(m["files_sha256"]),"prediction_contract":contract,"native_replay_rows":replay_rows,"calibration_diagnostics":diag,
        "submission_sha256":m["submission_sha256"],"runtime_python":platform.python_version(),"original_python":m["runtime"]["python"],"official_test_A":None,"training_performed":False}


def reproduce(manifest_path=MANIFEST,output_dir="reproduced/o5_refit"):
    m=load_manifest(manifest_path,source_only=True); p=deepcopy(m["recipe"])
    out=project_output(output_dir)
    if out.exists(): raise ContractError("Reproduction output exists; refusing overwrite")
    protected=[project_output(n) for n in m["files_sha256"]]+[project_output(v["path"]) for v in p["raw_inputs"].values()]
    if any(v.is_relative_to(out) or out.is_relative_to(v) for v in protected): raise ContractError("Reproduction output overlaps evidence")
    for kind,info in p["raw_inputs"].items():
        if sha256(project_output(info["path"]))!=info["sha256"]: raise ContractError(f"Official {kind} CSV fingerprint differs")
    out.mkdir(parents=True); write_json(out/"status.json",{"state":"running","stage":"role_reconstruction"})
    try:
        roles=out/"roles"; roles.mkdir()
        for n in ("fit_eligible","calibration","calibration_cohort"): (roles/f"{n}.csv").write_text("row_id,pkg_no\n",encoding="utf-8")
        counts=Counter({n:0 for n in (*ROLES,"source_rows")})
        for batch in iter_batches(project_output(p["raw_inputs"]["train"]["path"]),"train",columns=("pkg_no","issue_time","sign_time"),chunk_size=p["config"]["data"]["chunk_size"]):
            offset=counts["source_rows"]
            for col in ("issue_time","sign_time"): batch[col]=parse_time(batch[col])
            masks=role_masks(batch,p["config"]["protocol"])
            for n,mask in masks.items(): counts[n]+=int(mask.sum())
            for n,mask in (("fit_eligible",masks["fit_eligible"]),("calibration",masks["calibration"]),("calibration_cohort",masks["calibration"]|masks["calibration_unavailable"])):
                pd.DataFrame({"row_id":offset+np.flatnonzero(mask.to_numpy()),"pkg_no":batch.loc[mask,"pkg_no"].to_numpy()}).to_csv(roles/f"{n}.csv",index=False,header=False,mode="a")
            counts["source_rows"]+=len(batch)
        fit_keys=read_keys(roles/"fit_eligible.csv")
        sample_fit(fit_keys,p["config"]["training"]["max_train_rows"],p["config"]["training"]["seed"]).to_csv(roles/"fit_sample.csv",index=False)
        keys={n:read_keys(roles/f"{n}.csv") for n in ("fit_eligible","fit_sample","calibration","calibration_cohort")}
        for n in keys:
            if sha256(roles/f"{n}.csv")!=m["audit_role_files_sha256"][f"{n}.csv"]: raise ContractError(f"Role reconstruction differs from accepted run: {n}")
        if dict(counts)!=m["audit_counts"]: raise ContractError("Reconstructed role counts differ")
        fit,cal,loaded=source_roles(p,keys)
        if loaded!=dict(counts): raise ContractError("Role loading counts differ")
        write_json(out/"status.json",{"state":"running","stage":"training_fixed_recipe"})
        model=AblationBundle(p["config"]["training"],p["config"]["features"],False).fit(fit.loc[:,list(RAW_COLUMNS)],fit[LABEL])
        model.save(out/"model"); del model,fit,keys,fit_keys
        model=AblationBundle.load(out/"model")
        (out/"calibration").mkdir()
        calibrator=fit_calibration(model,cal,p,out,2000)
        del cal
        write_test(model,calibrator,p,out,2000)
        result={"state":"complete","fixed_recipe_reproduced":True,"training_performed":True,"protocol_tuned":False,
            "role_counts":dict(counts),"submitted_sha256":m["submission_sha256"],"refit_sha256":sha256(out/"predictions.csv"),
            "bit_exact_prediction_match":sha256(out/"predictions.csv")==m["submission_sha256"],"official_test_A":None,
            "note":"Exact frozen-model replay is the primary check. Refit bits can differ across platforms/builds; inspect this comparison rather than silently replacing the accepted candidate."}
        for info in p["raw_inputs"].values():
            if sha256(project_output(info["path"]))!=info["sha256"]: raise ContractError("Raw input changed during reproduction")
        write_json(out/"summary.json",result); write_json(out/"status.json",{"state":"complete","bit_exact_prediction_match":result["bit_exact_prediction_match"]})
        return result
    except Exception as exc:
        write_json(out/"status.json",{"state":"failed","error":str(exc)})
        raise
