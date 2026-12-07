"""O3: independent remaining-time target experiment after verified O2."""

import gc
from importlib.metadata import version
from pathlib import Path
import platform
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationEncoder,mature_fit
from .baseline_run import load_role,project_output,write_json
from .contracts import ContractError,LABEL
from .evaluation import PROJECT_ROOT
from .final_protocol import seal_protocol
from .final_run import normalize,read_float_csv
from .frozen_run import canonical_hash
from .fusion_run import SCORES,load_window,read_json,score_aligned
from .profiling import sha256
from .quantile_features import NUM_COLUMNS,RAW_COLUMNS,raw_inputs
from .quantile_model import promise,sample_fit
from .quantile_run import load_parcels
from .remaining_model import RemainingBundle,TARGET_SPEC,remaining_target

CODE_FILES=("remaining_model.py","remaining_run.py","ablation_model.py","quantile_model.py","quantile_features.py","quantile_run.py",
            "baseline_run.py","evaluation.py","contracts.py","temporal.py","data.py","final_run.py","final_protocol.py","frozen_run.py","profiling.py","fusion_run.py")


def runtime():
    return {"python":platform.python_version(),**{n:version(n) for n in ("numpy","pandas","lightgbm","scipy")}}


def prepare_remaining(config_path):
    config_path=Path(config_path).resolve()
    config=tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(config)!={"data","run"} or set(config["data"])!={"previous_summary"} or set(config["run"])!={"lock_file","output_dir"}:
        raise ContractError("O3 fixes remaining targets; no hyperparameter or weighting overrides")
    previous_path=project_output(config["data"]["previous_summary"])
    previous=read_json(previous_path)
    parent=read_json(previous_path.parent/"protocol.json")
    receipt=read_json(previous_path.parent/"verification.json")
    status=read_json(previous_path.parent/"status.json")
    if (previous["state"]!="complete" or status["state"]!="complete" or not receipt["passed"] or
            previous["frozen_evaluated"] or previous["test_predictions_generated"] or previous["P5_replaced"]):
        raise ContractError("Finish and verify O2 before O3")
    pp=parent["payload"]
    if canonical_hash(pp)!=parent["payload_sha256"] or "weight_spec" not in pp:
        raise ContractError("O3 expects the completed O2 parent protocol")
    refs={}
    def track(path,expected=None):
        digest=sha256(path)
        if expected is not None and digest!=expected: raise ContractError(f"O3 dependency changed: {path.name}")
        refs[str(path.relative_to(PROJECT_ROOT))]=digest
    for name,digest in pp["references"].items(): track(project_output(name),digest)
    for name,digest in pp["code_sha256"].items(): track(PROJECT_ROOT/"src/f4_eta"/name,digest)
    for name,digest in previous["artifacts_sha256"].items(): track(previous_path.parent/name,digest)
    parent_lock_path=project_output(pp["config"]["run"]["lock_file"])
    if read_json(parent_lock_path)!=parent: raise ContractError("O2 source seal differs from its execution snapshot")
    for path in (previous_path,previous_path.parent/"status.json",previous_path.parent/"verification.json",parent_lock_path,
                 config_path,PROJECT_ROOT/"scripts/run_o3_remaining.py",PROJECT_ROOT/"scripts/run_o3_remaining.ps1"):
        track(path)
    context={k:pp[k] for k in ("source","windows","training","features","raw_train","raw_train_sha256","chunk_size","control_models","runtime")}
    if runtime()!=context["runtime"]: raise ContractError("O3 must retain the control runtime")
    if len(context["windows"])!=2 or len({w["name"] for w in context["windows"]})!=2 or any(w["purpose"]!="development" for w in context["windows"]):
        raise ContractError("O3 only scores the two existing development windows")
    o1path=project_output(pp["config"]["data"]["o1_summary"])
    o1p=read_json(o1path.parent/"protocol.json")["payload"]
    protected_final=project_output(o1p["config"]["data"]["protected_final_summary"])
    output=project_output(config["run"]["output_dir"])
    for path in (previous_path.parent,project_output(context["source"]),project_output(context["control_models"]).parent,protected_final.parent):
        if output.is_relative_to(path) or path.is_relative_to(output): raise ContractError("O3 output overlaps protected evidence")
    lock_path=project_output(config["run"]["lock_file"])
    if lock_path.is_relative_to(output) or lock_path in (previous_path,protected_final): raise ContractError("O3 lock must be separate from output/input evidence")
    payload={**context,"config":config,"target_spec":TARGET_SPEC,"references":refs,
             "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
             "sample_weights":"none","selection_rule":"No window A worse than raw; then lowest mean A; raw wins ties; B2 reference only",
             "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False}
    return seal_protocol(lock_path,payload)


def select_remaining(table):
    if (set(table.candidate)!={"raw","remaining","B2"} or table.window.nunique()!=2 or table.duplicated(["window","candidate"]).any() or
            not table.groupby("candidate").size().eq(2).all()): raise ContractError("O3 needs three methods on both windows")
    raw=table[table.candidate.eq("raw")].set_index("window").A
    rows=[]
    for name,group in table.groupby("candidate"):
        delta=group.set_index("window").A-raw
        rows.append({"candidate":name,**{k:float(group[k].mean()) for k in SCORES},"worst_window_A":float(group.A.max()),
                     "std_A":float(group.A.std(ddof=0)),"worst_delta_vs_raw":float(delta.max()),
                     "eligible":bool(name!="B2" and (delta<=1e-8).all()),"prefer_raw":0 if name=="raw" else 1})
    rank=pd.DataFrame(rows).sort_values(["eligible","A","worst_window_A","prefer_raw","candidate"],ascending=[False,True,True,True,True],kind="stable").reset_index(drop=True)
    return str(rank.iloc[0].candidate),rank


def write_scores(output,name,cached,predictions):
    rows,service,raw_groups=[],[],None
    for candidate,pred in predictions:
        metrics,groups=score_aligned(cached,pred)
        write_json(output/"metrics"/f"{name}.{candidate}.json",metrics)
        groups.to_csv(output/"metrics"/f"{name}.{candidate}.groups.csv",index=False)
        if candidate=="raw": raw_groups=groups.set_index("service_provider")
        rows.append({"window":name,"candidate":candidate,**{k:metrics[k] for k in SCORES},"rows":len(cached),
                     "prediction_mean":metrics["prediction"]["mean_hours"],"on_time_bad_providers":metrics["on_time_bad_providers"],"severe_bad_providers":metrics["severe_bad_providers"]})
        for row in groups.to_dict("records"):
            g=row["service_provider"]
            service.append({"window":name,"candidate":candidate,**row,"delta_pen_ontime_vs_raw":row["pen_ontime"]-float(raw_groups.loc[g,"pen_ontime"]),
                            "delta_pen_severe_vs_raw":row["pen_severe"]-float(raw_groups.loc[g,"pen_severe"])})
    return rows,service


def run_remaining(config_path):
    started=time.monotonic()
    lock=prepare_remaining(config_path)
    p=lock["payload"]
    output=project_output(p["config"]["run"]["output_dir"])
    if output.exists(): raise ContractError("O3 output exists; retain evidence and verify instead of retraining")
    train_path=project_output(p["raw_train"])
    print("O3 checking original train fingerprint",flush=True)
    if sha256(train_path)!=p["raw_train_sha256"]: raise ContractError("O3 raw input changed")
    output.mkdir(parents=True)
    for folder in ("models","metrics","predictions"): (output/folder).mkdir()
    write_json(output/"protocol.json",lock)
    write_json(output/"status.json",{"state":"running","stage":"loading"})
    try:
        parcels=load_parcels(train_path,"train",p["chunk_size"])
        rows,service=[],[]
        for stat in p["windows"]:
            name=stat["name"]
            write_json(output/"status.json",{"state":"running","stage":name})
            fit=load_role(parcels,stat,"fit")
            eligible=mature_fit(fit,stat["fit_cut"],14)
            sampled=sample_fit(eligible,p["training"]["max_train_rows"],p["training"]["seed"])
            y,info=remaining_target(sampled)
            directory=output/"models"/name
            directory.mkdir()
            sampled[["pkg_no"]].to_csv(directory/"training_keys.csv",index=False)
            control=project_output(p["control_models"])/name/"no_dates_m14"
            if sha256(directory/"training_keys.csv")!=sha256(control/"training_keys.csv"): raise ContractError("O3 fit keys differ from raw m14")
            model=RemainingBundle(p["training"],p["features"],False).fit(raw_inputs(sampled),y)
            anchor=AblationEncoder.load(control/"encoder.json")
            if model.encoder.categories!=anchor.categories or model.encoder.numeric!=anchor.numeric or model.encoder.feature_names!=anchor.feature_names:
                raise ContractError("O3 preprocessing differs from raw m14")
            write_json(directory/"training_manifest.json",{"rows":len(sampled),"fit_cut":stat["fit_cut"],"maturity_days":14,
                       "training_keys_sha256":sha256(directory/"training_keys.csv"),"same_keys_and_preprocessing_as_control":True,
                       "issue_max":str(sampled.issue_time.max()),"sign_max":str(sampled.sign_time.max()),"target":info,"target_spec":TARGET_SPEC,"sample_weights":"none"})
            model.save(directory)
            del fit,eligible,sampled,model,y
            gc.collect()
            model=RemainingBundle.load(directory)
            validation=load_role(parcels,stat,"validation")
            _,val_target=remaining_target(validation)
            write_json(output/"metrics"/f"{name}.validation_target_audit.json",val_target)
            cached,b2=load_window(project_output(p["source"]),stat)
            if (not np.array_equal(validation.pkg_no,cached.pkg_no) or not np.array_equal(validation[LABEL],cached[LABEL]) or
                    not np.array_equal(validation.lgs_company_nm.astype("string"),cached.lgs_company_nm)): raise ContractError("O3 validation differs from cached anchors")
            q,diagnostic=model.predict(raw_inputs(validation))
            values=promise(q,"Q90_Q97")
            pd.DataFrame({"pkg_no":validation.pkg_no,"q50":q[:,0],"q90":q[:,1],"q97":q[:,2]}).to_csv(output/"predictions"/f"{name}.quantiles.csv",index=False)
            pd.DataFrame({"pkg_no":validation.pkg_no,"pred_hours":values}).to_csv(output/"predictions"/f"{name}.remaining.csv",index=False)
            probe=validation.iloc[:2000].loc[:,["pkg_no",*RAW_COLUMNS]].copy()
            for col in NUM_COLUMNS: probe[col]=probe[col].astype("float64")
            probe.to_csv(output/"predictions"/f"{name}.probe.csv",index=False,date_format="%Y-%m-%d %H:%M:%S")
            write_json(output/"metrics"/f"{name}.diagnostic.json",diagnostic)
            new_rows,new_service=write_scores(output,name,cached,(("raw",cached.base_hours.to_numpy()),("remaining",values),("B2",b2)))
            rows.extend(new_rows)
            service.extend(new_service)
            del validation,cached,model,q,values
            gc.collect()
            print(f"O3 {name}: remaining-target model and unchanged anchors scored",flush=True)
        del parcels
        if sha256(train_path)!=p["raw_train_sha256"]: raise ContractError("O3 raw input changed during experiment")
        table=pd.DataFrame(rows)
        selected,ranking=select_remaining(table)
        table.to_csv(output/"experiment_metrics.csv",index=False)
        ranking.to_csv(output/"development_ranking.csv",index=False)
        pd.DataFrame(service).to_csv(output/"service_metrics.csv",index=False)
        delta=table.copy()
        raw=table[table.candidate.eq("raw")].set_index("window")
        for key in SCORES: delta[f"delta_{key}_vs_raw"]=delta[key]-delta.window.map(raw[key])
        delta.to_csv(output/"paired_deltas.csv",index=False)
        summary={"state":"pending_verification","selected_development_candidate":selected,"mean_A":float(ranking.iloc[0].A),"raw_mean_A":float(raw.A.mean()),
                 "metric_records":len(rows),"target_spec":TARGET_SPEC,"frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False,
                 "elapsed_before_verification_seconds":time.monotonic()-started,
                 "artifacts_sha256":{str(path.relative_to(output)):sha256(path) for path in output.rglob("*") if path.is_file() and path.name!="status.json"}}
        write_json(output/"summary.json",summary)
        check=verify_remaining(output)
        summary.update(state="complete",verification_passed=check["passed"],total_elapsed_seconds=time.monotonic()-started)
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"complete","verification_passed":True,"selected_development_candidate":selected})
        return summary
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","error":str(exc)})
        raise


def verify_remaining(output):
    output=project_output(str(output))
    lock,summary=read_json(output/"protocol.json"),read_json(output/"summary.json")
    p=lock["payload"]
    if canonical_hash(p)!=lock["payload_sha256"] or p["target_spec"]!=TARGET_SPEC or p["sample_weights"]!="none": raise ContractError("O3 target protocol changed")
    if runtime()!=p["runtime"]: raise ContractError("O3 runtime changed")
    for name,digest in p["references"].items():
        if sha256(project_output(name))!=digest: raise ContractError(f"O3 dependency changed: {name}")
    for name,digest in p["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name)!=digest: raise ContractError(f"O3 code changed: {name}")
    for name,digest in summary["artifacts_sha256"].items():
        if sha256(output/name)!=digest: raise ContractError(f"O3 artifact changed: {name}")
    rows=[]
    for stat in p["windows"]:
        name=stat["name"]
        cached,b2=load_window(project_output(p["source"]),stat)
        _,val_info=remaining_target(cached)
        if val_info!=read_json(output/"metrics"/f"{name}.validation_target_audit.json"): raise ContractError("O3 target audit does not replay")
        directory=output/"models"/name
        model=RemainingBundle.load(directory)
        manifest=read_json(directory/"training_manifest.json")
        control=project_output(p["control_models"])/name/"no_dates_m14"
        anchor=AblationEncoder.load(control/"encoder.json")
        if (model.training!=p["training"] or model.feature_params!=p["features"] or model.include_day_index or model.fit_rows!=manifest["rows"] or
                manifest["sample_weights"]!="none" or manifest["target_spec"]!=TARGET_SPEC or sha256(directory/"training_keys.csv")!=sha256(control/"training_keys.csv") or
                model.encoder.categories!=anchor.categories or model.encoder.numeric!=anchor.numeric or model.encoder.feature_names!=anchor.feature_names):
            raise ContractError("O3 model/cohort/preprocessing differs from control")
        pred=read_float_csv(output/"predictions"/f"{name}.remaining.csv")
        qfile=read_float_csv(output/"predictions"/f"{name}.quantiles.csv")
        q=qfile[["q50","q90","q97"]].to_numpy(dtype=float)
        if (not np.array_equal(pred.pkg_no,cached.pkg_no) or not np.array_equal(qfile.pkg_no,cached.pkg_no) or
                not (np.isfinite(q)&(q>0)).all() or (np.diff(q,axis=1)<0).any() or (q<cached.elapsed_hours.to_numpy()[:,None]).any() or
                not np.array_equal(pred.pred_hours,promise(q,"Q90_Q97"))): raise ContractError("O3 total-hour prediction contract failed")
        probe=read_float_csv(output/"predictions"/f"{name}.probe.csv")
        if tuple(probe.columns)!=("pkg_no",*RAW_COLUMNS) or len(probe)!=min(2000,len(cached)): raise ContractError("O3 probe schema/count mismatch")
        actual,_=model.predict(raw_inputs(normalize(probe,"test")))
        if not np.array_equal(probe.pkg_no,cached.pkg_no.iloc[:len(probe)]) or not np.array_equal(actual,q[:len(probe)]): raise ContractError("O3 translated model does not replay")
        for candidate,values in (("raw",cached.base_hours.to_numpy()),("remaining",pred.pred_hours.to_numpy()),("B2",b2)):
            metrics,groups=score_aligned(cached,values)
            saved=read_json(output/"metrics"/f"{name}.{candidate}.json")
            for key in (*SCORES,"actual_mean"):
                if not np.isclose(metrics[key],saved[key],rtol=1e-10,atol=1e-8): raise ContractError("O3 official score replay failed")
            pd.testing.assert_frame_equal(groups,pd.read_csv(output/"metrics"/f"{name}.{candidate}.groups.csv"),check_dtype=False,rtol=1e-10,atol=1e-10)
            rows.append({"window":name,"candidate":candidate,**{k:metrics[k] for k in SCORES}})
    table=pd.DataFrame(rows)
    stored=pd.read_csv(output/"experiment_metrics.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(table,stored.loc[:,table.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    selected,rank=select_remaining(table)
    if selected!=summary["selected_development_candidate"]: raise ContractError("O3 selection does not replay")
    pd.testing.assert_frame_equal(rank,pd.read_csv(output/"development_ranking.csv"),check_dtype=False,rtol=1e-10,atol=1e-10)
    delta=pd.read_csv(output/"paired_deltas.csv",float_precision="round_trip")
    raw=table[table.candidate.eq("raw")].set_index("window")
    for key in SCORES: np.testing.assert_allclose(delta[f"delta_{key}_vs_raw"],delta[key]-delta.window.map(raw[key]),rtol=1e-10,atol=1e-8)
    result={"passed":True,"metric_records":len(rows),"selected_development_candidate":selected,
            "scope":"Unweighted remaining target, same-sample control, saved translated model/probes, all total-hour scores and groups replayed",
            "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False}
    write_json(output/"verification.json",result)
    return result
