"""O4 causal-history feature ablation against raw m14, not stacked with O3."""

import gc
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationEncoder,mature_fit
from .baseline_run import load_role,project_output,write_json
from .calibration_run import assert_scores
from .contracts import ContractError,LABEL
from .evaluation import PROJECT_ROOT
from .final_protocol import seal_protocol
from .final_run import normalize,read_float_csv
from .frozen_run import canonical_hash
from .fusion_run import SCORES,load_window,read_json,score_aligned
from .history_model import HISTORY_FEATURES,HISTORY_SPEC,HistoryStore,HistoryBundle
from .profiling import sha256
from .quantile_features import NUM_COLUMNS,RAW_COLUMNS,raw_inputs
from .quantile_model import promise,sample_fit
from .quantile_run import load_parcels
from .remaining_run import runtime,write_scores

CODE_FILES=("history_model.py","history_run.py","remaining_run.py","remaining_model.py","ablation_model.py","quantile_model.py","quantile_features.py","quantile_run.py",
            "baseline_run.py","calibration_run.py","evaluation.py","contracts.py","temporal.py","data.py","final_run.py","final_protocol.py","frozen_run.py","profiling.py","fusion_run.py")


def prepare_history(config_path):
    config_path=Path(config_path).resolve()
    config=tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(config)!={"data","run"} or set(config["data"])!={"previous_summary"} or set(config["run"])!={"lock_file","output_dir"}:
        raise ContractError("O4 fixes one history feature recipe; no parameter grid")
    prevpath=project_output(config["data"]["previous_summary"])
    previous=read_json(prevpath)
    parent=read_json(prevpath.parent/"protocol.json")
    receipt=read_json(prevpath.parent/"verification.json")
    if (previous["state"]!="complete" or read_json(prevpath.parent/"status.json")["state"]!="complete" or not receipt["passed"] or
            previous["frozen_evaluated"] or previous["test_predictions_generated"] or previous["P5_replaced"]):
        raise ContractError("Finish and verify O3 before O4")
    pp=parent["payload"]
    if canonical_hash(pp)!=parent["payload_sha256"] or pp.get("target_spec",{}).get("target")!="remaining_hours":
        raise ContractError("O4 expects the completed O3 parent protocol")
    refs={}
    def track(path,expected=None):
        digest=sha256(path)
        if expected is not None and digest!=expected: raise ContractError(f"O4 dependency changed: {path.name}")
        refs[str(path.relative_to(PROJECT_ROOT))]=digest
    for name,digest in pp["references"].items(): track(project_output(name),digest)
    for name,digest in pp["code_sha256"].items(): track(PROJECT_ROOT/"src/f4_eta"/name,digest)
    for name,digest in previous["artifacts_sha256"].items(): track(prevpath.parent/name,digest)
    plock=project_output(pp["config"]["run"]["lock_file"])
    if read_json(plock)!=parent: raise ContractError("O3 seal differs from its execution snapshot")
    for path in (prevpath,prevpath.parent/"status.json",prevpath.parent/"verification.json",plock,config_path,
                 PROJECT_ROOT/"scripts/run_o4_history.py",PROJECT_ROOT/"scripts/run_o4_history.ps1"):
        track(path)
    context={k:pp[k] for k in ("source","windows","training","features","raw_train","raw_train_sha256","chunk_size","control_models","runtime")}
    if runtime()!=context["runtime"]: raise ContractError("O4 must retain the control runtime")
    if len(context["windows"])!=2 or len({w["name"] for w in context["windows"]})!=2 or any(w["purpose"]!="development" for w in context["windows"]):
        raise ContractError("O4 requires exactly the two development windows")
    o2p=read_json(project_output(pp["config"]["data"]["previous_summary"]).parent/"protocol.json")["payload"]
    o1p=read_json(project_output(o2p["config"]["data"]["o1_summary"]).parent/"protocol.json")["payload"]
    protected=project_output(o1p["config"]["data"]["protected_final_summary"])
    output=project_output(config["run"]["output_dir"])
    for path in (prevpath.parent,project_output(context["source"]),project_output(context["control_models"]).parent,protected.parent):
        if output.is_relative_to(path) or path.is_relative_to(output): raise ContractError("O4 output overlaps protected evidence")
    lockpath=project_output(config["run"]["lock_file"])
    if lockpath.is_relative_to(output) or lockpath in (prevpath,protected): raise ContractError("O4 lock overlaps output/input evidence")
    p={**context,"config":config,"history_spec":HISTORY_SPEC,"target":"total_hours","sample_weights":"none",
       "previous_directory":str(prevpath.parent.relative_to(PROJECT_ROOT)),"protected_final_summary":str(protected.relative_to(PROJECT_ROOT)),
       "references":refs,"code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
       "selection_rule":"History vs raw on both windows; lowest mean then worst A; raw wins ties; O3 and B2 are references only",
       "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False}
    return seal_protocol(lockpath,p)


def select_history(table):
    if (set(table.candidate)!={"raw","history","remaining_reference","B2"} or table.window.nunique()!=2 or
            table.duplicated(["window","candidate"]).any() or not table.groupby("candidate").size().eq(2).all()):
        raise ContractError("O4 needs four methods on two windows")
    raw=table[table.candidate.eq("raw")].set_index("window").A
    rows=[]
    for name,group in table.groupby("candidate"):
        delta=group.set_index("window").A-raw
        rows.append({"candidate":name,**{k:float(group[k].mean()) for k in SCORES},"worst_window_A":float(group.A.max()),
                     "std_A":float(group.A.std(ddof=0)),"worst_delta_vs_raw":float(delta.max()),
                     "eligible":bool(name in ("raw","history") and (delta<=1e-8).all()),"prefer_raw":0 if name=="raw" else 1})
    rank=pd.DataFrame(rows).sort_values(["eligible","A","worst_window_A","prefer_raw","candidate"],ascending=[False,True,True,True,True],kind="stable").reset_index(drop=True)
    return str(rank.iloc[0].candidate),rank


def load_remaining_reference(p,name,cached):
    directory=project_output(p["previous_directory"])
    pred=read_float_csv(directory/"predictions"/f"{name}.remaining.csv")
    if not np.array_equal(pred.pkg_no,cached.pkg_no): raise ContractError("O3 reference keys mismatch")
    metrics,_=score_aligned(cached,pred.pred_hours.to_numpy())
    assert_scores(metrics,read_json(directory/"metrics"/f"{name}.remaining.json"))
    return pred.pred_hours.to_numpy()


def run_history(config_path):
    started=time.monotonic()
    lock=prepare_history(config_path)
    p=lock["payload"]
    output=project_output(p["config"]["run"]["output_dir"])
    if output.exists(): raise ContractError("O4 output exists; verify instead of overwriting")
    trainpath=project_output(p["raw_train"])
    print("O4 checking original train fingerprint",flush=True)
    if sha256(trainpath)!=p["raw_train_sha256"]: raise ContractError("O4 raw input changed")
    output.mkdir(parents=True)
    for folder in ("models","metrics","predictions"): (output/folder).mkdir()
    write_json(output/"protocol.json",lock)
    write_json(output/"status.json",{"state":"running","stage":"loading"})
    try:
        parcels=load_parcels(trainpath,"train",p["chunk_size"])
        rows,service=[],[]
        for stat in p["windows"]:
            name=stat["name"]
            write_json(output/"status.json",{"state":"running","stage":name})
            print(f"O4 {name}: build causal daily state capped at {stat['validation_start']}",flush=True)
            history=HistoryStore(stat["validation_start"]).fit(parcels)
            fit=load_role(parcels,stat,"fit")
            eligible=mature_fit(fit,stat["fit_cut"],14)
            sampled=sample_fit(eligible,p["training"]["max_train_rows"],p["training"]["seed"])
            directory=output/"models"/name
            directory.mkdir()
            sampled[["pkg_no"]].to_csv(directory/"training_keys.csv",index=False)
            control=project_output(p["control_models"])/name/"no_dates_m14"
            if sha256(directory/"training_keys.csv")!=sha256(control/"training_keys.csv"): raise ContractError("O4 fit keys differ from control")
            model=HistoryBundle(p["training"],p["features"],history).fit(raw_inputs(sampled),sampled[LABEL])
            anchor=AblationEncoder.load(control/"encoder.json")
            if (model.encoder.categories!=anchor.categories or model.encoder.numeric!=anchor.numeric or
                    model.encoder.feature_names[:-4]!=anchor.feature_names or model.encoder.feature_names[-4:]!=list(HISTORY_FEATURES)):
                raise ContractError("O4 changes preprocessing beyond the four registered history features")
            write_json(directory/"training_manifest.json",{"rows":len(sampled),"fit_cut":stat["fit_cut"],"maturity_days":14,"training_target":"total_hours",
                       "training_keys_sha256":sha256(directory/"training_keys.csv"),"same_keys_and_original_preprocessing":True,
                       "sample_weights":"none","fit_history_diagnostic":model.fit_history_diagnostic,"history_source_info":history.info})
            model.save(directory)
            del fit,eligible,sampled,model,history
            gc.collect()
            model=HistoryBundle.load(directory)
            validation=load_role(parcels,stat,"validation")
            cached,b2=load_window(project_output(p["source"]),stat)
            if not np.array_equal(validation.pkg_no,cached.pkg_no) or not np.array_equal(validation[LABEL],cached[LABEL]):
                raise ContractError("O4 validation differs from cached anchors")
            q,diagnostic=model.predict(raw_inputs(validation))
            values=promise(q,"Q90_Q97")
            pd.DataFrame({"pkg_no":validation.pkg_no,"q50":q[:,0],"q90":q[:,1],"q97":q[:,2]}).to_csv(output/"predictions"/f"{name}.quantiles.csv",index=False)
            pd.DataFrame({"pkg_no":validation.pkg_no,"pred_hours":values}).to_csv(output/"predictions"/f"{name}.history.csv",index=False)
            probe=validation.iloc[:2000].loc[:,["pkg_no",*RAW_COLUMNS]].copy()
            for col in NUM_COLUMNS: probe[col]=probe[col].astype("float64")
            probe.to_csv(output/"predictions"/f"{name}.probe.csv",index=False,date_format="%Y-%m-%d %H:%M:%S")
            write_json(output/"metrics"/f"{name}.diagnostic.json",diagnostic)
            remaining=load_remaining_reference(p,name,cached)
            newrows,newservice=write_scores(output,name,cached,(("raw",cached.base_hours.to_numpy()),("history",values),("remaining_reference",remaining),("B2",b2)))
            rows.extend(newrows)
            service.extend(newservice)
            del validation,cached,model,q,values
            gc.collect()
            print(f"O4 {name}: history model and three references scored",flush=True)
        del parcels
        if sha256(trainpath)!=p["raw_train_sha256"]: raise ContractError("O4 raw input changed during experiment")
        table=pd.DataFrame(rows)
        selected,rank=select_history(table)
        table.to_csv(output/"experiment_metrics.csv",index=False)
        rank.to_csv(output/"development_ranking.csv",index=False)
        pd.DataFrame(service).to_csv(output/"service_metrics.csv",index=False)
        delta=table.copy()
        raw=table[table.candidate.eq("raw")].set_index("window")
        for key in SCORES: delta[f"delta_{key}_vs_raw"]=delta[key]-delta.window.map(raw[key])
        delta.to_csv(output/"paired_deltas.csv",index=False)
        historyA=table[table.candidate.eq("history")].set_index("window").A
        remainingA=table[table.candidate.eq("remaining_reference")].set_index("window").A
        summary={"state":"pending_verification","selected_development_candidate":selected,"mean_A":float(rank.iloc[0].A),"raw_mean_A":float(raw.A.mean()),
                 "history_mean_A":float(historyA.mean()),"O3_reference_mean_A":float(remainingA.mean()),
                 "history_dominates_O3_both_windows":bool((historyA<=remainingA+1e-8).all()),"history_delta_vs_O3_mean":float((historyA-remainingA).mean()),
                 "metric_records":len(rows),"history_spec":HISTORY_SPEC,"frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False,
                 "elapsed_before_verification_seconds":time.monotonic()-started,
                 "artifacts_sha256":{str(path.relative_to(output)):sha256(path) for path in output.rglob("*") if path.is_file() and path.name!="status.json"}}
        write_json(output/"summary.json",summary)
        check=verify_history(output)
        summary.update(state="complete",verification_passed=check["passed"],total_elapsed_seconds=time.monotonic()-started)
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"complete","verification_passed":True,"selected_development_candidate":selected})
        return summary
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","error":str(exc)})
        raise


def verify_history(output):
    output=project_output(str(output))
    lock,summary=read_json(output/"protocol.json"),read_json(output/"summary.json")
    p=lock["payload"]
    if canonical_hash(p)!=lock["payload_sha256"] or p["history_spec"]!=HISTORY_SPEC or p["target"]!="total_hours": raise ContractError("O4 history protocol changed")
    if runtime()!=p["runtime"]: raise ContractError("O4 runtime changed")
    for name,digest in p["references"].items():
        if sha256(project_output(name))!=digest: raise ContractError(f"O4 dependency changed: {name}")
    for name,digest in p["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name)!=digest: raise ContractError(f"O4 code changed: {name}")
    for name,digest in summary["artifacts_sha256"].items():
        if sha256(output/name)!=digest: raise ContractError(f"O4 artifact changed: {name}")
    rows=[]
    for stat in p["windows"]:
        name=stat["name"]
        cached,b2=load_window(project_output(p["source"]),stat)
        directory=output/"models"/name
        model=HistoryBundle.load(directory)
        manifest=read_json(directory/"training_manifest.json")
        control=project_output(p["control_models"])/name/"no_dates_m14"
        anchor=AblationEncoder.load(control/"encoder.json")
        if (model.training!=p["training"] or model.feature_params!=p["features"] or model.fit_rows!=manifest["rows"] or manifest["sample_weights"]!="none" or
                sha256(directory/"training_keys.csv")!=sha256(control/"training_keys.csv") or model.encoder.categories!=anchor.categories or
                model.encoder.numeric!=anchor.numeric or model.encoder.feature_names[:-4]!=anchor.feature_names or model.history.as_of!=pd.Timestamp(stat["validation_start"])):
            raise ContractError("O4 model/control mismatch")
        pred=read_float_csv(output/"predictions"/f"{name}.history.csv")
        qfile=read_float_csv(output/"predictions"/f"{name}.quantiles.csv")
        q=qfile[["q50","q90","q97"]].to_numpy(dtype=float)
        if (not np.array_equal(pred.pkg_no,cached.pkg_no) or not np.array_equal(qfile.pkg_no,cached.pkg_no) or not (np.isfinite(q)&(q>0)).all() or
                (np.diff(q,axis=1)<0).any() or (q<cached.elapsed_hours.to_numpy()[:,None]).any() or not np.array_equal(pred.pred_hours,promise(q,"Q90_Q97"))):
            raise ContractError("O4 total prediction contract failed")
        probe=read_float_csv(output/"predictions"/f"{name}.probe.csv")
        if tuple(probe.columns)!=("pkg_no",*RAW_COLUMNS) or len(probe)!=min(2000,len(cached)): raise ContractError("O4 probe schema/count mismatch")
        actual,_=model.predict(raw_inputs(normalize(probe,"test")))
        if not np.array_equal(probe.pkg_no,cached.pkg_no.iloc[:len(probe)]) or not np.array_equal(actual,q[:len(probe)]): raise ContractError("O4 history/model probe does not replay")
        remaining=load_remaining_reference(p,name,cached)
        for candidate,values in (("raw",cached.base_hours.to_numpy()),("history",pred.pred_hours.to_numpy()),("remaining_reference",remaining),("B2",b2)):
            metrics,groups=score_aligned(cached,values)
            assert_scores(metrics,read_json(output/"metrics"/f"{name}.{candidate}.json"))
            pd.testing.assert_frame_equal(groups,pd.read_csv(output/"metrics"/f"{name}.{candidate}.groups.csv"),check_dtype=False,rtol=1e-10,atol=1e-10)
            rows.append({"window":name,"candidate":candidate,**{k:metrics[k] for k in SCORES}})
    table=pd.DataFrame(rows)
    saved=pd.read_csv(output/"experiment_metrics.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(table,saved.loc[:,table.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    selected,rank=select_history(table)
    if selected!=summary["selected_development_candidate"]: raise ContractError("O4 selection does not replay")
    pd.testing.assert_frame_equal(rank,pd.read_csv(output/"development_ranking.csv"),check_dtype=False,rtol=1e-10,atol=1e-10)
    delta=pd.read_csv(output/"paired_deltas.csv",float_precision="round_trip")
    raw=table[table.candidate.eq("raw")].set_index("window")
    for key in SCORES: np.testing.assert_allclose(delta[f"delta_{key}_vs_raw"],delta[key]-delta.window.map(raw[key]),rtol=1e-10,atol=1e-8)
    result={"passed":True,"metric_records":len(rows),"selected_development_candidate":selected,
            "scope":"Causal daily state, same-sample control, saved history model/probes, all total-hour scores and groups replayed",
            "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False}
    write_json(output/"verification.json",result)
    return result
