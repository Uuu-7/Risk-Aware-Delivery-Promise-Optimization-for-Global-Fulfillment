"""O1: fixed cached blends, development only; never edit sealed P5 entrypoints."""

import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .baseline_run import project_output, write_json
from .calibration_run import assert_scores, read_replay, read_saved_prediction
from .contracts import ContractError, LABEL
from .evaluation import PROJECT_ROOT, official_score, validate_prediction
from .frozen_run import canonical_hash
from .profiling import sha256
from .temporal import Window

MIXES = {"raw":0.0,"blend_B2_10":.1,"blend_B2_20":.2}
SCORES = ("A","B","ME","pen_ontime","pen_severe","mae")
CODE_FILES = ("fusion_run.py","evaluation.py","contracts.py","calibration_run.py","baseline_run.py","profiling.py","temporal.py","frozen_run.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def blend(raw, b2, elapsed, weight):
    if weight not in MIXES.values():
        raise ContractError("O1 permits only 0%, 10%, 20% B2; no tuning")
    raw,b2,elapsed = [np.asarray(x,dtype=float) for x in (raw,b2,elapsed)]
    if (raw.ndim != 1 or b2.shape != raw.shape or elapsed.shape != raw.shape or
            not (np.isfinite(raw)&np.isfinite(b2)&np.isfinite(elapsed)&(raw>0)&(b2>0)&(elapsed>=0)).all()):
        raise ContractError("Invalid aligned blend inputs")
    mixed = raw.copy() if weight == 0 else (1-weight)*raw+weight*b2
    result = np.maximum(mixed,np.maximum(elapsed,1e-6))
    return result,{"floor_clipped_rows":int((mixed<np.maximum(elapsed,1e-6)).sum())}


def score_aligned(frame, values):
    """Keys are aligned/validated once per window; retain unchanged official score."""
    y = frame[LABEL].to_numpy(dtype=float)
    values = np.asarray(values,dtype=float)
    if values.shape != y.shape or not (np.isfinite(values)&(values>0)&np.isfinite(y)&(y>0)).all():
        raise ContractError("Invalid aligned score values")
    g = frame.lgs_company_nm.astype("string")
    if g.isna().any() or g.str.strip().eq("").any():
        raise ContractError("Provider must be nonempty")
    scores = {k:float(v) for k,v in official_score()(g,y,values).items()}
    groups = pd.DataFrame({"service_provider":g,"on_time":y<=values,"severe":y-values>24}).groupby("service_provider",sort=True).agg(
        count=("on_time","size"),on_time_rate=("on_time","mean"),severe_rate=("severe","mean")).reset_index()
    groups["pen_ontime"] = 500*(.90-groups.on_time_rate).clip(lower=0)
    groups["pen_severe"] = 500*(groups.severe_rate-.03).clip(lower=0)
    metrics = {**scores,"mae":float(np.abs(y-values).mean()),"actual_mean":float(y.mean()),
               "prediction":{"rows":len(values),"unique_keys":len(values),"min_hours":float(values.min()),
                             "max_hours":float(values.max()),"mean_hours":float(values.mean())},
               "on_time_bad_providers":int((groups.on_time_rate<.90).sum()),"severe_bad_providers":int((groups.severe_rate>.03).sum())}
    return metrics,groups


def load_window(source, stat):
    name = stat["name"]
    if stat["purpose"] != "development":
        raise ContractError("O1 cannot score frozen/other windows")
    frame = read_replay(source/"replay"/f"{name}.validation.csv")
    if (len(frame) != stat["roles"]["validation"]["rows"] or
            not Window.from_config(stat).masks(frame.issue_time,frame.sign_time)["validation"].all()):
        raise ContractError("Source replay role/count mismatch")
    raw = pd.DataFrame({"pkg_no":frame.pkg_no,"pred_hours":frame.base_hours})
    validate_prediction(raw,frame.pkg_no)
    b2 = read_saved_prediction(source/"replay"/f"{name}.validation.B2.csv")
    validate_prediction(b2,frame.pkg_no)
    aligned = frame[["pkg_no"]].merge(b2,on="pkg_no",validate="one_to_one").pred_hours.to_numpy(dtype=float)
    if (frame.base_hours<frame.elapsed_hours).any():
        raise ContractError("Raw anchor precedes elapsed time")
    for candidate,values in (("raw",frame.base_hours.to_numpy()),("B2",aligned)):
        metrics,groups = score_aligned(frame,values)
        assert_scores(metrics,read_json(source/"metrics"/f"{name}.validation.{candidate}.json"))
        expected = pd.read_csv(source/"metrics"/f"{name}.validation.{candidate}.groups.csv",float_precision="round_trip")
        pd.testing.assert_frame_equal(groups,expected,check_dtype=False,rtol=1e-10,atol=1e-10)
    return frame,aligned


def select_blend(table):
    expected = set(MIXES)|{"B2"}
    if set(table.candidate) != expected or table.window.nunique()!=2 or table.duplicated(["window","candidate"]).any() or not table.groupby("candidate").size().eq(2).all():
        raise ContractError("O1 needs all four methods on two unique development windows")
    raw = table[table.candidate.eq("raw")].set_index("window").A
    records = []
    for name,group in table.groupby("candidate",sort=True):
        delta = group.set_index("window").A-raw
        records.append({"candidate":name, **{k:float(group[k].mean()) for k in SCORES},"worst_window_A":float(group.A.max()),
                        "std_A":float(group.A.std(ddof=0)),"worst_delta_vs_raw":float(delta.max()),
                        "eligible":bool(name in MIXES and (delta<=1e-8).all()),"prefer_raw":0 if name=="raw" else 1})
    ranking = pd.DataFrame(records).sort_values(["eligible","A","worst_window_A","prefer_raw","candidate"],ascending=[False,True,True,True,True],kind="stable").reset_index(drop=True)
    return str(ranking.iloc[0].candidate),ranking


def run_fusion(config_path):
    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(config)!={"data","run"} or set(config["data"])!={"source_summary","protected_final_summary"} or set(config["run"])!={"output_dir"}:
        raise ContractError("Fixed O1 config only; no candidate grid options")
    source_path = project_output(config["data"]["source_summary"])
    source = source_path.parent
    p4,protocol,verified,status = [read_json(source/f"{name}.json") for name in ("summary","protocol","verification","status")]
    if (p4["state"]!="complete" or status["state"]!="complete" or not verified["passed"] or
            p4["frozen_evaluated"] or p4["test_predictions_generated"]):
        raise ContractError("Verified development-only P4 cache required")
    windows = protocol["windows"]
    if len(windows)!=2 or len({w["name"] for w in windows})!=2 or any(w["purpose"]!="development" for w in windows):
        raise ContractError("Exactly two development windows required")
    output = project_output(config["run"]["output_dir"])
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ContractError("O1 needs a fresh directory separate from source evidence")
    final_path = project_output(config["data"]["protected_final_summary"])
    final = read_json(final_path)
    final_directory=final_path.parent
    if output.is_relative_to(final_directory) or final_directory.is_relative_to(output):
        raise ContractError("O1 output must be separate from protected P5 evidence")
    final_csv = project_output(final["submission"])
    if final["state"]!="complete" or sha256(final_csv)!=final["submission_sha256"]:
        raise ContractError("Accepted P5 CSV must be protected")
    refs = {str(path.relative_to(PROJECT_ROOT)):sha256(path) for path in
            (config_path,source_path,source/"protocol.json",source/"verification.json",source/"status.json",final_path,final_csv,
             PROJECT_ROOT/"tools/score.py",PROJECT_ROOT/"scripts/run_o1_fusion.py")}
    for stat in windows:
        for folder,suffix in (("replay","csv"),("replay","B2.csv"),("metrics","raw.json"),("metrics","raw.groups.csv"),("metrics","B2.json"),("metrics","B2.groups.csv")):
            path = source/folder/f"{stat['name']}.validation.{suffix}"
            if folder=="replay" and suffix=="csv":
                path = source/folder/f"{stat['name']}.validation.csv"
            relative = str(path.relative_to(source))
            digest = sha256(path)
            if digest!=p4["output_sha256"][relative]:
                raise ContractError(f"P4 cached artifact changed: {relative}")
            refs[str(path.relative_to(PROJECT_ROOT))]=digest
    output.mkdir(parents=True)
    (output/"metrics").mkdir()
    (output/"predictions").mkdir()
    payload = {"config":config,"windows":windows,"mixes":MIXES,"references":refs,
               "code_sha256":{n:sha256(PROJECT_ROOT/"src/f4_eta"/n) for n in CODE_FILES},
               "selection_rule":"No window A worse than raw; then lowest mean A, worst A; raw wins ties; B2 reference only",
               "development_only":True,"frozen_evaluated":False,"test_predictions_generated":False,"protected_P5_sha256":final["submission_sha256"]}
    write_json(output/"protocol.json",{"payload":payload,"payload_sha256":canonical_hash(payload)})
    write_json(output/"status.json",{"state":"running"})
    try:
        rows,service = [],[]
        for stat in windows:
            frame,b2 = load_window(source,stat)
            name=stat["name"]
            raw_groups = None
            for candidate in (*MIXES,"B2"):
                values,diag = (b2,{"reference_only":True}) if candidate=="B2" else blend(frame.base_hours,b2,frame.elapsed_hours,MIXES[candidate])
                metrics,groups = score_aligned(frame,values)
                metrics["blend_diagnostic"] = diag
                stem=f"{name}.{candidate}"
                write_json(output/"metrics"/f"{stem}.json",metrics)
                groups.to_csv(output/"metrics"/f"{stem}.groups.csv",index=False)
                if candidate=="raw":
                    raw_groups=groups.set_index("service_provider")
                if candidate in ("blend_B2_10","blend_B2_20"):
                    pd.DataFrame({"pkg_no":frame.pkg_no,"pred_hours":values}).to_csv(output/"predictions"/f"{stem}.csv",index=False)
                rows.append({"window":name,"candidate":candidate, **{k:metrics[k] for k in SCORES},"rows":len(frame),
                             "prediction_mean":metrics["prediction"]["mean_hours"],"on_time_bad_providers":metrics["on_time_bad_providers"],
                             "severe_bad_providers":metrics["severe_bad_providers"]})
                for record in groups.to_dict("records"):
                    g=record["service_provider"]
                    service.append({"window":name,"candidate":candidate,**record,
                                    "delta_pen_ontime_vs_raw":record["pen_ontime"]-float(raw_groups.loc[g,"pen_ontime"]),
                                    "delta_pen_severe_vs_raw":record["pen_severe"]-float(raw_groups.loc[g,"pen_severe"])})
            print(f"O1 {name}: raw, 10%, 20%, B2 scored",flush=True)
        table=pd.DataFrame(rows)
        selected,ranking=select_blend(table)
        table.to_csv(output/"experiment_metrics.csv",index=False)
        ranking.to_csv(output/"development_ranking.csv",index=False)
        delta=table.copy()
        raw=table[table.candidate.eq("raw")].set_index("window")
        for key in SCORES:
            delta[f"delta_{key}_vs_raw"]=delta[key]-delta.window.map(raw[key])
        delta.to_csv(output/"paired_deltas.csv",index=False)
        pd.DataFrame(service).to_csv(output/"service_metrics.csv",index=False)
        summary={"state":"pending_verification","selected_development_candidate":selected,"mean_A":float(ranking.iloc[0].A),
                 "raw_mean_A":float(raw.A.mean()),"metric_records":len(rows),"elapsed_before_verification_seconds":time.monotonic()-started,
                 "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False,
                 "artifacts_sha256":{str(path.relative_to(output)):sha256(path) for path in output.rglob("*") if path.is_file() and path.name!="status.json"}}
        write_json(output/"summary.json",summary)
        check=verify_fusion(output)
        summary.update(state="complete",verification_passed=check["passed"],total_elapsed_seconds=time.monotonic()-started)
        write_json(output/"summary.json",summary)
        write_json(output/"status.json",{"state":"complete","verification_passed":True,"selected_development_candidate":selected})
        return summary
    except Exception as exc:
        write_json(output/"status.json",{"state":"failed","error":str(exc)})
        raise


def verify_fusion(output):
    output=project_output(str(output))
    lock,summary=read_json(output/"protocol.json"),read_json(output/"summary.json")
    p=lock["payload"]
    if canonical_hash(p)!=lock["payload_sha256"] or p["mixes"]!=MIXES:
        raise ContractError("O1 plan changed")
    for name,digest in p["references"].items():
        if sha256(project_output(name))!=digest:
            raise ContractError(f"O1 reference changed: {name}")
    for name,digest in p["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name)!=digest:
            raise ContractError(f"O1 source changed: {name}")
    for name,digest in summary["artifacts_sha256"].items():
        if sha256(output/name)!=digest:
            raise ContractError(f"O1 output changed: {name}")
    source=project_output(p["config"]["data"]["source_summary"]).parent
    rows=[]
    for stat in p["windows"]:
        frame,b2=load_window(source,stat)
        for candidate in (*MIXES,"B2"):
            values=b2 if candidate=="B2" else blend(frame.base_hours,b2,frame.elapsed_hours,MIXES[candidate])[0]
            actual,groups=score_aligned(frame,values)
            stem=f"{stat['name']}.{candidate}"
            assert_scores(actual,read_json(output/"metrics"/f"{stem}.json"))
            saved=pd.read_csv(output/"metrics"/f"{stem}.groups.csv",float_precision="round_trip")
            pd.testing.assert_frame_equal(groups,saved,check_dtype=False,rtol=1e-10,atol=1e-10)
            if candidate in ("blend_B2_10","blend_B2_20"):
                pred=read_saved_prediction(output/"predictions"/f"{stem}.csv")
                if not np.array_equal(pred.pkg_no,frame.pkg_no) or not np.array_equal(pred.pred_hours,values):
                    raise ContractError("Saved blend does not replay exactly")
            rows.append({"window":stat["name"],"candidate":candidate,**{k:actual[k] for k in SCORES}})
    table=pd.DataFrame(rows)
    stored=pd.read_csv(output/"experiment_metrics.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(table,stored.loc[:,table.columns],check_dtype=False,rtol=1e-10,atol=1e-10)
    selected,ranking=select_blend(table)
    if selected!=summary["selected_development_candidate"]:
        raise ContractError("O1 selection does not replay")
    pd.testing.assert_frame_equal(ranking,pd.read_csv(output/"development_ranking.csv"),check_dtype=False,rtol=1e-10,atol=1e-10)
    result={"passed":True,"metric_records":len(rows),"selected_development_candidate":selected,
            "scope":"All cached blends, official scores and provider rates replayed; immutable P5 CSV reference checked",
            "frozen_evaluated":False,"test_predictions_generated":False,"P5_replaced":False}
    write_json(output/"verification.json",result)
    return result
