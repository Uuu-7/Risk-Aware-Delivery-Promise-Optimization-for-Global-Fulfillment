"""Read-only presentation and frozen inference adapters for the local UI."""

import csv
from dataclasses import dataclass
from hashlib import sha256 as bytes_sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .calibration import ResidualCalibrator
from .contracts import BASE_COLUMNS
from .final_run import normalize
from .profiling import sha256
from .quantile_features import RAW_COLUMNS, NUM_COLUMNS
from .quantile_model import promise
from .temporal import parse_time

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"artifacts/runs/o5_final_m14_mature21_v1"
O5 = ROOT/"artifacts/runs/o5_maturity_v1_recovered"
MAX_UPLOAD_BYTES = 20*1024*1024
MAX_UPLOAD_ROWS = 10000
INPUT_COLUMNS = ("pkg_no", *RAW_COLUMNS)


class UIDataError(ValueError):
    pass


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UIDataError(f"无法读取本地成果文件：{Path(path).name}。请先准备已验收的 O5 运行目录。") from exc


def signature(paths):
    result=[]
    for path in paths:
        try:
            s=Path(path).stat()
            result.append((str(path),s.st_size,s.st_mtime_ns))
        except OSError as exc:
            raise UIDataError(f"缺少文件：{Path(path).name}。请参照 docs/UI_GUIDE.md 准备本地成果。") from exc
    return tuple(result)


def verify_artifact(summary, relative, run=RUN):
    hashes={k.replace("\\","/"):v for k,v in summary["artifacts_sha256"].items()}
    if relative not in hashes or sha256(run/relative)!=hashes[relative]:
        raise UIDataError(f"成果文件校验失败：{relative}。请保留文件并检查原始验收记录。")


def load_overview(run=RUN):
    summary,receipt,status=[read_json(run/f"{n}.json") for n in ("summary","verification","status")]
    if summary.get("state")!="complete" or status.get("state")!="complete" or not receipt.get("passed") or not receipt.get("submission_published"):
        raise UIDataError("O5 最终任务尚未完成验收，当前不能展示为已通过的成果。")
    if summary["executor_sha256"]!=receipt["executor_sha256"] or summary["submission_sha256"]!=receipt["submission_sha256"]:
        raise UIDataError("验收回执与最终汇总不一致。")
    for name in ("provider_predictions.csv","calibration/calibrator.json","inference_diagnostics.json"):
        verify_artifact(summary,name,run)
    return {"summary":summary,"receipt":receipt,"calibrator":read_json(run/"calibration/calibrator.json"),
        "providers":pd.read_csv(run/"provider_predictions.csv",dtype={"service_provider":"string"},float_precision="round_trip"),
        "diagnostics":read_json(run/"inference_diagnostics.json")}


def load_predictions(run=RUN):
    summary=load_overview(run)["summary"]
    for filename in ("predictions.csv","test_metadata.csv"): verify_artifact(summary,filename,run)
    pred=pd.read_csv(run/"predictions.csv",dtype={"pkg_no":"string"},float_precision="round_trip")
    meta=pd.read_csv(run/"test_metadata.csv",dtype={"pkg_no":"string","lgs_company_nm":"string"},float_precision="round_trip")
    if pred.pkg_no.duplicated().any() or not np.array_equal(pred.pkg_no,meta.pkg_no) or len(pred)!=summary["test_rows"]:
        raise UIDataError("预测与包裹元数据的键或行数不一致。")
    meta["pred_hours"]=pred.pred_hours.to_numpy()
    meta["offset_hours"]=meta.pred_hours-meta.base_hours
    return meta.set_index("pkg_no",drop=False)


def test_times(path=ROOT/"data/test_202609.csv"):
    if not path.exists(): return None
    frame=pd.read_csv(path,usecols=["pkg_no","pay_time","issue_time"],dtype="string",keep_default_na=False)
    for col in ("pay_time","issue_time"): frame[col]=parse_time(frame[col])
    return frame.set_index("pkg_no")


def development_scores():
    # Each row is an average over the same two repeatedly used development folds.
    paths=[(O5/"development_ranking.csv",{"B2":"B2 基线","raw":"m14 原模型","original_cal":"原队列校准","mature_cal":"O5 成熟校准","remaining_reference":"O3 剩余时效"}),
        (ROOT/"artifacts/runs/o4_history_v1/development_ranking.csv",{"history":"O4 历史特征"}),
        (ROOT/"artifacts/runs/o2_weighted_v1/development_ranking.csv",{"provider_weighted":"O2 服务商加权"})]
    rows=[]
    for path,names in paths:
        if not path.exists(): continue
        data=pd.read_csv(path)
        rows.extend({"方案":names[r.candidate],"平均 A":float(r.A),"类型":"当前方案" if r.candidate=="mature_cal" else "对照方案"}
            for r in data.itertuples() if r.candidate in names)
    return pd.DataFrame(rows).sort_values("平均 A",ascending=False).reset_index(drop=True)


def development_services():
    path=O5/"service_metrics.csv"
    if not path.exists(): return pd.DataFrame()
    data=pd.read_csv(path,dtype={"service_provider":"string"})
    return data[data.candidate.eq("mature_cal")].copy()


def example_input(run=RUN, rows=8):
    summary=load_overview(run)["summary"]
    verify_artifact(summary,"replay_inputs.csv",run)
    frame=pd.read_csv(run/"replay_inputs.csv",dtype="string",keep_default_na=False,nrows=rows)
    frame["pkg_no"]=[f"DEMO_{i+1:03d}" for i in range(len(frame))]
    return frame.loc[:,list(INPUT_COLUMNS)]


def csv_bytes(frame):
    # Full precision retained for actual output; rounding is presentation only.
    return frame.to_csv(index=False).encode("utf-8-sig")


@dataclass
class UploadCheck:
    frame: pd.DataFrame | None
    errors: list[str]
    warnings: list[str]
    digest: str


def validate_upload(content: bytes, as_of="2026-09-21 00:00:00"):
    digest=bytes_sha256(content).hexdigest()
    if len(content)>MAX_UPLOAD_BYTES: return UploadCheck(None,["文件超过 20 MB，请拆分后上传。"],[],digest)
    try:
        text=content.decode("utf-8-sig")
        header=next(csv.reader(StringIO(text)),[])
    except (UnicodeError,csv.Error): return UploadCheck(None,["无法读取 CSV，请使用 UTF-8 编码。"],[],digest)
    if len(header)!=len(set(header)): return UploadCheck(None,["CSV 包含重复列名，请合并或删除重复列。"],[],digest)
    missing=sorted(set(INPUT_COLUMNS)-set(header))
    extras=sorted(set(header)-set(BASE_COLUMNS))
    errors=[]
    if missing: errors.append("缺少必需字段："+"、".join(missing))
    if extras: errors.append("存在非决策输入字段，请删除后上传："+"、".join(extras))
    if errors: return UploadCheck(None,errors,[],digest)
    try:
        frame=pd.read_csv(StringIO(text),dtype="string",keep_default_na=False,nrows=MAX_UPLOAD_ROWS+1)
    except (ValueError,pd.errors.ParserError): return UploadCheck(None,["CSV 内容格式不完整，请检查分隔符和每行字段数。"],[],digest)
    if frame.empty: errors.append("文件没有包裹记录。")
    if len(frame)>MAX_UPLOAD_ROWS: errors.append("单次最多预测 10,000 条，请拆分上传。")
    for col in ("pkg_no","lgs_company_nm"):
        if frame[col].str.strip().eq("").any(): errors.append(f"{col} 不能为空。")
    if frame.pkg_no.duplicated().any(): errors.append("包裹编号重复，请确保 pkg_no 唯一。")
    times={col:parse_time(frame[col]) for col in ("pay_time","issue_time")}
    for col,values in times.items():
        if values.isna().any(): errors.append(f"{col} 包含无效时间，请使用 YYYY-MM-DD HH:MM:SS 格式。")
    if not any(t.isna().any() for t in times.values()):
        if (times["issue_time"]<times["pay_time"]).any(): errors.append("流入时间不能早于支付时间。")
        if (times["issue_time"]<pd.Timestamp(as_of)).any(): errors.append("此冻结模型用于 2026-09-21 起的决策；更早的流入记录不能使用其后已知的校准信息。")
    warnings=[]
    for col in NUM_COLUMNS:
        values=pd.to_numeric(frame[col],errors="coerce").to_numpy(dtype=float)
        invalid=int((~np.isfinite(values)|(values<=0)).sum())
        if invalid: warnings.append(f"{col} 有 {invalid:,} 条缺失或非正数，将按冻结预处理规则使用训练中位数。")
    if set(header)-set(INPUT_COLUMNS): warnings.append("已识别官方测试文件的附加字段，预测仅使用冻结模型需要的决策输入。")
    return UploadCheck(None if errors else frame.loc[:,list(INPUT_COLUMNS)],errors,warnings,digest)


class FrozenPredictor:
    def __init__(self,run=RUN):
        overview=load_overview(run)
        for path in ("model/model.json","model/encoder.json","model/q50.txt","model/q90.txt","model/q97.txt"):
            verify_artifact(overview["summary"],path,run)
        self.model=AblationBundle.load(run/"model")
        self.calibrator=ResidualCalibrator.from_dict(overview["calibrator"])
        if self.model.include_day_index or len(self.model.encoder.feature_names)!=33:
            raise UIDataError("模型特征版本与已验收的 O5 不一致。")
        self.lock=RLock()

    def predict(self,frame,progress=None):
        parts=[]; fallback=0; unknown={}
        with self.lock:
            for start in range(0,len(frame),1000):
                batch=normalize(frame.iloc[start:start+1000],"test")
                q,diag=self.model.predict(batch.loc[:,list(RAW_COLUMNS)])
                base=promise(q,"Q90_Q97")
                elapsed=(batch.issue_time-batch.pay_time).dt.total_seconds()/3600
                values,cd=self.calibrator.predict(batch.lgs_company_nm,base,elapsed)
                deadline=batch.pay_time+pd.to_timedelta(values,unit="h")
                parts.append(pd.DataFrame({"pkg_no":batch.pkg_no,"lgs_company_nm":batch.lgs_company_nm.astype("string"),
                    "base_hours":base,"offset_hours":values-base,"pred_hours":values,"promise_deadline":deadline}))
                fallback+=cd["global_fallback_rows"]
                for col,n in diag["unknown_category_counts"].items(): unknown[col]=unknown.get(col,0)+n
                if progress: progress(min(start+1000,len(frame))/len(frame))
        return pd.concat(parts,ignore_index=True),{"global_fallback_rows":fallback,"unknown_categories":unknown}
