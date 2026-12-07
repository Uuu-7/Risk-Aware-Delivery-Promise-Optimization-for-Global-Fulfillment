"""O4 daily history snapshots; all source decisions/completions precede query."""

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle,AblationEncoder
from .baseline_run import write_json
from .contracts import ContractError
from .final_protocol import read_json
from .profiling import sha256
from .quantile_features import CAT_COLUMNS,FeatureEncoder
from .quantile_model import QUANTILES,lightgbm

HISTORY_FEATURES=("hist_provider_log_count_7d","hist_provider_mean_7d","hist_pc_log_count_7d","hist_pc_mean_7d")
HISTORY_SPEC={"window_days":7,"snapshot":"min(floor(issue_time),validation_start)",
              "availability":"max(source.issue_time,source.sign_time) strictly before snapshot",
              "global_prior_hours":168.,"global_prior_count":1000.,"provider_shrinkage":200.,"provider_channel_shrinkage":500.,
              "count_cap_before_log1p":1000,"features":list(HISTORY_FEATURES),"target":"total_hours","sample_weights":"none"}


def days(values):
    return pd.to_datetime(values).to_numpy(dtype="datetime64[D]").astype("int64")


def lookup(daily,keys,queries):
    """Rolling sums over daily bins [snapshot-7d, snapshot); no per-parcel loops."""
    result=queries.reset_index(drop=True).copy()
    n=np.zeros(len(result),dtype="int64")
    sums=np.zeros(len(result),dtype=float)
    if keys:
        grouper=keys[0] if len(keys)==1 else keys
        source_groups=daily.groupby(grouper,sort=False,observed=True)
        query_groups=result.groupby(grouper,sort=False,observed=True).groups.items()
        tables={key:group for key,group in source_groups}
    else:
        tables={None:daily}
        query_groups=[(None,result.index)]
    for key,index in query_groups:
        group=tables.get(key)
        if group is None or group.empty: continue
        group=group.sort_values("day",kind="stable")
        dates=days(group.day)
        query=days(result.loc[index,"day"])
        hi=np.searchsorted(dates,query,side="left")
        lo=np.searchsorted(dates,query-HISTORY_SPEC["window_days"],side="left")
        cn=np.r_[0,np.cumsum(group['count'].to_numpy(dtype="int64"))]
        cs=np.r_[0.,np.cumsum(group.sum_hours.to_numpy(dtype=float))]
        n[index]=cn[hi]-cn[lo]
        sums[index]=cs[hi]-cs[lo]
    result["count"],result["sum_hours"]=n,sums
    return result


class HistoryStore:
    def __init__(self,as_of):
        self.as_of=pd.Timestamp(as_of)
        if pd.isna(self.as_of) or self.as_of.tzinfo is not None or self.as_of!=self.as_of.floor("D"):
            raise ContractError("History snapshot cap must be a timezone-naive midnight")

    def fit(self,source):
        issue=pd.to_datetime(source.issue_time,format="ISO8601",errors="coerce")
        sign=pd.to_datetime(source.sign_time,format="ISO8601",errors="coerce")
        if issue.isna().any() or sign.isna().any(): raise ContractError("Invalid source history timestamps")
        available=pd.Series(np.maximum(issue.to_numpy(dtype="datetime64[ns]"),sign.to_numpy(dtype="datetime64[ns]")),index=source.index)
        known=available<self.as_of
        provider=source.loc[known,"lgs_company_nm"].astype("string")
        channel=source.loc[known,"shpp_chnl"].astype("string").fillna("")
        y=pd.to_numeric(source.loc[known,"y_total_hours"],errors="coerce").to_numpy(dtype=float)
        if provider.isna().any() or provider.str.strip().eq("").any() or not (np.isfinite(y)&(y>0)&(y<2160)).all():
            raise ContractError("Invalid known source history labels/providers")
        data=pd.DataFrame({"day":available.loc[known].dt.floor("D").to_numpy(),"provider":provider.to_numpy(),
                           "channel":channel.to_numpy(),"hours":y})
        self.daily=data.groupby(["day","provider","channel"],sort=True,observed=True).agg(count=("hours","size"),sum_hours=("hours","sum")).reset_index()
        self.info={"source_known_rows":int(known.sum()),"source_available_max":str(available.loc[known].max()) if known.any() else None}
        return self

    def features(self,raw):
        issue=pd.to_datetime(raw.issue_time,format="ISO8601",errors="coerce")
        if issue.isna().any(): raise ContractError("Invalid history query decision time")
        cap=self.as_of.to_datetime64().astype("datetime64[D]").astype("int64")
        query_day=np.minimum(days(issue),cap).astype("datetime64[D]").astype("datetime64[ns]")
        query=pd.DataFrame({"day":query_day,"provider":raw.lgs_company_nm.astype("string").fillna("").to_numpy(),
                            "channel":raw.shpp_chnl.astype("string").fillna("").to_numpy()})
        unique=query.drop_duplicates().reset_index(drop=True)
        global_daily=self.daily.groupby("day",sort=True)[["count","sum_hours"]].sum().reset_index()
        global_values=lookup(global_daily,[],unique[["day"]].drop_duplicates())
        global_values["global_mean"]=(global_values.sum_hours+168.*1000.)/(global_values['count']+1000.)
        provider_daily=self.daily.groupby(["day","provider"],sort=True,observed=True)[["count","sum_hours"]].sum().reset_index()
        prov=lookup(provider_daily,["provider"],unique[["day","provider"]].drop_duplicates())
        prov=prov.merge(global_values[["day","global_mean"]],on="day",validate="many_to_one")
        prov["p_mean"]=(prov.sum_hours+200.*prov.global_mean)/(prov['count']+200.)
        prov=prov.rename(columns={"count":"p_count"})
        pc=lookup(self.daily,["provider","channel"],unique)
        pc=pc.merge(prov[["day","provider","p_count","p_mean"]],on=["day","provider"],validate="many_to_one")
        pc["pc_mean"]=(pc.sum_hours+500.*pc.p_mean)/(pc['count']+500.)
        aligned=query.merge(pc,on=["day","provider","channel"],sort=False,validate="many_to_one")
        values=pd.DataFrame({HISTORY_FEATURES[0]:np.log1p(np.minimum(aligned.p_count,1000)),HISTORY_FEATURES[1]:aligned.p_mean,
                             HISTORY_FEATURES[2]:np.log1p(np.minimum(aligned['count'],1000)),HISTORY_FEATURES[3]:aligned.pc_mean},index=aligned.index).astype("float32")
        values.index=raw.index
        if not np.isfinite(values.to_numpy()).all(): raise ContractError("Nonfinite causal history feature")
        diagnostic={"rows":len(raw),"provider_zero_history_rows":int((aligned.p_count==0).sum()),
                    "provider_channel_zero_history_rows":int((aligned['count']==0).sum()),"snapshot_cap":str(self.as_of),
                    "query_snapshot_min":str(pd.Timestamp(query_day.min())) if len(raw) else None,
                    "query_snapshot_max":str(pd.Timestamp(query_day.max())) if len(raw) else None}
        return values,diagnostic

    def save(self,directory):
        self.daily.to_csv(directory/"history_daily.csv",index=False,date_format="%Y-%m-%d")
        write_json(directory/"history_meta.json",{"spec":HISTORY_SPEC,"as_of":str(self.as_of),"info":self.info})

    @classmethod
    def load(cls,directory):
        meta=read_json(directory/"history_meta.json")
        if meta["spec"]!=HISTORY_SPEC: raise ContractError("History specification changed")
        store=cls(meta["as_of"])
        store.daily=pd.read_csv(directory/"history_daily.csv",dtype={"provider":"string","channel":"string","count":"int64"},keep_default_na=False,float_precision="round_trip")
        store.daily["day"]=pd.to_datetime(store.daily.day,errors="raise")
        if (store.daily.day>=store.as_of).any() or not (store.daily['count']>0).all() or not np.isfinite(store.daily.sum_hours).all():
            raise ContractError("History state contains unavailable/invalid daily bins")
        store.info=meta["info"]
        if int(store.daily['count'].sum())!=store.info["source_known_rows"]: raise ContractError("History source count mismatch")
        if store.info["source_available_max"] is not None and pd.Timestamp(store.info["source_available_max"])>=store.as_of:
            raise ContractError("History metadata includes unavailable source events")
        return store


class HistoryEncoder(AblationEncoder):
    def __init__(self,cap_quantile=.999,history=None):
        super().__init__(cap_quantile,include_day_index=False)
        self.history=history

    def transform(self,frame,_fitting=False):
        if self.history is None: raise ContractError("History encoder requires a frozen causal store")
        base,unknown=super().transform(frame,_fitting=True)
        extra,self.last_history_diagnostic=self.history.features(frame)
        for col in HISTORY_FEATURES: base[col]=extra[col].to_numpy(dtype="float32")
        if not _fitting and list(base.columns)!=self.feature_names: raise ContractError("History feature order mismatch")
        return base,unknown

    def provenance(self):
        result=super().provenance()
        for col in HISTORY_FEATURES:
            result[col]={"sources":["query.lgs_company_nm","query.shpp_chnl","query.issue_time","other_completed_parcels.lgs_company_nm","other_completed_parcels.shpp_chnl","other_completed_parcels.y_total_hours"],
                         "available_at":"strictly before daily query snapshot, capped at validation_start","spec":HISTORY_SPEC}
        return result

    def save(self,path):
        super().save(path)
        value=read_json(path)
        value["history_spec"]=HISTORY_SPEC
        write_json(path,value)

    @classmethod
    def load_with_history(cls,path,history):
        value=read_json(path)
        if value.get("history_spec")!=HISTORY_SPEC or value["ablation_include_day_index"]:
            raise ContractError("Invalid history encoder specification")
        encoder=FeatureEncoder.load.__func__(cls,path)
        encoder.history=history
        if encoder.feature_names[-4:]!=list(HISTORY_FEATURES) or len(encoder.feature_names)!=37:
            raise ContractError("History encoder feature registry mismatch")
        return encoder


class HistoryBundle(AblationBundle):
    def __init__(self,training,feature_params,history):
        super().__init__(training,feature_params,include_day_index=False)
        self.history=history

    def fit(self,raw,y):
        y=np.asarray(y,dtype=float)
        if len(raw)!=len(y) or not len(y) or not (np.isfinite(y)&(y>0)&(y<2160)).all(): raise ContractError("Invalid history fit labels")
        self.encoder=HistoryEncoder(**self.feature_params,history=self.history).fit(raw)
        X,_=self.encoder.transform(raw)
        self.fit_history_diagnostic=self.encoder.last_history_diagnostic
        params={k:self.training[k] for k in ("num_threads","num_leaves","min_data_in_leaf","learning_rate","max_bin","seed")}
        params.update(objective="quantile",metric="quantile",verbosity=-1,deterministic=True,force_col_wise=True)
        dataset=lightgbm().Dataset(X,label=y,categorical_feature=list(CAT_COLUMNS),params={"max_bin":params["max_bin"]},free_raw_data=True)
        for q in QUANTILES:
            print(f"O4 Q{int(q*100)}: {len(y):,} same-sample total targets, four causal history features",flush=True)
            self.models[q]=lightgbm().train({**params,"alpha":q},dataset,num_boost_round=self.training["num_boost_round"])
        self.fit_rows=len(y)
        return self

    def predict(self,raw):
        q,diagnostic=super().predict(raw)
        diagnostic["history"]=self.encoder.last_history_diagnostic
        return q,diagnostic

    def save(self,directory):
        super().save(directory)
        self.history.save(directory)
        meta=read_json(directory/"model.json")
        meta["history_spec"],meta["training_target"]=HISTORY_SPEC,"total_hours"
        for name in ("history_daily.csv","history_meta.json"): meta["files"][name]=sha256(directory/name)
        write_json(directory/"model.json",meta)

    @classmethod
    def load(cls,directory):
        meta=read_json(directory/"model.json")
        expected={"encoder.json","q50.txt","q90.txt","q97.txt","history_daily.csv","history_meta.json"}
        if meta.get("format_version")!=1 or meta.get("ablation_include_day_index") is not False or meta.get("history_spec")!=HISTORY_SPEC or meta.get("training_target")!="total_hours" or set(meta["files"])!=expected:
            raise ContractError("Invalid history bundle format")
        for name,digest in meta["files"].items():
            if sha256(directory/name)!=digest: raise ContractError("History bundle file changed")
        history=HistoryStore.load(directory)
        bundle=cls(meta["training"],meta["feature_params"],history)
        bundle.encoder=HistoryEncoder.load_with_history(directory/"encoder.json",history)
        bundle.models={q:lightgbm().Booster(model_str=(directory/f"q{int(q*100)}.txt").read_text(encoding="utf-8")) for q in QUANTILES}
        bundle.fit_rows=meta["fit_rows"]
        if any(m.feature_name()!=bundle.encoder.feature_names for m in bundle.models.values()): raise ContractError("History model feature order mismatch")
        return bundle
