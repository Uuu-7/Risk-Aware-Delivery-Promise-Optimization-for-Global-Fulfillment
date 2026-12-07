"""O3: predict sign-minus-issue, then translate quantiles to total hours."""

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle,AblationEncoder
from .contracts import ContractError,LABEL
from .final_protocol import read_json
from .quantile_features import CAT_COLUMNS,FeatureEncoder
from .quantile_model import QUANTILES,lightgbm,repair_quantiles

TARGET_SPEC={"target":"remaining_hours","formula":"(sign_time-issue_time)/3600",
             "prediction":"add observed issue-minus-pay hours to each raw quantile; repair in total-hour space",
             "zero_target_allowed":True,"negative_target_policy":"fail, no clipping or sample deletion",
             "sample_weights":"none","target_identity_tolerance_hours":1/3600}


def remaining_target(frame):
    if frame.empty:
        raise ContractError("Nonempty remaining-target cohort required")
    issue,sign,pay=[pd.to_datetime(frame[c],errors="coerce") for c in ("issue_time","sign_time","pay_time")]
    if issue.isna().any() or sign.isna().any() or pay.isna().any():
        raise ContractError("Invalid remaining-target timestamps")
    elapsed=((issue-pay).dt.total_seconds()/3600).to_numpy(dtype=float)
    remaining=((sign-issue).dt.total_seconds()/3600).to_numpy(dtype=float)
    total=pd.to_numeric(frame[LABEL],errors="coerce").to_numpy(dtype=float)
    if (not (np.isfinite(total)&np.isfinite(remaining)&(total>0)&(total<2160)&(elapsed>=0)&(remaining>=0)).all() or
            not np.allclose(elapsed+remaining,total,rtol=0,atol=TARGET_SPEC["target_identity_tolerance_hours"])):
        raise ContractError("Remaining target negative or inconsistent with total label; keep cohort fixed and fail")
    return remaining,{"rows":len(remaining),"min_hours":float(remaining.min()),"max_hours":float(remaining.max()),
                      "mean_hours":float(remaining.mean()),"zero_rows":int((remaining==0).sum()),"negative_rows":0}


class RemainingBundle(AblationBundle):
    def fit(self,raw,y):
        y=np.asarray(y,dtype=float)
        if self.include_day_index or len(raw)!=len(y) or not len(y) or not (np.isfinite(y)&(y>=0)&(y<2160)).all():
            raise ContractError("O3 fixes nonnegative remaining targets and the no-date encoder")
        self.encoder=AblationEncoder(**self.feature_params,include_day_index=False).fit(raw)
        X,_=self.encoder.transform(raw)
        params={k:self.training[k] for k in ("num_threads","num_leaves","min_data_in_leaf","learning_rate","max_bin","seed")}
        params.update(objective="quantile",metric="quantile",verbosity=-1,deterministic=True,force_col_wise=True)
        dataset=lightgbm().Dataset(X,label=y,categorical_feature=list(CAT_COLUMNS),params={"max_bin":params["max_bin"]},free_raw_data=True)
        for q in QUANTILES:
            print(f"O3 Q{int(q*100)}: {len(y):,} same-sample remaining targets",flush=True)
            self.models[q]=lightgbm().train({**params,"alpha":q},dataset,num_boost_round=self.training["num_boost_round"])
        self.fit_rows=len(y)
        return self

    def predict(self,raw):
        if self.encoder is None or set(self.models)!=set(QUANTILES):
            raise ContractError("Remaining bundle is not fitted")
        X,unknown=self.encoder.transform(raw)
        remaining=np.column_stack([self.models[q].predict(X,num_threads=self.training["num_threads"]) for q in QUANTILES])
        elapsed=FeatureEncoder.elapsed(raw)
        total=remaining+elapsed[:,None]
        repaired,diagnostics=repair_quantiles(total,elapsed)
        diagnostics["unknown_category_counts"]=unknown
        return repaired,diagnostics

    def save(self,directory):
        super().save(directory)
        from .baseline_run import write_json
        meta=read_json(directory/"model.json")
        meta["training_target"]=TARGET_SPEC
        write_json(directory/"model.json",meta)

    @classmethod
    def load(cls,directory):
        if read_json(directory/"model.json").get("training_target")!=TARGET_SPEC:
            raise ContractError("Remaining model target/translation metadata missing")
        return super().load(directory)
