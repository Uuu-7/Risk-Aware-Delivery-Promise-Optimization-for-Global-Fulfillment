"""Isolated P3 v2 feature switch; leaves all v1 source hashes unchanged."""

import json

import numpy as np
import pandas as pd

from .contracts import ContractError
from .profiling import sha256
from .quantile_features import CAT_COLUMNS, FeatureEncoder
from .quantile_model import QUANTILES, QuantileBundle, lightgbm

DATE_FEATURES = ("pay_time_day_index", "issue_time_day_index")


class AblationEncoder(FeatureEncoder):
    def __init__(self, cap_quantile=0.999, include_day_index=False):
        super().__init__(cap_quantile)
        if type(include_day_index) is not bool:
            raise ContractError("include_day_index must be boolean")
        self.include_day_index = include_day_index

    def transform(self, frame, _fitting=False):
        # Generate the same v1 transformations, then remove only the two
        # registered date features. Skip v1's 35-column order guard here.
        result, unknown = super().transform(frame, _fitting=True)
        if not self.include_day_index:
            result = result.drop(columns=list(DATE_FEATURES))
        if not _fitting and list(result.columns) != self.feature_names:
            raise ContractError("Ablation feature order mismatch")
        return result, unknown

    def save(self, path):
        super().save(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        value["ablation_include_day_index"] = self.include_day_index
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        encoder = super().load(path)
        value = json.loads(path.read_text(encoding="utf-8"))
        flag = value["ablation_include_day_index"]
        if type(flag) is not bool:
            raise ContractError("Invalid ablation feature flag")
        encoder.include_day_index = flag
        if any((name in encoder.feature_names) != flag for name in DATE_FEATURES):
            raise ContractError("Date feature flag disagrees with saved feature list")
        return encoder


class AblationBundle(QuantileBundle):
    def __init__(self, training, feature_params, include_day_index=False):
        super().__init__(training, feature_params)
        if type(include_day_index) is not bool:
            raise ContractError("include_day_index must be boolean")
        self.include_day_index = include_day_index

    def fit(self, raw, y):
        # Training parameters, Dataset construction and alpha loop deliberately
        # match QuantileBundle.fit; the encoder's date switch is the sole change.
        y = np.asarray(y, dtype=float)
        if len(raw) != len(y) or not len(y) or not (np.isfinite(y) & (y > 0) & (y < 2160)).all():
            raise ContractError("Invalid ablation labels")
        self.encoder = AblationEncoder(**self.feature_params, include_day_index=self.include_day_index).fit(raw)
        X, _ = self.encoder.transform(raw)
        params = {k: self.training[k] for k in (
            "num_threads", "num_leaves", "min_data_in_leaf", "learning_rate", "max_bin", "seed")}
        params.update(objective="quantile", metric="quantile", verbosity=-1,
                      deterministic=True, force_col_wise=True)
        dataset = lightgbm().Dataset(X, label=y, categorical_feature=list(CAT_COLUMNS),
                                     params={"max_bin": params["max_bin"]}, free_raw_data=True)
        for q in QUANTILES:
            print(f"[Ablation] Q{int(q*100)}: {len(y):,} rows, {self.training['num_boost_round']} rounds", flush=True)
            self.models[q] = lightgbm().train({**params, "alpha": q}, dataset,
                                              num_boost_round=self.training["num_boost_round"])
        self.fit_rows = len(y)
        return self

    def save(self, directory):
        super().save(directory)
        path = directory / "model.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["ablation_include_day_index"] = self.include_day_index
        path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory):
        meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if meta["format_version"] != 1 or set(meta["files"]) != {"encoder.json", "q50.txt", "q90.txt", "q97.txt"}:
            raise ContractError("Invalid ablation bundle format")
        for name, value in meta["files"].items():
            if sha256(directory / name) != value:
                raise ContractError(f"Ablation artifact hash mismatch: {name}")
        bundle = cls(meta["training"], meta["feature_params"], meta["ablation_include_day_index"])
        bundle.encoder = AblationEncoder.load(directory / "encoder.json")
        if bundle.encoder.include_day_index != bundle.include_day_index:
            raise ContractError("Model/encoder date flags differ")
        bundle.models = {q: lightgbm().Booster(model_str=(directory / f"q{int(q*100)}.txt").read_text(encoding="utf-8")) for q in QUANTILES}
        bundle.fit_rows = meta["fit_rows"]
        if any(model.feature_name() != bundle.encoder.feature_names for model in bundle.models.values()):
            raise ContractError("Ablation model feature order mismatch")
        return bundle


def mature_fit(frame, fit_cut, days):
    if type(days) is not int or days not in (0, 7, 14):
        raise ContractError("Controlled experiment maturity_days must be 0, 7 or 14")
    cut = pd.Timestamp(fit_cut)
    if pd.isna(cut) or cut.tzinfo is not None:
        raise ContractError("Invalid ablation cutoff")
    if frame.empty or frame[["issue_time", "sign_time"]].isna().any().any():
        raise ContractError("Empty or invalid fit cohort")
    if not ((frame.issue_time < cut) & (frame.sign_time < cut)).all():
        raise ContractError("Fit cohort contains not-yet-available labels/decisions")
    result = frame.loc[frame.issue_time <= cut - pd.Timedelta(days=days)].reset_index(drop=True)
    if result.empty:
        raise ContractError(f"No eligible rows after {days}-day maturity gap")
    return result
