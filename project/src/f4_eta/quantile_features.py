"""Decision-time feature registry and fit-only transformations for P3."""

import json

import numpy as np
import pandas as pd

from .contracts import ContractError, check_features
from .temporal import parse_time

CAT_COLUMNS = (
    "shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm",
    "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd", "mode_category",
    "business_tp", "operation_type", "route_cat", "sale_area", "send_country_nm",
)
NUM_COLUMNS = ("weight", "pkg_goods_cnt")
RAW_COLUMNS = (*CAT_COLUMNS, *NUM_COLUMNS, "pay_time", "issue_time")


def raw_inputs(frame):
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ContractError(f"Missing P3 inputs: {sorted(missing)}")
    check_features(RAW_COLUMNS)
    return frame.loc[:, list(RAW_COLUMNS)].copy()


class FeatureEncoder:
    def __init__(self, cap_quantile=0.999):
        if not 0.5 <= cap_quantile < 1:
            raise ContractError("cap_quantile must be in [0.5,1)")
        self.cap_quantile = float(cap_quantile)
        self.categories = {}
        self.numeric = {}
        self.feature_names = None

    @staticmethod
    def check(frame):
        if tuple(frame.columns) != RAW_COLUMNS:
            raise ContractError("Pass only the registered raw decision-time P3 columns")

    def fit(self, frame):
        self.check(frame)
        if frame.empty:
            raise ContractError("Cannot fit encoder on empty data")
        # pd.unique on observed values, NOT .cat.categories (which could contain
        # unused values from storage compression across the full offline CSV).
        self.categories = {c: {v: i for i, v in enumerate(sorted(pd.unique(frame[c].astype("string").fillna(""))))}
                           for c in CAT_COLUMNS}
        for c in NUM_COLUMNS:
            values = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
            valid = values[np.isfinite(values) & (values > 0)]
            if not len(valid):
                raise ContractError(f"No valid positive fit values for {c}")
            self.numeric[c] = {"median": float(np.median(valid)),
                               "cap": float(np.quantile(valid, self.cap_quantile))}
        transformed, _ = self.transform(frame.iloc[:1], _fitting=True)
        self.feature_names = list(transformed.columns)
        return self

    @staticmethod
    def elapsed(frame):
        return ((parse_time(frame.issue_time) - parse_time(frame.pay_time)).dt.total_seconds() / 3600).clip(lower=0).fillna(0).to_numpy(dtype=float)

    def transform(self, frame, _fitting=False):
        self.check(frame)
        if not self.categories or not self.numeric:
            raise ContractError("Encoder has not been fitted")
        output, unknown, numeric_values = {}, {}, {}
        for c in CAT_COLUMNS:
            values = frame[c].astype("string").fillna("")
            mapped = values.map(self.categories[c]).fillna(-1)
            output[c] = mapped.to_numpy(dtype=np.float32)
            unknown[c] = int(mapped.eq(-1).sum())
        for c in NUM_COLUMNS:
            values = pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)
            bad = ~np.isfinite(values) | (values <= 0)
            cleaned = np.where(bad, self.numeric[c]["median"], values)
            cap = self.numeric[c]["cap"]
            output[f"{c}_invalid"] = bad.astype(np.float32)
            output[f"{c}_above_fit_cap"] = (cleaned > cap).astype(np.float32)
            output[f"{c}_capped"] = np.minimum(cleaned, cap)
            output[f"{c}_log1p"] = np.log1p(cleaned)
            numeric_values[c] = output[f"{c}_capped"]
        output["weight_per_item"] = numeric_values["weight"] / np.maximum(numeric_values["pkg_goods_cnt"], 1)
        for c in ("pay_time", "issue_time"):
            values = parse_time(frame[c])
            output[f"{c}_invalid"] = values.isna().to_numpy(dtype=np.float32)
            output[f"{c}_hour"] = values.dt.hour.fillna(-1).to_numpy()
            output[f"{c}_weekday"] = values.dt.dayofweek.fillna(-1).to_numpy()
            output[f"{c}_day_index"] = ((values - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400).fillna(-1).to_numpy()
        delta = (parse_time(frame.issue_time) - parse_time(frame.pay_time)).dt.total_seconds().to_numpy() / 3600
        output["elapsed_invalid"] = (~np.isfinite(delta) | (delta < 0)).astype(np.float32)
        output["elapsed_hours"] = np.maximum(np.nan_to_num(delta, nan=0), 0)
        output["elapsed_log1p"] = np.log1p(output["elapsed_hours"])
        result = pd.DataFrame(output, index=frame.index).astype(np.float32)
        if not np.isfinite(result.to_numpy()).all():
            raise ContractError("Engineered P3 features contain nonfinite values")
        if not _fitting and list(result.columns) != self.feature_names:
            raise ContractError("P3 feature order differs from fitted encoder")
        return result, unknown

    def provenance(self):
        result = {}
        for name in self.feature_names:
            if name in CAT_COLUMNS:
                sources = [name]
            elif name == "weight_per_item":
                sources = list(NUM_COLUMNS)
            elif name.startswith("elapsed"):
                sources = ["pay_time", "issue_time"]
            else:
                sources = [c for c in (*NUM_COLUMNS, "pay_time", "issue_time") if name.startswith(c + "_")]
            result[name] = {"sources": sources, "available_at": "issue_time"}
        return result

    def save(self, path):
        value = {"format_version": 1, "cap_quantile": self.cap_quantile, "categories": self.categories,
                 "numeric": self.numeric, "feature_names": self.feature_names, "provenance": self.provenance()}
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value["format_version"] != 1 or set(value["categories"]) != set(CAT_COLUMNS):
            raise ContractError("Invalid P3 encoder format")
        encoder = cls(value["cap_quantile"])
        encoder.categories, encoder.numeric = value["categories"], value["numeric"]
        encoder.feature_names = value["feature_names"]
        for mapping in encoder.categories.values():
            if sorted(mapping.values()) != list(range(len(mapping))):
                raise ContractError("Nonconsecutive category mapping")
        for c in NUM_COLUMNS:
            stats = encoder.numeric[c]
            if not all(np.isfinite(stats[k]) and stats[k] > 0 for k in ("median", "cap")):
                raise ContractError("Invalid numeric encoder statistics")
        return encoder
