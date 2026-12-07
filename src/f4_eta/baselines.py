"""Fixed empirical-quantile baselines. No event fields or target encoding."""

import json

import numpy as np
import pandas as pd

from .contracts import ContractError, check_features

INPUTS = ("lgs_company_nm", "shpp_chnl", "shpp_prvn_nm")
CANDIDATES = ("B0_global", "B1_provider", "B2_hierarchy")
LEVELS = (
    ("provider", INPUTS[:1]),
    ("provider_channel", INPUTS[:2]),
    ("provider_channel_state", INPUTS),
)


def features(frame):
    if not set(INPUTS).issubset(frame.columns):
        raise ContractError(f"Baseline requires {INPUTS}")
    result = frame.loc[:, list(INPUTS)].copy()
    check_features(result.columns)
    return result


class QuantileBaseline:
    def __init__(self, name, min_group_size=100, on_time_quantile=0.90,
                 severe_quantile=0.97, severe_margin_hours=24.0):
        if name not in CANDIDATES:
            raise ContractError(f"Unknown baseline: {name}")
        if type(min_group_size) is not int or min_group_size <= 0:
            raise ContractError("min_group_size must be a positive integer")
        if not (0 < on_time_quantile < severe_quantile < 1):
            raise ContractError("Invalid baseline quantiles")
        if not np.isfinite(severe_margin_hours) or severe_margin_hours < 0:
            raise ContractError("Invalid severe delay margin")
        self.name = name
        self.params = dict(min_group_size=min_group_size, on_time_quantile=float(on_time_quantile),
                           severe_quantile=float(severe_quantile), severe_margin_hours=float(severe_margin_hours))
        self.global_hours = None
        self.tables = []

    @staticmethod
    def _check_X(X):
        if tuple(X.columns) != INPUTS:
            raise ContractError("Pass only the three baseline decision-time fields, in canonical order")
        if X.isna().any().any():
            raise ContractError("Normalize missing baseline categories to empty strings")

    def fit(self, X, y):
        self._check_X(X)
        values = np.asarray(y, dtype=float)
        if len(X) != len(values) or not len(values) or not (np.isfinite(values) & (values > 0) & (values < 2160)).all():
            raise ContractError("Fit labels must be aligned, nonempty, finite and inside (0,2160)")
        p = self.params
        a = np.quantile(values, p["on_time_quantile"], method="higher")
        b = np.quantile(values, p["severe_quantile"], method="higher") - p["severe_margin_hours"]
        self.global_hours = float(np.nextafter(max(a, b), np.inf))
        self.tables = []
        levels = () if self.name == CANDIDATES[0] else LEVELS[:1] if self.name == CANDIDATES[1] else LEVELS
        data = X.reset_index(drop=True).copy()
        data["target"] = values
        for name, keys in levels:
            grouped = data.groupby(list(keys), observed=True, dropna=False).target
            counts = grouped.size()
            q = grouped.quantile([p["on_time_quantile"], p["severe_quantile"]], interpolation="higher").unstack()
            hours = np.maximum(q[p["on_time_quantile"]], q[p["severe_quantile"]] - p["severe_margin_hours"])
            table = pd.DataFrame({"count": counts, "hours": np.nextafter(hours, np.inf)})
            table = table.loc[table["count"] >= p["min_group_size"]].reset_index()
            self.tables.append((name, tuple(keys), table))
        return self

    def predict(self, X):
        self._check_X(X)
        if self.global_hours is None:
            raise ContractError("Baseline has not been fitted")
        result = np.full(len(X), self.global_hours, dtype=float)
        used = np.full(len(X), "global", dtype=object)
        for name, keys, table in self.tables:
            # Left joins preserve the input order; eligible fine groups override
            # coarse groups, while rare/unseen groups retain the prior fallback.
            joined = X.loc[:, list(keys)].merge(table.loc[:, [*keys, "hours"]],
                                                on=list(keys), how="left", sort=False, validate="many_to_one")
            values = joined.hours.to_numpy(dtype=float)
            mask = np.isfinite(values)
            result[mask], used[mask] = values[mask], name
        return result, dict(pd.Series(used).value_counts())

    def save(self, path):
        if self.global_hours is None:
            raise ContractError("Cannot save an unfitted baseline")
        value = {"format_version": 1, "name": self.name, "params": self.params,
                 "features": list(INPUTS), "global_hours": self.global_hours,
                 "tables": [{"name": name, "keys": list(keys), "rows": table.to_dict("records")}
                            for name, keys, table in self.tables]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value["format_version"] != 1 or tuple(value["features"]) != INPUTS:
            raise ContractError("Unsupported baseline model format")
        model = cls(value["name"], **value["params"])
        model.global_hours = float(value["global_hours"])
        if not np.isfinite(model.global_hours) or model.global_hours <= 0:
            raise ContractError("Invalid global prediction in model")
        expected = () if model.name == CANDIDATES[0] else LEVELS[:1] if model.name == CANDIDATES[1] else LEVELS
        if len(value["tables"]) != len(expected):
            raise ContractError("Unexpected hierarchy levels in model")
        for record, (name, keys) in zip(value["tables"], expected):
            if record["name"] != name or tuple(record["keys"]) != keys:
                raise ContractError("Invalid hierarchy in model")
            table = pd.DataFrame(record["rows"], columns=[*keys, "count", "hours"])
            if table.duplicated(list(keys)).any() or table.loc[:, list(keys)].isna().any().any():
                raise ContractError("Invalid group keys in model")
            hours = pd.to_numeric(table.hours, errors="coerce").to_numpy(dtype=float)
            counts = pd.to_numeric(table["count"], errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(hours) & (hours > 0) & np.isfinite(counts) & (counts >= model.params["min_group_size"])).all():
                raise ContractError("Invalid group estimates in model")
            model.tables.append((name, keys, table))
        return model
