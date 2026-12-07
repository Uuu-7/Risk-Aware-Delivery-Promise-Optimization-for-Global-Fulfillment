"""Strict contracts around the unchanged official scoring function."""

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import ContractError, LABEL, PRED_COLUMNS, TRUTH_COLUMNS, header

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def official_score():
    path = PROJECT_ROOT / "src" / "tools" / "score.py"
    spec = importlib.util.spec_from_file_location("f4_official_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def require_keys(values, name):
    keys = pd.Series(values, dtype="string").reset_index(drop=True)
    if keys.empty or keys.isna().any() or keys.str.strip().eq("").any():
        raise ContractError(f"{name}: keys must be nonempty")
    if keys.duplicated().any():
        raise ContractError(f"{name}: duplicate pkg_no")
    return keys


def validate_prediction(pred: pd.DataFrame, expected_keys) -> dict:
    if tuple(pred.columns) != PRED_COLUMNS:
        raise ContractError("Prediction columns must be exactly pkg_no,pred_hours")
    expected = require_keys(expected_keys, "reference")
    actual = require_keys(pred["pkg_no"], "prediction")
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise ContractError(f"pkg_no mismatch: missing={len(missing)}, extra={len(extra)}")
    values = pd.to_numeric(pred["pred_hours"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ContractError("pred_hours must be finite and positive")
    return {
        "rows": len(pred), "unique_keys": len(actual),
        "min_hours": float(values.min()), "max_hours": float(values.max()),
        "mean_hours": float(values.mean()),
    }


def read_prediction(path: Path):
    if header(path) != PRED_COLUMNS:
        raise ContractError("Prediction CSV must have exactly pkg_no,pred_hours")
    return pd.read_csv(path, dtype={"pkg_no": "string"}, keep_default_na=False)


def evaluate(truth: pd.DataFrame, pred: pd.DataFrame):
    if not set(TRUTH_COLUMNS).issubset(truth.columns):
        raise ContractError(f"Truth requires {TRUTH_COLUMNS}")
    summary = validate_prediction(pred, truth["pkg_no"])
    truth = truth.loc[:, list(TRUTH_COLUMNS)].copy()
    groups = truth["lgs_company_nm"].astype("string")
    if groups.isna().any() or groups.str.strip().eq("").any():
        raise ContractError("Truth service provider must be nonempty")
    y = pd.to_numeric(truth[LABEL], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(y) & (y > 0)).all():
        raise ContractError("Truth labels must be finite and positive")
    joined = truth.merge(pred, on="pkg_no", validate="one_to_one")
    y = pd.to_numeric(joined[LABEL]).to_numpy(dtype=float)
    T = pd.to_numeric(joined["pred_hours"]).to_numpy(dtype=float)
    g = joined["lgs_company_nm"]
    scores = {k: float(v) for k, v in official_score()(g, y, T).items()}
    detail = pd.DataFrame({"service_provider": g, "on_time": y <= T, "severe": y - T > 24})
    by_group = detail.groupby("service_provider", sort=True).agg(
        count=("on_time", "size"), on_time_rate=("on_time", "mean"), severe_rate=("severe", "mean")
    ).reset_index()
    by_group["pen_ontime"] = 500 * (0.90 - by_group.on_time_rate).clip(lower=0)
    by_group["pen_severe"] = 500 * (by_group.severe_rate - 0.03).clip(lower=0)
    return {**scores, "mae": float(np.abs(y - T).mean()), "actual_mean": float(y.mean()),
            "prediction": summary}, by_group
