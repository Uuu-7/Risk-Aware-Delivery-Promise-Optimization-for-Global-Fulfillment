"""LightGBM quantile bundle with fixed training rounds and saved transformations."""

import json

import numpy as np
import pandas as pd

from .contracts import ContractError
from .profiling import sha256
from .quantile_features import CAT_COLUMNS, FeatureEncoder

QUANTILES = (0.50, 0.90, 0.97)
POLICIES = ("Q90", "Q90_Q97")


def lightgbm():
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ContractError("Install requirements-p3.lock.txt into .venv before P3") from exc
    return lgb


def sample_fit(frame, max_train_rows, seed):
    if type(max_train_rows) is not int or max_train_rows < 0 or type(seed) is not int or seed < 0:
        raise ContractError("max_train_rows must be nonnegative and seed a nonnegative integer")
    ids = np.arange(len(frame))
    if max_train_rows and len(ids) > max_train_rows:
        ids = np.sort(np.random.default_rng(seed).choice(ids, max_train_rows, replace=False))
    return frame.iloc[ids].reset_index(drop=True)


def repair_quantiles(raw, elapsed):
    raw = np.asarray(raw, dtype=float)
    elapsed = np.asarray(elapsed, dtype=float)
    if (raw.ndim != 2 or raw.shape[1] != 3 or len(raw) != len(elapsed) or
            not np.isfinite(raw).all() or not np.isfinite(elapsed).all() or (elapsed < 0).any()):
        raise ContractError("Invalid quantile predictions")
    crossing = int(((raw[:, 0] > raw[:, 1]) | (raw[:, 1] > raw[:, 2])).sum())
    floor = np.maximum(elapsed, 1e-6)
    repaired = np.maximum.accumulate(np.maximum(raw, floor[:, None]), axis=1)
    return repaired, {"raw_crossing_rows": crossing, "rows": len(raw),
                      "raw_values_below_elapsed": int((raw < floor[:, None]).sum())}


def promise(quantiles, policy):
    if policy == "Q90":
        return quantiles[:, 1].copy()
    if policy == "Q90_Q97":
        return np.maximum(quantiles[:, 1], quantiles[:, 2] - 24)
    raise ContractError(f"Unknown P3 promise policy: {policy}")


class QuantileBundle:
    def __init__(self, training, feature_params):
        self.training = dict(training)
        self.feature_params = dict(feature_params)
        for key in ("num_boost_round", "num_threads", "num_leaves", "min_data_in_leaf", "max_bin"):
            if type(training[key]) is not int or training[key] <= 0:
                raise ContractError(f"{key} must be a positive integer")
        if training["max_bin"] < 2 or training["num_leaves"] < 2 or not 0 < training["learning_rate"] <= 1:
            raise ContractError("Invalid LightGBM training parameters")
        FeatureEncoder(**feature_params)
        sample_fit(pd.DataFrame(), training["max_train_rows"], training["seed"])
        self.encoder = None
        self.models = {}
        self.fit_rows = None

    def fit(self, raw, y):
        lgb = lightgbm()
        y = np.asarray(y, dtype=float)
        if len(raw) != len(y) or not len(y) or not (np.isfinite(y) & (y > 0) & (y < 2160)).all():
            raise ContractError("P3 labels must be aligned, nonempty and inside (0,2160)")
        self.encoder = FeatureEncoder(**self.feature_params).fit(raw)
        X, _ = self.encoder.transform(raw)
        params = {k: self.training[k] for k in (
            "num_threads", "num_leaves", "min_data_in_leaf", "learning_rate", "max_bin", "seed")}
        params.update(objective="quantile", metric="quantile", verbosity=-1,
                      deterministic=True, force_col_wise=True)
        dataset = lgb.Dataset(X, label=y, categorical_feature=list(CAT_COLUMNS),
                              params={"max_bin": params["max_bin"]}, free_raw_data=True)
        for q in QUANTILES:
            print(f"[P3] Training Q{int(q*100)}: {len(y):,} fit rows, {self.training['num_boost_round']} rounds", flush=True)
            # No validation/calibration labels, early stopping or callbacks are
            # passed into fitting. Rounds are fixed in the run configuration.
            self.models[q] = lgb.train({**params, "alpha": q}, dataset,
                                       num_boost_round=self.training["num_boost_round"])
        self.fit_rows = len(y)
        return self

    def predict(self, raw):
        if self.encoder is None or set(self.models) != set(QUANTILES):
            raise ContractError("Quantile bundle has not been fitted")
        X, unknown = self.encoder.transform(raw)
        predictions = np.column_stack([self.models[q].predict(X, num_threads=self.training["num_threads"]) for q in QUANTILES])
        result, diagnostics = repair_quantiles(predictions, self.encoder.elapsed(raw))
        diagnostics["unknown_category_counts"] = unknown
        return result, diagnostics

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.encoder.save(directory / "encoder.json")
        files = {"encoder.json": sha256(directory / "encoder.json")}
        for q in QUANTILES:
            name = f"q{int(q*100)}.txt"
            # Use Python file I/O: native Windows filename APIs can reject paths
            # containing Unicode user/project names.
            (directory / name).write_text(self.models[q].model_to_string(), encoding="utf-8")
            files[name] = sha256(directory / name)
            pd.DataFrame({"feature": self.encoder.feature_names,
                          "gain": self.models[q].feature_importance(importance_type="gain"),
                          "split": self.models[q].feature_importance(importance_type="split")}).to_csv(
                              directory / f"q{int(q*100)}.importance.csv", index=False)
        meta = {"format_version": 1, "training": self.training, "feature_params": self.feature_params,
                "fit_rows": self.fit_rows, "files": files, "lightgbm_version": lightgbm().__version__}
        (directory / "model.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory):
        meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        expected = {"encoder.json", "q50.txt", "q90.txt", "q97.txt"}
        if meta["format_version"] != 1 or set(meta["files"]) != expected:
            raise ContractError("Invalid quantile bundle manifest")
        for name, value in meta["files"].items():
            if sha256(directory / name) != value:
                raise ContractError(f"Quantile model artifact hash mismatch: {name}")
        model = cls(meta["training"], meta["feature_params"])
        model.encoder = FeatureEncoder.load(directory / "encoder.json")
        model.models = {q: lightgbm().Booster(model_str=(directory / f"q{int(q*100)}.txt").read_text(encoding="utf-8")) for q in QUANTILES}
        model.fit_rows = meta["fit_rows"]
        if any(m.feature_name() != model.encoder.feature_names for m in model.models.values()):
            raise ContractError("Saved booster and encoder feature order differ")
        return model
