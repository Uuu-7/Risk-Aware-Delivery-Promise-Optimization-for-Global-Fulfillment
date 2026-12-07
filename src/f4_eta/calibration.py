"""Bounded residual offsets learned from point-in-time available labels only."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .contracts import ContractError, LABEL


@dataclass(frozen=True)
class CalibrationSpec:
    name: str
    mode: str = "none"
    shrinkage: int = 0
    min_count: int = 100
    lower: float = 0.0
    upper: float = 48.0
    margin: float = 0.0
    min_age_days: int = 7

    def __post_init__(self):
        if (self.mode not in {"none", "global", "provider"} or
                any(type(x) is not int or x < 0 for x in (self.shrinkage, self.min_count, self.min_age_days)) or
                self.min_count < 1 or not np.isfinite([self.lower, self.upper, self.margin]).all() or
                self.lower > 0 or self.upper < 0 or self.lower > self.upper or self.margin < 0):
            raise ContractError("Invalid bounded calibration specification")


def controlled_specs():
    """Fixed 15-candidate plan; never generate candidates from validation risks."""
    specs = [CalibrationSpec("raw")]
    for lower, tag in ((-12.0, "down12"), (0.0, "nonnegative")):
        for margin in (0.0, 6.0):
            specs.append(CalibrationSpec(f"global_{tag}_s{int(margin)}", "global", lower=lower, margin=margin))
            for shrink in (1000, 5000):
                specs.append(CalibrationSpec(f"provider_k{shrink}_{tag}_s{int(margin)}", "provider",
                                             shrinkage=shrink, lower=lower, margin=margin))
    for margin in (0.0, 6.0):
        specs.append(CalibrationSpec(f"provider_k5000_age10_s{int(margin)}", "provider",
                                     shrinkage=5000, margin=margin, min_age_days=10))
    return specs


def residual_target(residual):
    residual = np.asarray(residual, dtype=float)
    if not len(residual) or not np.isfinite(residual).all():
        raise ContractError("Residuals must be nonempty and finite")
    # y <= T+d and y-(T+d) <=24 correspond to residual Q90 and Q97-24.
    return float(np.nextafter(max(np.quantile(residual, .90, method="higher"),
                                  np.quantile(residual, .97, method="higher") - 24), np.inf))


class ResidualCalibrator:
    def __init__(self, spec):
        self.spec = spec
        self.global_target = 0.0
        self.providers = {}
        self.audit = None

    def _bound(self, target):
        return float(np.clip(target + self.spec.margin, self.spec.lower, self.spec.upper))

    def fit(self, calibration, window):
        """Reject non-calibration/future rows before accessing their residuals."""
        required = {"pkg_no", "lgs_company_nm", "issue_time", "sign_time", LABEL, "base_hours"}
        if not required.issubset(calibration.columns) or calibration.empty:
            raise ContractError("Nonempty independent calibration data required")
        issue, sign = pd.to_datetime(calibration.issue_time), pd.to_datetime(calibration.sign_time)
        if (issue.isna().any() or sign.isna().any() or
                not ((issue >= window.fit_cut) & (issue < window.calibration_end) &
                     (sign < window.validation_start)).all() or calibration.pkg_no.duplicated().any()):
            raise ContractError("Calibration contains unavailable labels or wrong time role")
        mask = issue <= window.validation_start - pd.Timedelta(days=self.spec.min_age_days)
        eligible = calibration.loc[mask]
        self.providers = {}
        self.global_target = 0.0
        self.audit = {"available_rows": len(calibration), "eligible_rows": len(eligible),
                      "as_of": str(window.validation_start), "sign_max": str(sign.max()),
                      "empty_age_cohort_identity_fallback": eligible.empty,
                      "available_labels_only": True, "selection_bias_remaining": True}
        if self.spec.mode == "none" or eligible.empty:
            return self
        y = eligible[LABEL].to_numpy(dtype=float)
        base = eligible.base_hours.to_numpy(dtype=float)
        if not (np.isfinite(y) & np.isfinite(base) & (y > 0) & (base > 0)).all():
            raise ContractError("Invalid calibration labels or predictions")
        groups = eligible.lgs_company_nm.astype("string")
        if groups.isna().any() or groups.str.strip().eq("").any():
            raise ContractError("Calibration provider must be nonempty")
        residual = y - base
        self.global_target = residual_target(residual)
        for provider in sorted(groups.unique()):
            r = residual[groups.eq(provider).to_numpy(dtype=bool)]
            n = len(r)
            target = residual_target(r)
            weight = n / (n + self.spec.shrinkage) if n >= self.spec.min_count else 0.0
            blended = weight * target + (1-weight) * self.global_target
            self.providers[str(provider)] = {"count": n, "target_hours": target, "weight": weight,
                                              "offset_hours": self._bound(blended)}
        return self

    def predict(self, providers, base, elapsed=None):
        if self.audit is None:
            raise ContractError("Calibrator must be fitted")
        groups = pd.Series(providers).astype("string").fillna("").reset_index(drop=True)
        base = np.asarray(base, dtype=float)
        floor = np.zeros(len(base)) if elapsed is None else np.asarray(elapsed, dtype=float)
        if (base.ndim != 1 or floor.shape != base.shape or len(groups) != len(base) or
                not (np.isfinite(base) & (base > 0) & np.isfinite(floor) & (floor >= 0)).all()):
            raise ContractError("Invalid inference inputs")
        identity = self.spec.mode == "none" or self.audit["empty_age_cohort_identity_fallback"]
        fallback = 0.0 if identity else self._bound(self.global_target)
        offsets = np.full(len(base), fallback)
        unknown = int((~groups.isin(self.providers)).sum())
        if self.spec.mode == "provider" and not identity:
            offsets = groups.map({k:v["offset_hours"] for k,v in self.providers.items()}).fillna(fallback).to_numpy(dtype=float)
        result = np.maximum(base + offsets, np.maximum(floor, 1e-6))
        return result, {"global_fallback_rows": unknown if self.spec.mode == "provider" else len(base),
                        "floor_clipped_rows": int((base + offsets < np.maximum(floor, 1e-6)).sum()),
                        "mean_applied_offset": float((result-base).mean())}

    def to_dict(self):
        if self.audit is None:
            raise ContractError("Cannot serialize an unfitted calibrator")
        return {"format_version": 1, "spec": asdict(self.spec), "global_target": self.global_target,
                "providers": self.providers, "audit": self.audit}

    @classmethod
    def from_dict(cls, data):
        if data["format_version"] != 1:
            raise ContractError("Unknown calibrator version")
        model = cls(CalibrationSpec(**data["spec"]))
        model.global_target, model.providers, model.audit = data["global_target"], data["providers"], data["audit"]
        return model
