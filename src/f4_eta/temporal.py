"""Point-in-time eligibility. Audit labels never become parcel input features."""

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from .contracts import ContractError, EVENT_COLUMNS, FEATURE_COLUMNS, LABEL

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def parse_time(values):
    return pd.to_datetime(values, format=TIME_FORMAT, errors="coerce")


@dataclass(frozen=True)
class Window:
    name: str
    purpose: str
    fit_cut: pd.Timestamp
    calibration_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp

    @classmethod
    def from_config(cls, config):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", config["name"]):
            raise ContractError("Invalid window name")
        result = cls(config["name"], config["purpose"], *[
            pd.Timestamp(config[k]) for k in (
                "fit_cut", "calibration_end", "validation_start", "validation_end")
        ])
        times = (result.fit_cut, result.calibration_end, result.validation_start, result.validation_end)
        if any(pd.isna(t) or t.tzinfo is not None for t in times) or not all(a < b for a, b in zip(times, times[1:])):
            raise ContractError("Window times must be increasing, timezone-naive CSV-clock times")
        if result.purpose not in {"development", "frozen_acceptance"}:
            raise ContractError("Unknown window purpose")
        return result

    def masks(self, issue, sign):
        fit_candidates = issue < self.fit_cut
        calibration_candidates = (issue >= self.fit_cut) & (issue < self.calibration_end)
        return {
            "fit": fit_candidates & (sign < self.fit_cut),
            "calibration": calibration_candidates & (sign < self.validation_start),
            # Do NOT filter validation by sign_time: late deliveries are required.
            "validation": (issue >= self.validation_start) & (issue < self.validation_end),
            "fit_unavailable": fit_candidates & ~(sign < self.fit_cut),
            "calibration_unavailable": calibration_candidates & ~(sign < self.validation_start),
        }


def decision_features(frame):
    """Only original decision-time inputs; ID/event/label columns are excluded."""
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ContractError(f"Missing decision-time inputs: {sorted(missing)}")
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()


def point_in_time_history(frame, decision_time, target_pkg_no, required_events=()):
    """Eligible *other* completed parcels for historical aggregation, not features.

    A conservative completed-parcel policy: both issue and sign precede target
    decision time, and every event used in a statistic is already observed.
    Consumers must separately reject negative event-to-event durations.
    """
    if set(required_events) - set(EVENT_COLUMNS):
        raise ContractError("History requested an unknown event")
    cut = pd.Timestamp(decision_time)
    if pd.isna(cut) or cut.tzinfo is not None:
        raise ContractError("History cutoff must be a timezone-naive CSV-clock time")
    issue, sign = parse_time(frame.issue_time), parse_time(frame.sign_time)
    label = pd.to_numeric(frame[LABEL], errors="coerce")
    eligible = ((issue < cut) & (sign < cut) & frame.pkg_no.ne(target_pkg_no)
                & np.isfinite(label) & (label > 0) & (label < 2160))
    for column in required_events:
        eligible &= parse_time(frame[column]) < cut
    return frame.loc[eligible].copy()
