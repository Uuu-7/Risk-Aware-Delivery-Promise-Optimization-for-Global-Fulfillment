# Fixed final method

The target is total payment-to-sign hours; predictions use information available at warehouse entry. The final model uses 19 decision-time fields, 33 derived features, fixed LightGBM Q50/Q90/Q97 quantiles, 200 rounds, 8 CPU threads, 31 leaves, minimum leaf 100, learning rate 0.05, max_bin 127, seed 42, a 1,000,000-row fit sample and a 0.999 fit-only cap. No absolute day indices or provider weighting are used.

Base promise: max(repaired_Q90, repaired_Q97 - 24). Independent provider residual calibration uses shrinkage k=1000, minimum provider count 100, a 6-hour margin and offsets bounded to [0,48] hours; predictions are floored at elapsed hours. Unknown providers use the frozen global fallback.

## Final temporal roles (original CSV clock)

| Role | Issue boundary | Available sign labels |
|---|---|---|
| Fit pool | issue <= 2026-08-24 00:00 | sign < 2026-09-07 00:00 |
| Calibration cohort | 2026-08-24 00:00 < issue <= 2026-08-31 00:00 | sign < 2026-09-21 00:00 |
| Frozen origin | 2026-09-21 00:00 | No test labels used |

All eligible fit keys are disjoint from the entire calibration cohort before sampling. The source has 5,267,074 rows; 2,504,853 fit-eligible rows yield the fixed 1,000,000 sample. The calibration cohort has 686,900 rows: 685,170 available and 1,730 unavailable labels. Raw data and role fingerprints are checked before training. Configuration: [final_recipe.json](../configs/final_recipe.json); accepted role audit: [role_audit.json](evidence/role_audit.json).

The strict objective is A = abs(mean(pred)-mean(actual)) + 500*sum_provider(max(0,0.9-on_time_rate)) + 500*sum_provider(max(0,severe_late_rate-0.03)), where severe lateness means actual-pred > 24 hours. ME is absolute mean error, not MAE. Official implementation: [score.py](../src/tools/score.py).

Maturity reduces incomplete-label exposure but also changes calendar composition and freshness. It is not proof of unbiased tail calibration or causality. No final-cohort score tuning is performed.
