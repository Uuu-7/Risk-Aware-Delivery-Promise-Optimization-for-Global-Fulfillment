# Results and evidence

| Method | Mean strict development A |
|---|---:|
| B2 | 343.4498 |
| Raw m14 | 238.7839 |
| O1 B2 blend 10% | 240.0403 |
| O1 B2 blend 20% | 242.4322 |
| O2 provider weighting | 344.5358 |
| O3 remaining-time target | 236.2731 |
| O4 causal history | 251.1137 |
| Original calibration | 222.0286 |
| O5 mature calibration | 124.0984 |

The same two development windows were reused: 2026-09-01 through 09-08 and 09-08 through 09-15 (half-open). O5 per-window A: 138.9610 and 109.2357. O1/O2/O4 were rejected; O3's small improvement was not stacked into the final model. The mean A reduction versus raw m14 is 48.03%, accompanied by MAE rising from 75.7065 to 93.1184 hours. O5 failing on-time/severe groups are 1/3 and 0/5 in the two windows. Results do not imply all providers satisfy targets.

Consolidated records preserve original cell values with a source_run provenance column: [experiment metrics](evidence/experiment_metrics.csv), [paired deltas](evidence/paired_deltas.csv), [provider metrics](evidence/service_metrics.csv). Different source schemas remain distinct columns; blanks mean a source did not contain that field. Provider MAE and risk must be assessed alongside the official objective.

The old raw m14 single frozen acceptance A=203.328883 is historical evidence for raw m14 only. It is not an O5 blind acceptance. Full historical development artifacts are in the [archive branch](https://github.com/Uuu-7/Delivery-Promise-Optimization/tree/archive/full-development-20261207).

## Final execution and limits

The original accepted final run used 1,000,000 fit rows and 685,170 calibration rows, and produced 911,415 test predictions. All calibration model outputs and all test model-plus-calibrator outputs were replayed exactly. Runtime was 242.313 seconds in the original environment; peak memory and online business savings were not measured. Official test A is unknown.

The original receipt, training/calibration manifests and diagnostics remain under [the final run directory](../artifacts/runs/o5_final_m14_mature21_v1). Their historical seals may reference historical workspace files omitted from the final package. They are preserved records, not the current transport manifest. Use scripts/delivery.py for the supported final handoff.
