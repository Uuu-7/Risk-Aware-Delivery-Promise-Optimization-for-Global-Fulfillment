# Risk-Aware Delivery Promise Optimization for Global Fulfillment

**SHEIN AI Challenge 2026 · Global Intelligent Fulfillment · F4**  

**English** | [简体中文](README.zh-CN.md)

A reproducible delivery-promise pipeline: fixed LightGBM quantile models, an independent mature calibration cohort, exact prediction replay, and a local Streamlit workbench. Predictions are total hours **from payment**, issued using information available at warehouse entry.

## Results and limitations

| Method | Mean strict A on two development windows ↓ |
|---|---:|
| B2 baseline | 343.4498 |
| Raw m14 | 238.7839 |
| Original calibration cohort | 222.0286 |
| Mature independent calibration (O5) | **124.0984** |

O5 development A is **48.03% lower than raw m14**. These windows were reused for development: this is **not a new blind acceptance or an official test score**. MAE increased from 75.7065 to 93.1184 hours; the A gain mainly reflects lower risk penalties with more conservative promises. Some provider tail-risk targets still fail. Calendar drift, older fit data and completed-parcel selection bias remain limitations; no live business savings have been measured.

The final pipeline used **1,000,000 fit rows**, **685,170 independent calibration labels**, and produced **911,415 unique test predictions**. Every calibration base prediction and every test model-plus-calibrator prediction were replayed exactly. Total measured execution: **242.313 seconds** in the original environment; peak memory was not measured. **Official test A is unknown.**

Final candidate: `submissions/o5_final_m14_mature21_v1.csv`  
SHA256: `fd3e5d957b4db8a9db44f1278556feca1c3fdd4cffbfe001214f20fb7e404a70`

## Final repository and development archive

This main branch contains the fixed final pipeline, local UI, necessary transitive modules, compact evidence. Historical launchers, tests, experimental configurations and process documents are preserved in the [full development archive](https://github.com/Uuu-7/Delivery-Promise-Optimization/tree/archive/full-development-20261207). Some retained modules have historical names because the frozen final implementation imports them; their original bytes are preserved.

Official raw datasets, virtual environments and frozen model artifacts are supplied separately. A source-only checkout can reproduce final training, independent calibration and test predictions after the official CSVs are provided. The fixed recipe is in `configs/final_recipe.json`; `artifacts/delivery_manifest.json` binds code, roles, input fingerprints and the accepted outputs.

Frozen model artifacts and submission materials are not in this GitHub source checkout. They accompany the competition submission in a separate standalone code-and-model ZIP. It excludes official raw CSVs and Python environments. When used in a fresh directory, extract that ZIP as a complete project and install the pinned dependencies. Localhost is not a public Demo.

## Quick start (Windows / PowerShell)

Python **3.12** is required; the original interpreter was **3.12.16**.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements/requirements-p3.lock.txt

# Standalone artifact handoff only: verify frozen files and native probes.
.\.venv\Scripts\python.exe scripts/delivery.py verify

# Add official data/test_202609.csv for full native replay.
.\.venv\Scripts\python.exe scripts/delivery.py verify --full

# Frozen inference; output must be a NEW path.
.\.venv\Scripts\python.exe scripts/delivery.py predict --input data/test_202609.csv --output reproduced/new_predictions.csv
```

Prediction CSVs contain exactly `pkg_no,pred_hours`. Only decision-time fields are allowed. For the longer refit, place unmodified official `train_202608_0920.csv` and `test_202609.csv` in `data/`:

```powershell
.\.venv\Scripts\python.exe scripts/delivery.py reproduce --output-dir reproduced/o5_refit
```

This reconstructs the original roles and seeded sample, checks their fingerprints, then trains and independently calibrates the fixed recipe. No final-calibration score tuning is performed. Refit comparison is recorded in `summary.json`; bit-identical refit results across different platforms/builds are not guaranteed. Frozen-model replay is the primary exact check. Existing evidence and submissions are never overwritten.

## Local UI

In the separately supplied standalone artifact handoff, with frozen artifacts present:

```powershell
.\scripts\setup_ui.ps1
.\scripts\run_ui.ps1
```

Open **http://127.0.0.1:8501**. The four views cover results, parcel lookup, CSV inference/download and provider analysis. The UI uses a separate `.venv-ui`, never retrains, and distinguishes development metrics from unlabeled test predictions. Upload limit: 10,000 rows / 20 MB. The SHEIN-inspired interface retains a competition-demo label; see [logo attribution](ui/assets/README.md).

## Fixed temporal recipe

- Final origin: **2026-09-21 00:00:00**, original CSV clock.
- Fit pool: `issue <= 2026-08-24 00:00:00`, `sign < 2026-09-07 00:00:00`.
- Calibration: `2026-08-24 00:00:00 < issue <= 2026-08-31 00:00:00`, `sign < 2026-09-21 00:00:00`.
- All eligible fit keys are disjoint from the entire calibration cohort, before sampling.
- 19 raw inputs, 33 derived features, Q50/Q90/Q97, no absolute day indices or sample weighting.
- Base: `max(repaired_Q90, repaired_Q97-24)`; provider residual shrinkage `k=1000`, minimum count 100, margin 6h, bounded offsets `[0,48]`.

## Evidence, verification and AI collaboration

[Method](docs/METHOD.md) · [Results and experiment evidence](docs/RESULTS.md) · [Reproduction and artifact guide](docs/REPRODUCTION.md) · [UI guide](docs/UI_GUIDE.md) · [AI collaboration](docs/AI_COLLABORATION.md)

Historical tests and experiment launchers are available in the linked development archive. This local final handoff contains the supported training, verification, inference and UI entry points; use `scripts/delivery.py verify` to check frozen outputs. See [local directory guide](docs/LOCAL_LAYOUT.md) for the retained files and submission materials.

Only OpenAI Codex was used for AI collaboration. The participant ran long jobs locally, returned failures/results and made adoption decisions. The specific model sub-version and billed cost were not reliably retained; self-reported effort was approximately 25 hours. Model performance and official test-score limitations are documented above.

Core libraries: LightGBM (MIT), NumPy/pandas/SciPy (BSD-family notices), Streamlit (Apache-2.0), Altair (BSD-3-Clause). Data and `tools/score.py` are supplied by the official challenge. No external training data were used. See [third-party notices](THIRD_PARTY_NOTICES.md).
