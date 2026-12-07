# Risk-Aware Delivery Promise Optimization for Global Fulfillment

**SHEIN AI Challenge 2026 · Global Intelligent Fulfillment · F4**  
**English** | [简体中文](README.zh-CN.md)

Predict a delivery promise for each cross-border parcel using information available when it enters the warehouse. Balance promise length, on-time delivery and severe-lateness risk with fixed quantile models and independent mature-cohort calibration.

![Delivery promise workbench — real local overview](docs/images/overview.png)

## At a glance

| Development strict A ↓ | Final fit sample | Independent calibration | Accepted predictions |
|---:|---:|---:|---:|
| **124.0984** | **1,000,000** | **685,170** | **911,415** |

The output is **total hours from payment**, decided at warehouse entry. A deadline is payment time plus predicted hours; predictions are floored at elapsed hours. This is a promise decision, not an actual arrival timestamp or a guaranteed delivery probability.

## Results, comparisons and limitations

| Method | Mean strict A on the same two development windows ↓ | Decision |
|---|---:|---|
| B2 baseline | 343.4498 | Reference |
| Raw m14 quantile model | 238.7839 | Base-model reference |
| O1 B2 blend, 10% / 20% | 240.0403 / 242.4322 | Rejected |
| O2 provider weighting | 344.5358 | Rejected |
| O3 remaining-time target | 236.2731 | Small gain; not stacked into O5 |
| O4 causal history features | 251.1137 | Rejected |
| Original calibration cohort | 222.0286 | Cohort reference |
| **O5 mature independent calibration** | **124.0984** | Final fixed protocol |

O5 A is **48.03% lower than raw m14**. These windows were repeatedly used for development: this is **not a new blind acceptance or an official test score**. MAE increased from **75.7065 to 93.1184 hours**; more conservative promises reduce risk penalties at the cost of point-error and promise length. Some providers still fail tail-risk targets. Calendar drift, older fit data and completed-parcel selection remain limitations. Online business savings and peak memory were not measured. **Official test A is unknown.**

The strict objective is `abs(mean(pred)-mean(actual)) + 500×sum_provider(max(0,0.90-on_time_rate)) + 500×sum_provider(max(0,severe_late_rate-0.03))`. Severe lateness means actual minus promised hours exceeds 24. ME is absolute mean error, not MAE. [Official scoring implementation](src/tools/score.py).

## Method

```mermaid
flowchart LR
    A[Warehouse-entry information] --> B[Fit-only encoding: 19 inputs to 33 features]
    B --> C[LightGBM Q50 / Q90 / Q97]
    C --> D[Repair quantile crossing]
    D --> E[Base: max Q90, Q97 minus 24h]
    F[Independent mature calibration labels] --> G[Bounded provider residual offsets]
    E --> H[Apply offset and elapsed-time floor]
    G --> H
    H --> I[Standard CSV and exact replay]
```

- **Fit-only transformations:** categories, missing-value medians and 0.999 caps are learned only from fit rows; no absolute day indices or sample weighting.
- **Controlled model:** 200 rounds per quantile, 8 CPU threads, 31 leaves, minimum leaf 100, learning rate 0.05, max_bin 127, seed 42, at most 1M fit rows.
- **Joint promise:** `base = max(repaired_Q90, repaired_Q97 - 24)`.
- **Independent calibration:** provider residual shrinkage `k=1000`, minimum count 100, 6-hour margin, offsets bounded to `[0,48]` hours, minimum cohort age 21 days; unknown providers use a frozen global fallback.
- **Auditability:** check raw/role fingerprints, isolate fit keys from the entire calibration cohort and replay accepted model outputs. No final-cohort score tuning.

### Frozen temporal roles

Dates use the original CSV clock in 2026; final origin is **September 21, 00:00**.

| Role | Warehouse-entry condition | Available signing labels |
|---|---|---|
| Eligible fit pool | issue ≤ August 24, 00:00 | sign < September 7, 00:00 |
| Independent calibration | August 24, 00:00 < issue ≤ August 31, 00:00 | sign < September 21, 00:00 |

The 2,504,853 eligible fit rows yield a fixed 1M sample. The entire calibration cohort has 686,900 rows: 685,170 available and 1,730 unavailable labels. All fit/cohort keys are checked for zero overlap before sampling. Maturity changes both label availability and calendar composition; it does not prove unbiased tail calibration. [Method](docs/METHOD.md) · [Results and evidence](docs/RESULTS.md).

## Interface tour

The Streamlit workbench uses the accepted frozen model and calibrator; it never retrains. The interface is a local competition demonstration, not a publicly hosted service.

| Parcel lookup | Batch prediction |
|---|---|
| ![Parcel lookup](docs/images/parcel.png) | ![CSV batch inference](docs/images/batch.png) |

![Provider distribution and independent calibration offsets](docs/images/providers.png)

| View | What it shows |
|---|---|
| Overview | Development comparisons, acceptance scale and method overview |
| Parcel lookup | Base promise, applied offset, final hours and optional payment-based deadline |
| Batch prediction | Input validation, frozen inference and standard CSV/detail downloads; 10,000 rows / 20 MB |
| Provider analysis | Unlabeled test-prediction distributions, frozen offsets and separately labeled historical development risk |

No test accuracy or test on-time rate is fabricated from unlabeled predictions. Uploads reject future fields; unknown categories retain the frozen fallback. [UI guide](docs/UI_GUIDE.md).

## Quick start — Windows / PowerShell

Python **3.12** is required; the original interpreter was **3.12.16**. Run commands from the repository root.

```powershell
git clone https://github.com/Uuu-7/Risk-Aware-Delivery-Promise-Optimization-for-Global-Fulfillment.git
cd Risk-Aware-Delivery-Promise-Optimization-for-Global-Fulfillment
```

### 1. Launch the local UI

Frozen model artifacts are included in this repository. The setup script creates a separate `.venv-ui` using pinned dependencies.

```powershell
.\scripts\setup_ui.ps1
.\launch_ui.ps1
```

Open **http://127.0.0.1:8501** and keep the terminal running. Stop with `Ctrl+C`. Restoring raw data is optional for the main frozen-model UI; original test payment/issue times enable additional date lookup.

### 2. Verify accepted artifacts

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/requirements/requirements-p3.lock.txt
.\.venv\Scripts\python.exe scripts/delivery.py verify
```

This verifies the current transport manifest, every saved calibrated policy and 2,000 native test-input probes without requiring raw CSVs. The **original final acceptance** replayed all 685,170 calibration base predictions and all 911,415 model-plus-calibrator test predictions. The quick command is not another full calibration replay.

### 3. Restore the original CSVs

The original CSVs are included **losslessly compressed into ordered parts** in [data/raw/](data/raw/), because [GitHub blocks regular files larger than 100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). Each gzip part is at most 45 MiB. The restoration script uses only the Python standard library, checks every part and verifies the restored CSV SHA256 and byte count. Existing differing CSVs are never overwritten.

```powershell
py -3.12 scripts/restore_data.py
# Optional: decompress to a hash only, without writing another CSV.
py -3.12 scripts/restore_data.py --verify-only
```

Restored files: `data/train_202608_0920.csv` (5,267,074 rows) and `data/test_202609.csv` (911,415 rows), approximately **3.45 GB combined**. Reserve additional disk space for compressed parts, environments and reproduction outputs. Input fingerprints are in `data/raw/manifest.json` and the delivery manifest. The decompressed originals stay ignored by Git; the committed parts restore their exact bytes.

### 4. Full native replay, inference or from-scratch reproduction

```powershell
# All 911,415 accepted predictions, using the restored official test CSV.
.\.venv\Scripts\python.exe scripts/delivery.py verify --full

# Frozen inference: output must be a NEW path.
.\.venv\Scripts\python.exe scripts/delivery.py predict --input data/test_202609.csv --output reproduced/new_predictions.csv

# Longer task: rebuild roles/sample, train fixed quantiles and independently calibrate.
.\.venv\Scripts\python.exe scripts/delivery.py reproduce --output-dir reproduced/o5_refit
```

Reproduction checks original role fingerprints and records `bit_exact_prediction_match` in its summary. Bit-identical retraining across platforms/builds is not guaranteed; frozen-model replay is the primary exact check. The original full final execution took **242.313 seconds**, including training, calibration, prediction and acceptance, in its original environment; this is not a universal runtime or inference-latency claim.

## Repository map

```text
README.md / README.zh-CN.md   English default and Chinese guide
launch_ui.ps1                Local UI launcher
app.py / ui/ / .streamlit/    Streamlit app, styles, assets and configuration
src/                         Final pipeline and required transitive modules
scripts/                     Setup, inference, verification, refit and raw-data restoration
configs/requirements/        Pinned training/UI dependencies
configs/final_recipe.json    Fixed training and calibration recipe
artifacts/                   Manifest, accepted models, metadata, predictions and receipts
data/raw/                    Lossless original-data parts and restoration manifest
data/*_字段说明.md           Official field descriptions
docs/                        Method, results, reproducibility, AI record, evidence and screenshots
deliverables/                Final competition submission files
```

Virtual environments, Git internals, caches, secrets and decompressed multi-GB CSVs are not committed. Historical experiment launchers and test directories were removed from the final handoff; some modules retain historical names because the final implementation imports them. Historical receipts may refer to omitted process artifacts; use `scripts/delivery.py` for the supported final handoff.

## Final deliverables

| Material | Download / inspect |
|---|---|
| 10-page report, including work sheet on pages 1–2 | [Report PDF](deliverables/01_方案报告_HSE_F4.pdf) |
| AI collaboration record | [AI record PDF](deliverables/02_AI协作记录_HSE_F4.pdf) |
| Standard accepted result, exactly `pkg_no,pred_hours` | [Prediction CSV](deliverables/03_预测结果_HSE_F4.csv) |
| Standalone source + frozen-model package | [Code/model ZIP](deliverables/04_最终代码与模型_HSE_F4.zip) |
| Recorded demonstration | [Demo video](deliverables/05_演示视频_HSE_F4.mp4) |
| File integrity | [SHA256SUMS](deliverables/SHA256SUMS.txt) |

Accepted prediction SHA256: `fd3e5d957b4db8a9db44f1278556feca1c3fdd4cffbfe001214f20fb7e404a70`. The ZIP is a standalone handoff, not a recursive repository backup; raw data are restored from the repository's separate gzip parts. Repository upload is not a claim that the challenge portal submission has been completed.

## AI collaboration and sources

Only **OpenAI Codex** was used for AI collaboration. It assisted with code drafts/iterations, analysis, tests, debugging, UI and documentation. The participant ran long experiments locally, returned logs and made adoption decisions. The specific model sub-version and billed cost were not reliably retained; previously self-reported effort was approximately **25 hours**, not automatically increased for later packaging work. [AI collaboration details](docs/AI_COLLABORATION.md).

LightGBM, NumPy/pandas/SciPy, Streamlit and Altair retain their respective licenses. The challenge supplied the official data and scoring code; no external training data were used. The SHEIN mark is attributed in [asset notes](ui/assets/README.md). [Third-party notices](THIRD_PARTY_NOTICES.md). This is a competition project, not an official SHEIN product.
