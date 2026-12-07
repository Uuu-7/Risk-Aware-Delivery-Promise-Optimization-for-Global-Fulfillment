# Risk-Aware Delivery Promise Optimization for Global Fulfillment

**English** | [简体中文](README.zh-CN.md)

A fixed quantile-model and independent-calibration pipeline for SHEIN AI Challenge F4. Development mean strict A: **124.0984**; official test A is unknown.

## Repository and separate handoff

| Folder | Contents |
|---|---|
| [project/](project/) | Core source, fixed configuration, dependency locks, docs and compact results |
| Separate competition handoff | Final report, forms, prediction CSV and standalone code/model ZIP; not published in this source repository |

Dependency files are grouped under `project/configs/requirements/`. [Full project guide](project/README.md).

## Reproduce from source

Install Python 3.12 and enter project/. Provide the unmodified official CSVs in project/data/ before training:

```powershell
Set-Location project
.\.venv\Scripts\python.exe scripts/delivery.py verify
.\scripts\run_ui.ps1
```

Official raw CSVs, virtual environments, frozen weights and full prediction artifacts are excluded from GitHub. From-source reproduction requires the official training and test files with fingerprints checked by the manifest. For exact accepted-model verification or the full UI, use the separately supplied standalone code/model ZIP, which includes frozen artifacts; follow its own README. Do not mix manifests between separately packaged layouts. The root UI launcher is used after installing dependencies and restoring the accepted artifacts.

No training or model selection was repeated during organization. [Method, limitations and complete commands](project/README.md).
