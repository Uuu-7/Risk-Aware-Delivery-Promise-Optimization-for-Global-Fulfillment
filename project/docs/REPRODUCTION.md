# Reproduction and artifact handoff

Run all commands from the repository root with Python 3.12 and configs/requirements/requirements-p3.lock.txt. README provides exact commands.

| Entry | Inputs | Check / result |
|---|---|---|
| reproduce | Source checkout and official train/test CSVs | Rebuild role cohorts and seeded sample, compare role fingerprints, train fixed quantiles, independently calibrate and generate predictions |
| verify | Source checkout plus final artifact overlay | Check transport hashes, all saved calibrated policies and 2,000 native input probes |
| verify --full | Above plus official test CSV | Recompute all 911,415 predictions with frozen models and calibrator |
| predict | Source checkout plus artifact overlay and valid decision CSV | Frozen inference to a new path; no overwrite |
| UI | Source checkout plus artifact overlay, UI dependencies | Four local demonstration views; original test CSV optional for payment/issue dates |

The final recipe is configs/final_recipe.json and is duplicated in artifacts/delivery_manifest.json. The latter is the executable code/input/output transport contract; neither file is for parameter tuning. Existing evidence is never overwritten. Refit writes a separate summary including bit_exact_prediction_match. Different platforms or dependency builds may change refit bits; frozen replay is the primary exact check.

## Final local handoff

Frozen artifacts are present locally. The standalone `../deliverables/05_最终代码与模型_HSE_F4.zip` contains final source and frozen artifacts together. Extract it into an empty directory, install dependencies, and run verify. Official raw CSVs and environments are excluded from the ZIP. Final report, forms, AI record and standard result CSV are separate files in deliverables/.

Official raw files are not included. Supply data/train_202608_0920.csv and data/test_202609.csv with exact original bytes; input hashes are in the manifest. Source-only reproduction does not need the frozen-artifact overlay. Do not copy raw data from third-party sources.

## Historical verification records

Historical tests, experiment launchers and configurations were removed from the local final handoff; they remain in the development archive linked from README. Their past acceptance records do not imply those suites remain installed here. The 30 retained package files include transitive dependencies with historical names. The supported final entry point is scripts/delivery.py.

The transport manifest is regenerated for this final layout. Frozen model files, calibration policy and accepted predictions keep their original bytes; original historical receipts remain unchanged. Full source-locked historical replay requires the archived workspace. No training was repeated during cleanup.


GitHub源码分发说明：原始CSV、虚拟环境、冻结模型及完整预测不随仓库发布；从源码复现需提供官方CSV。精确重放和完整界面使用另附的独立成果包及其运输清单。
