"""Bounded development-only P3 v2 ablation; no frozen scoring/final prediction."""

import gc
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle, DATE_FEATURES, mature_fit
from .baseline_run import load_role, project_output, write_json
from .baselines import QuantileBaseline, features as baseline_features
from .contracts import ContractError, LABEL
from .evaluation import PROJECT_ROOT, evaluate
from .profiling import sha256
from .quantile_features import FeatureEncoder, raw_inputs
from .quantile_model import POLICIES, QUANTILES, lightgbm, promise, sample_fit
from .quantile_run import load_parcels

VARIANTS = (("no_dates_m0", 0), ("no_dates_m7", 7), ("no_dates_m14", 14))


def validate_plan(config, anchor):
    if (any(type(v["maturity_days"]) is not int for v in config["variants"]) or
            tuple((v["name"], v["maturity_days"]) for v in config["variants"]) != VARIANTS):
        raise ContractError("Experiment must contain exactly the prescribed 0/7/14-day variants")
    if config["training"] != anchor["config"]["training"] or config["features"] != anchor["config"]["features"]:
        raise ContractError("Controlled ablation must retain v1 training and feature-processing parameters")
    chunk = config["data"]["chunk_size"]
    if type(chunk) is not int or chunk <= 0:
        raise ContractError("Invalid ablation chunk_size")
    AblationBundle(config["training"], config["features"])


def cohort_info(frame):
    y = frame[LABEL].to_numpy(dtype=float)
    return {"rows": len(frame), "issue_min": str(frame.issue_time.min()), "issue_max": str(frame.issue_time.max()),
            "sign_max": str(frame.sign_time.max()),
            "mean_hours": float(y.mean()), "q90_hours": float(np.quantile(y, 0.9)),
            "q97_hours": float(np.quantile(y, 0.97)),
            "provider_counts": {str(k): int(v) for k, v in frame.lgs_company_nm.value_counts().items() if v}}


def fit_variant(fit, cut, variant, days, training, feature_params, output, window, control_dir=None):
    eligible = mature_fit(fit, cut, days)
    sampled = sample_fit(eligible, training["max_train_rows"], training["seed"])
    directory = output / "models" / window / variant
    directory.mkdir(parents=True)
    sampled.loc[:, ["pkg_no"]].to_csv(directory / "training_keys.csv", index=False)
    keys_hash = sha256(directory / "training_keys.csv")
    if control_dir is not None and keys_hash != sha256(control_dir / "training_keys.csv"):
        raise ContractError("No-date m0 sampled keys differ from v1 control")
    bundle = AblationBundle(training, feature_params, include_day_index=False).fit(raw_inputs(sampled), sampled[LABEL])
    if control_dir is not None:
        reference = FeatureEncoder.load(control_dir / "encoder.json")
        if bundle.encoder.categories != reference.categories or bundle.encoder.numeric != reference.numeric:
            raise ContractError("No-date m0 preprocessing differs from v1 beyond date removal")
        if bundle.encoder.feature_names != [c for c in reference.feature_names if c not in DATE_FEATURES]:
            raise ContractError("No-date m0 changed more than the prescribed feature columns")
    bundle.save(directory)
    info = {"variant": variant, "maturity_days": days, "fit_cut": str(cut),
            "mature_issue_cut": str(pd.Timestamp(cut) - pd.Timedelta(days=days)),
            "original_fit": cohort_info(fit), "eligible_after_maturity": cohort_info(eligible),
            "trained_sample": cohort_info(sampled), "training_keys_sha256": keys_hash,
            "same_sample_as_v1": control_dir is not None, "no_future_labels": True}
    write_json(directory / "training_manifest.json", info)
    return AblationBundle.load(directory), info


def make_row(window, role, variant, policy, metrics, diag=None, trained_rows=None):
    row = {"window": window, "purpose": "development", "role": role, "variant": variant, "policy": policy,
           **{k: metrics[k] for k in ("A", "B", "ME", "pen_ontime", "pen_severe", "mae")},
           "prediction_mean": metrics["prediction"]["mean_hours"], "actual_mean": metrics["actual_mean"],
           "rows": metrics["prediction"]["rows"], "trained_rows": trained_rows}
    if diag is not None:
        row.update({f"coverage_q{int(q*100)}": diag["quantiles"][str(q)]["empirical_coverage"] for q in QUANTILES})
        row["raw_crossing_rate"] = diag["raw_crossing_rows"] / diag["rows"]
    return row


def score_variant(bundle, data, output, window, role, variant, info):
    q, diag = bundle.predict(raw_inputs(data))
    y = data[LABEL].to_numpy(dtype=float)
    diag["quantiles"] = {str(alpha): {
        "empirical_coverage": float((y <= q[:, i]).mean()),
        "pinball_loss": float(np.maximum(alpha * (y - q[:, i]), (alpha - 1) * (y - q[:, i])).mean())}
        for i, alpha in enumerate(QUANTILES)}
    diag["training"] = info
    stem = f"{window}.{variant}.{role}"
    prediction = output / "predictions" / f"{stem}.quantiles.csv"
    pd.DataFrame({"pkg_no": data.pkg_no, "q50": q[:, 0], "q90": q[:, 1], "q97": q[:, 2]}).to_csv(prediction, index=False)
    diag["quantile_file_sha256"] = sha256(prediction)
    write_json(output / "metrics" / f"{stem}.diagnostics.json", diag)
    rows = []
    for policy in POLICIES:
        values = promise(q, policy)
        metrics, groups = evaluate(data, pd.DataFrame({"pkg_no": data.pkg_no, "pred_hours": values}))
        metrics["on_time_bad_providers"] = int((groups.on_time_rate < 0.90).sum())
        metrics["severe_bad_providers"] = int((groups.severe_rate > 0.03).sum())
        groups.to_csv(output / "metrics" / f"{stem}.{policy}.groups.csv", index=False)
        write_json(output / "metrics" / f"{stem}.{policy}.metrics.json", metrics)
        row = make_row(window, role, variant, policy, metrics, diag, bundle.fit_rows)
        row.update({k: metrics[k] for k in ("on_time_bad_providers", "severe_bad_providers")})
        rows.append(row)
    return rows


def cached_controls(source, window, role, expected, tracked):
    def read(name):
        path = source / name
        tracked[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
        return json.loads(path.read_text(encoding="utf-8"))
    diag = read(f"{window}.{role}.quantile_diagnostics.json")
    rows = []
    for variant, policy in (("B2", "B2_hierarchy"), ("v1_dates", "Q90"), ("v1_dates", "Q90_Q97")):
        metrics = read(f"{window}.{role}.{policy}.metrics.json")
        path = source / f"{window}.{role}.{policy}.groups.csv"
        tracked[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
        groups = pd.read_csv(path)
        if metrics["prediction"]["rows"] != expected["rows"] or int(groups["count"].sum()) != expected["rows"]:
            raise ContractError("Cached v1 control has different evaluation rows")
        if not np.isclose(metrics["actual_mean"], expected["label_summary"]["mean"]):
            raise ContractError("Cached control actual mean differs from P1")
        if not np.isclose(500 * (0.90 - groups.on_time_rate).clip(lower=0).sum(), metrics["pen_ontime"]) or not np.isclose(
                500 * (groups.severe_rate - 0.03).clip(lower=0).sum(), metrics["pen_severe"]):
            raise ContractError("Cached control penalty mismatch")
        if (not np.isclose(metrics["ME"], abs(metrics["prediction"]["mean_hours"] - metrics["actual_mean"])) or
                not np.isclose(metrics["B"], metrics["ME"] + metrics["pen_ontime"]) or
                not np.isclose(metrics["A"], metrics["B"] + metrics["pen_severe"])):
            raise ContractError("Cached control score identity mismatch")
        row = make_row(window, role, variant, policy, metrics, diag if variant == "v1_dates" else None,
                       diag["fit"]["trained_rows"] if variant == "v1_dates" else None)
        row.update(on_time_bad_providers=int((groups.on_time_rate < 0.90).sum()),
                   severe_bad_providers=int((groups.severe_rate > 0.03).sum()))
        rows.append(row)
    return rows


def reports(rows, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "experiment_metrics.csv", index=False)
    validation = frame[frame.role == "validation"]
    coverage = validation.groupby(["variant", "policy"]).window.agg(lambda x: tuple(sorted(x)))
    if coverage.nunique() != 1 or any(len(set(v)) != len(v) for v in coverage):
        raise ContractError("Ablation candidates do not share the same development windows")
    metrics = ["A", "B", "ME", "pen_ontime", "pen_severe", "mae", "coverage_q50", "coverage_q90", "coverage_q97",
               "raw_crossing_rate", "on_time_bad_providers", "severe_bad_providers", "trained_rows"]
    ranking = validation.groupby(["variant", "policy"])[metrics].mean().reset_index().sort_values(
        ["A", "B", "variant", "policy"], kind="stable").reset_index(drop=True)
    ranking.to_csv(output / "development_ranking.csv", index=False)
    pairs = (("v1_dates", "no_dates_m0"), ("no_dates_m0", "no_dates_m7"), ("no_dates_m0", "no_dates_m14"))
    comparisons = []
    for window in validation.window.unique():
        for policy in POLICIES:
            cohort = validation[(validation.window == window) & (validation.policy == policy)].set_index("variant")
            for before, after in pairs:
                comparisons.append({"window": window, "policy": policy, "before": before, "after": after,
                    **{f"delta_{k}": float(cohort.loc[after, k] - cohort.loc[before, k]) for k in (
                        "A", "ME", "pen_ontime", "pen_severe", "coverage_q90", "coverage_q97", "raw_crossing_rate", "trained_rows")}})
    pd.DataFrame(comparisons).to_csv(output / "paired_deltas.csv", index=False)
    return ranking


def run_ablation(config_path, smoke=False):
    started = time.monotonic()
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    lightgbm()
    d = config["data"]
    source_path = project_output(d["v1_summary"])
    anchor = json.loads(source_path.read_text(encoding="utf-8"))
    if anchor["state"] != "complete" or anchor["smoke_only"]:
        raise ContractError("Need a completed full v1 control experiment")
    validate_plan(config, anchor)
    training = dict(config["training"])
    if smoke:
        count = config["smoke"]["sample_rows"]
        if type(count) is not int or count < 20:
            raise ContractError("Ablation smoke needs at least 20 source rows")
        training.update(num_boost_round=config["smoke"]["num_boost_round"], max_train_rows=config["smoke"]["max_train_rows"],
                        num_threads=2, min_data_in_leaf=10, num_leaves=7)
    output = project_output(config["smoke" if smoke else "run"]["output_dir"])
    if output.exists():
        raise ContractError("Ablation output exists; use a fresh output_dir")
    tracked = {str(source_path.relative_to(PROJECT_ROOT)): sha256(source_path)}
    if smoke:
        if "baseline" in anchor["config"]:
            baseline_params = anchor["config"]["baseline"]
        else:
            p2_path = project_output(anchor["config"]["data"]["p2_summary"])
            if sha256(p2_path) != anchor["p2_summary_sha256"]:
                raise ContractError("P2 smoke baseline anchor changed")
            baseline_params = json.loads(p2_path.read_text(encoding="utf-8"))["config"]["baseline"]
            tracked[str(p2_path.relative_to(PROJECT_ROOT))] = sha256(p2_path)
    input_path = (PROJECT_ROOT / d["train"]).resolve()
    source_hash = None
    p1 = None
    if not smoke:
        p1_path = project_output(d["split_manifest"])
        tracked[str(p1_path.relative_to(PROJECT_ROOT))] = sha256(p1_path)
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        if p1["state"] != "complete" or sha256(p1_path) != anchor["p1_manifest_sha256"]:
            raise ContractError("P1 control mismatch")
        if any(sha256(PROJECT_ROOT / "src/f4_eta" / n) != v for n, v in anchor["code_sha256"].items()):
            raise ContractError("v1 implementation changed; cached control is no longer equivalent")
        print("[Ablation] Checking original training input SHA256", flush=True)
        source_hash = sha256(input_path)
        if source_hash != anchor["input_sha256"]["train"] or source_hash != p1["inputs"]["train"]["sha256"]:
            raise ContractError("Ablation training input differs from v1/P1")
        dev = [s for s in p1["windows"] if s["purpose"] == "development"]
        if len(dev) != 2 or {s["name"] for s in dev} != {"rolling_1", "rolling_2"}:
            raise ContractError("Controlled ablation requires the original two development windows")
    output.mkdir(parents=True)
    (output / "metrics").mkdir()
    (output / "predictions").mkdir()
    write_json(output / "status.json", {"state": "running", "smoke_only": smoke})
    try:
        frame = load_parcels(input_path, "train", d["chunk_size"], config["smoke"]["sample_rows"] if smoke else None)
        rows, manifests = [], []
        if smoke:
            n = len(frame)
            if n < 20:
                raise ContractError("Too few smoke rows")
            a, b = int(n * 0.6), int(n * 0.8)
            fit = frame.iloc[:a].reset_index(drop=True)
            cut = max(fit.sign_time.max(), fit.issue_time.max()) + pd.Timedelta(days=15)
            plans = [("smoke", fit, cut, {"calibration": frame.iloc[a:b].reset_index(drop=True),
                                         "validation": frame.iloc[b:].reset_index(drop=True)})]
        else:
            plans = [(s["name"], s, s["fit_cut"], None) for s in dev]
        for window, fit_or_stat, cut, roles in plans:
            fit = fit_or_stat if smoke else load_role(frame, fit_or_stat, "fit")
            if not smoke:
                roles = {r: load_role(frame, fit_or_stat, r) for r in ("calibration", "validation")}
            control_dir = None
            if smoke:
                control_dir = output / "models" / window / "v1_dates"
                sampled = sample_fit(fit, training["max_train_rows"], training["seed"])
                control_dir.mkdir(parents=True)
                sampled[["pkg_no"]].to_csv(control_dir / "training_keys.csv", index=False)
                bundle = AblationBundle(training, config["features"], include_day_index=True).fit(raw_inputs(sampled), sampled[LABEL])
                bundle.save(control_dir)
                info = {"smoke_only": True, "trained_rows": len(sampled)}
                for role, data in roles.items():
                    rows += score_variant(bundle, data, output, window, role, "v1_dates", info)
                    baseline = QuantileBaseline("B2_hierarchy", **baseline_params)
                    baseline.fit(baseline_features(fit), fit[LABEL])
                    values, _ = baseline.predict(baseline_features(data))
                    metrics, groups = evaluate(data, pd.DataFrame({"pkg_no": data.pkg_no, "pred_hours": values}))
                    row = make_row(window, role, "B2", "B2_hierarchy", metrics)
                    row.update(on_time_bad_providers=int((groups.on_time_rate < .9).sum()), severe_bad_providers=int((groups.severe_rate > .03).sum()))
                    rows.append(row)
                del bundle, baseline, sampled
            else:
                control_dir = source_path.parent / "models" / window
                meta_path = control_dir / "model.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta["training"] != training or meta["feature_params"] != config["features"] or meta["lightgbm_version"] != lightgbm().__version__:
                    raise ContractError("v1 control model settings/version differ")
                for path in (meta_path, control_dir / "training_keys.csv", *(control_dir / n for n in meta["files"])):
                    tracked[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
                train_manifest_path = control_dir / "training_manifest.json"
                train_meta = json.loads(train_manifest_path.read_text(encoding="utf-8"))
                tracked[str(train_manifest_path.relative_to(PROJECT_ROOT))] = sha256(train_manifest_path)
                if train_meta["trained_rows"] != meta["fit_rows"] or sha256(control_dir / "training_keys.csv") != train_meta["training_keys_sha256"]:
                    raise ContractError("v1 control training key manifest mismatch")
                if any(sha256(control_dir / n) != v for n, v in meta["files"].items()):
                    raise ContractError("v1 control model artifact changed")
                for role in roles:
                    rows += cached_controls(source_path.parent, window, role, fit_or_stat["roles"][role], tracked)
            for variant, days in VARIANTS:
                print(f"[Ablation] {window}: {variant}, maturity={days} days", flush=True)
                bundle, info = fit_variant(fit, cut, variant, days, training, config["features"], output, window,
                                           control_dir if days == 0 else None)
                manifests.append({"window": window, **info})
                for role, data in roles.items():
                    rows += score_variant(bundle, data, output, window, role, variant, info)
                del bundle
                gc.collect()
            del fit, roles, data
            gc.collect()
        ranking = reports(rows, output)
        if not smoke and sha256(input_path) != source_hash:
            raise ContractError("Training input changed during ablation")
        if any(sha256(PROJECT_ROOT / name) != value for name, value in tracked.items()):
            raise ContractError("A cached control/reference artifact changed")
        best = ranking.iloc[0]
        baseline_a = float(ranking.loc[ranking.variant == "B2", "A"].iloc[0])
        result = {"state": "smoke_complete" if smoke else "complete", "smoke_only": smoke,
                  "config": config, "effective_training": training, "cohorts": manifests,
                  "best_development_candidate": {"variant": str(best.variant), "policy": str(best.policy), "A": float(best.A)},
                  "baseline_mean_A": baseline_a, "improves_baseline_mean_A": bool(best.A < baseline_a),
                  "frozen_evaluated": False, "test_predictions_generated": False, "final_model_retrained": False,
                  "selection_scope": "development exploration only; no production-model replacement",
                  "input_sha256": source_hash, "reference_sha256": tracked,
                  "elapsed_seconds": time.monotonic() - started,
                  "software": {"lightgbm": lightgbm().__version__, "numpy": np.__version__, "pandas": pd.__version__},
                  "code_sha256": {n: sha256(PROJECT_ROOT / "src/f4_eta" / n) for n in (
                      "ablation_model.py", "ablation_run.py", "quantile_features.py", "quantile_model.py", "quantile_run.py",
                      "baseline_run.py", "baselines.py", "temporal.py", "data.py", "evaluation.py")}}
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"state": result["state"], "smoke_only": smoke,
                    "frozen_evaluated": False, "best_development_candidate": result["best_development_candidate"]})
        return result
    except Exception as exc:
        write_json(output / "status.json", {"state": "failed", "smoke_only": smoke, "error": str(exc)})
        raise
