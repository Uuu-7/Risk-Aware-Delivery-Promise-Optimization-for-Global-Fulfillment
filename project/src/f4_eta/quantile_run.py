"""P3 time replay, B2 comparison, development-only selection and inference."""

import gc
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .baseline_run import load_role, project_output, write_json
from .baselines import QuantileBaseline, features as baseline_features
from .contracts import ContractError, LABEL
from .data import iter_batches
from .evaluation import PROJECT_ROOT, evaluate, read_prediction, validate_prediction
from .profiling import sha256
from .quantile_features import CAT_COLUMNS, NUM_COLUMNS, RAW_COLUMNS, raw_inputs
from .quantile_model import POLICIES, QUANTILES, QuantileBundle, lightgbm, promise, sample_fit
from .temporal import parse_time

CANDIDATES = ("B2_hierarchy", *POLICIES)


def load_parcels(path, kind, chunk_size, limit=None):
    columns = ("pkg_no", *RAW_COLUMNS, "sign_time", LABEL) if kind == "train" else ("pkg_no", *RAW_COLUMNS)
    parts = []
    for batch in iter_batches(path, kind, columns=columns, chunk_size=chunk_size, limit=limit):
        for c in CAT_COLUMNS:
            batch[c] = pd.Categorical(batch[c])
        for c in NUM_COLUMNS:
            batch[c] = pd.to_numeric(batch[c], errors="coerce").astype("float32")
        for c in ("pay_time", "issue_time") + (("sign_time",) if kind == "train" else ()):
            batch[c] = parse_time(batch[c])
        if kind == "train":
            batch[LABEL] = pd.to_numeric(batch[LABEL], errors="coerce").astype(float)
        parts.append(batch)
    if not parts:
        raise ContractError("No parcel data")
    # Compress per-batch strings before concatenation. Categories here are storage
    # only; model encoding later learns observed values from eligible fit rows.
    data = {c: pd.api.types.union_categoricals([b[c].array for b in parts], sort_categories=True)
            if c in CAT_COLUMNS else pd.concat([b[c] for b in parts], ignore_index=True) for c in columns}
    frame = pd.DataFrame(data)
    if frame[["pay_time", "issue_time"]].isna().any().any():
        raise ContractError("Required decision times are invalid")
    if kind == "train":
        y = frame[LABEL].to_numpy(dtype=float)
        if frame.sign_time.isna().any() or not (np.isfinite(y) & (y > 0) & (y < 2160)).all():
            raise ContractError("P3 training label/sign contract failed")
    return frame


def select_candidate(rows):
    data = pd.DataFrame([r for r in rows if r["purpose"] == "development" and r["role"] == "validation"])
    if data.empty or set(data.candidate) != set(CANDIDATES):
        raise ContractError("Need B2 and both quantile policies on all development windows")
    coverage = data.groupby("candidate").window.agg(lambda x: tuple(sorted(x)))
    if coverage.nunique() != 1 or any(len(set(x)) != len(x) for x in coverage):
        raise ContractError("Unequal/duplicate P3 development window coverage")
    if not np.isfinite(data[["A", "B"]].to_numpy()).all():
        raise ContractError("Nonfinite development scores")
    ranking = data.groupby("candidate")[["A", "B", "ME", "pen_ontime", "pen_severe"]].mean().reset_index()
    ranking = ranking.sort_values(["A", "B", "candidate"], kind="stable").reset_index(drop=True)
    return ranking.iloc[0].candidate, ranking


def record(frame, values, output, stem, extra=None):
    pred = pd.DataFrame({"pkg_no": frame.pkg_no, "pred_hours": values})
    metrics, groups = evaluate(frame, pred)
    metrics["prediction_quantiles"] = {str(q): float(np.quantile(values, q)) for q in (0.01, 0.5, 0.9, 0.97, 0.99)}
    metrics.update(extra or {})
    pred.to_csv(output / f"{stem}.pred.csv", index=False)
    groups.to_csv(output / f"{stem}.groups.csv", index=False)
    write_json(output / f"{stem}.metrics.json", metrics)
    return metrics


def fit_bundle(fit, training, feature_params, directory):
    sampled = sample_fit(fit, training["max_train_rows"], training["seed"])
    directory.mkdir(parents=True, exist_ok=True)
    sampled.loc[:, ["pkg_no"]].to_csv(directory / "training_keys.csv", index=False)
    model = QuantileBundle(training, feature_params).fit(raw_inputs(sampled), sampled[LABEL])
    model.save(directory)
    info = {"eligible_fit_rows": len(fit), "trained_rows": len(sampled), "seed": training["seed"],
            "sampling": "uniform_without_replacement_within_eligible_fit_only",
            "training_keys_sha256": sha256(directory / "training_keys.csv"),
            "provider_counts": {str(k): int(v) for k, v in sampled.lgs_company_nm.value_counts().items()}}
    write_json(directory / "training_manifest.json", info)
    return QuantileBundle.load(directory), info


def score_quantiles(model, role_frame, output, stem, policies, fit_info):
    q, diagnostics = model.predict(raw_inputs(role_frame))
    y = role_frame[LABEL].to_numpy(dtype=float)
    diagnostics["fit"] = fit_info
    diagnostics["quantiles"] = {
        str(alpha): {"pinball_loss": float(np.maximum(alpha * (y - q[:, i]), (alpha - 1) * (y - q[:, i])).mean()),
                     "empirical_coverage": float((y <= q[:, i]).mean())}
        for i, alpha in enumerate(QUANTILES)}
    pd.DataFrame({"pkg_no": role_frame.pkg_no, "q50": q[:, 0], "q90": q[:, 1], "q97": q[:, 2]}).to_csv(
        output / f"{stem}.quantiles.csv", index=False)
    write_json(output / f"{stem}.quantile_diagnostics.json", diagnostics)
    return {policy: record(role_frame, promise(q, policy), output, f"{stem}.{policy}",
                           {"fit": fit_info, "raw_crossing_rows": diagnostics["raw_crossing_rows"]}) for policy in policies}


def metric_row(window, purpose, role, candidate, metrics):
    return {"window": window, "purpose": purpose, "role": role, "candidate": candidate,
            **{k: metrics[k] for k in ("A", "B", "ME", "pen_ontime", "pen_severe", "mae")}}


def run_quantiles(config_path, smoke=False):
    started = time.monotonic()
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    lightgbm()  # Fail before any long input read if dependencies are missing.
    d, training = config["data"], dict(config["training"])
    chunk = d["chunk_size"]
    if type(chunk) is not int or chunk <= 0:
        raise ContractError("Invalid P3 chunk_size")
    if smoke:
        if type(config["smoke"]["sample_rows"]) is not int or config["smoke"]["sample_rows"] < 20:
            raise ContractError("P3 smoke sample_rows must be >=20")
        training.update(num_boost_round=config["smoke"]["num_boost_round"],
                        max_train_rows=config["smoke"]["max_train_rows"], num_threads=2,
                        min_data_in_leaf=10, num_leaves=7)
    QuantileBundle(training, config["features"])
    output = project_output(config["smoke" if smoke else "run"]["output_dir"])
    submission = output / "test_sample_pred.csv" if smoke else project_output(config["run"]["submission"])
    if output.exists() or submission.exists():
        raise ContractError("P3 outputs already exist; configure fresh output_dir and submission paths")
    p2_path = PROJECT_ROOT / d["p2_summary"]
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    if p2["state"] != "complete" or p2["smoke_only"]:
        raise ContractError("A complete full P2 run is required as the baseline anchor")
    baseline_params = p2["config"]["baseline"]
    p2_metrics = pd.read_csv(p2_path.parent / "experiment_metrics.csv") if not smoke else None
    train_path, test_path = [(PROJECT_ROOT / d[k]).resolve() for k in ("train", "test")]
    input_hashes = {}
    p1, p1_hash = None, None
    p2_hash = sha256(p2_path)
    if not smoke:
        p1_path = PROJECT_ROOT / d["split_manifest"]
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        p1_hash = sha256(p1_path)
        if p1["state"] != "complete" or p1_hash != p2["p1_manifest_sha256"]:
            raise ContractError("P1 is incomplete or differs from P2")
        for kind, path in (("train", train_path), ("test", test_path)):
            print(f"[P3] Checking {kind} input SHA256", flush=True)
            input_hashes[kind] = sha256(path)
            if input_hashes[kind] != p1["inputs"][kind]["sha256"] or input_hashes[kind] != p2["input_sha256"][kind]:
                raise ContractError(f"P3 {kind} differs from P1/P2")
        dev = [s for s in p1["windows"] if s["purpose"] == "development"]
        frozen = [s for s in p1["windows"] if s["purpose"] == "frozen_acceptance"]
        if not dev or len(frozen) != 1:
            raise ContractError("Need development and exactly one frozen window")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"state": "running", "smoke_only": smoke})
    try:
        print("[P3] Loading compressed decision-time inputs and audit metadata", flush=True)
        frame = load_parcels(train_path, "train", chunk, config["smoke"]["sample_rows"] if smoke else None)
        if smoke:
            n = len(frame)
            if n < 20:
                raise ContractError("P3 smoke source has fewer than 20 rows")
            a, b = int(n * 0.6), int(n * 0.8)
            plans = [("smoke", frame.iloc[:a].reset_index(drop=True),
                      {"calibration": frame.iloc[a:b].reset_index(drop=True), "validation": frame.iloc[b:].reset_index(drop=True)})]
        else:
            plans = [(s["name"], s, None) for s in dev]
        rows = []
        for name, fit_or_stat, roles in plans:
            fit = fit_or_stat if smoke else load_role(frame, fit_or_stat, "fit")
            if not smoke:
                roles = {r: load_role(frame, fit_or_stat, r) for r in ("calibration", "validation")}
            print(f"[P3] Development window: {name}", flush=True)
            baseline = QuantileBaseline("B2_hierarchy", **baseline_params).fit(baseline_features(fit), fit[LABEL])
            baseline.save(output / "models" / f"{name}.B2.json")
            bundle, fit_info = fit_bundle(fit, training, config["features"], output / "models" / name)
            for role, data in roles.items():
                values, fallback = baseline.predict(baseline_features(data))
                metrics = record(data, values, output, f"{name}.{role}.B2_hierarchy",
                                 {"fallback_counts": {k: int(v) for k, v in fallback.items()}, "fit_rows": len(fit)})
                if not smoke:
                    anchor = p2_metrics[(p2_metrics.window == name) & (p2_metrics.role == role) &
                                        (p2_metrics.candidate == "B2_hierarchy")]
                    if len(anchor) != 1 or not all(np.isclose(metrics[k], anchor.iloc[0][k], atol=1e-8, rtol=0)
                                                   for k in ("A", "B", "ME")):
                        raise ContractError("Recomputed B2 does not match P2 on the same window/role")
                rows.append(metric_row(name, "development", role, "B2_hierarchy", metrics))
                scored = score_quantiles(bundle, data, output, f"{name}.{role}", POLICIES, fit_info)
                rows += [metric_row(name, "development", role, policy, metrics) for policy, metrics in scored.items()]
            del fit, roles, data, bundle, baseline
            gc.collect()
        selected, ranking = select_candidate(rows)
        ranking.to_csv(output / "development_ranking.csv", index=False)
        selection = {"candidate": selected, "criterion": "development mean validation A; ties by B then candidate",
                     "frozen_used_for_selection": False, "calibration_used_for_selection": False,
                     "smoke_only": smoke, "baseline_retained_if_better": True}
        write_json(output / "selection.json", selection)
        if not smoke:
            stat = frozen[0]
            fit = load_role(frame, stat, "fit")
            roles = {r: load_role(frame, stat, r) for r in ("calibration", "validation")}
            print(f"[P3] Frozen acceptance: {selected} only", flush=True)
            if selected == "B2_hierarchy":
                baseline = QuantileBaseline(selected, **baseline_params).fit(baseline_features(fit), fit[LABEL])
                baseline.save(output / "models/frozen.B2.json")
                for role, data in roles.items():
                    values, _ = baseline.predict(baseline_features(data))
                    metrics = record(data, values, output, f"{stat['name']}.{role}.{selected}")
                    rows.append(metric_row(stat["name"], "frozen_acceptance", role, selected, metrics))
                del baseline
            else:
                bundle, fit_info = fit_bundle(fit, training, config["features"], output / "models/frozen")
                for role, data in roles.items():
                    metrics = score_quantiles(bundle, data, output, f"{stat['name']}.{role}", [selected], fit_info)[selected]
                    rows.append(metric_row(stat["name"], "frozen_acceptance", role, selected, metrics))
                del bundle
            del fit, roles, data
            gc.collect()
        pd.DataFrame(rows).to_csv(output / "experiment_metrics.csv", index=False)
        print(f"[P3] Final fit: {selected}", flush=True)
        if selected == "B2_hierarchy":
            baseline = QuantileBaseline(selected, **baseline_params).fit(baseline_features(frame), frame[LABEL])
            model_path = output / "models/final.B2.json"
            baseline.save(model_path)
            baseline = QuantileBaseline.load(model_path)
            final_info = {"eligible_fit_rows": len(frame), "trained_rows": len(frame), "model_type": "baseline"}
        else:
            model_path = output / "models/final/model.json"
            bundle, final_info = fit_bundle(frame, training, config["features"], model_path.parent)
            final_info["model_type"] = "quantile"
        eligible_rows = len(frame)
        del frame
        gc.collect()
        submission.parent.mkdir(parents=True, exist_ok=True)
        first, test_rows, crossing = True, 0, 0
        unknown = {c: 0 for c in CAT_COLUMNS}
        fallback_totals = {}
        # Test loading is streamed; no full 19-column test matrix is retained.
        for batch in iter_batches(test_path, "test", columns=("pkg_no", *RAW_COLUMNS), chunk_size=chunk,
                                  limit=config["smoke"]["sample_rows"] if smoke else None):
            if selected == "B2_hierarchy":
                values, fallback = baseline.predict(baseline_features(batch))
                for k, v in fallback.items():
                    fallback_totals[k] = fallback_totals.get(k, 0) + int(v)
            else:
                q, diag = bundle.predict(raw_inputs(batch))
                values = promise(q, selected)
                crossing += diag["raw_crossing_rows"]
                for c, count in diag["unknown_category_counts"].items():
                    unknown[c] += count
            pd.DataFrame({"pkg_no": batch.pkg_no, "pred_hours": values}).to_csv(
                submission, index=False, mode="w" if first else "a", header=first)
            first = False
            test_rows += len(batch)
            print(f"[P3] Predicted {test_rows:,} test parcels", flush=True)
        reference = pd.read_csv(test_path, usecols=["pkg_no"], dtype="string", keep_default_na=False,
                                nrows=config["smoke"]["sample_rows"] if smoke else None).pkg_no
        check = validate_prediction(read_prediction(submission), reference)
        if not smoke and (sha256(p1_path) != p1_hash or any(
            sha256(path) != input_hashes[k] for k, path in (("train", train_path), ("test", test_path)))):
            raise ContractError("P1 or raw input changed during P3")
        if sha256(p2_path) != p2_hash:
            raise ContractError("P2 anchor changed during P3")
        result = {"state": "smoke_complete" if smoke else "complete", "smoke_only": smoke,
                  "warning": "Artificial head-sample split; not a performance result" if smoke else
                  "No residual calibration; sampled quantile training does not guarantee per-provider coverage",
                  "config": config, "effective_training": training, "selected": selection,
                  "eligible_train_rows": eligible_rows, "final_fit": final_info,
                  "submission": str(submission), "submission_check": check,
                  "submission_sha256": sha256(submission), "final_model_manifest": str(model_path),
                  "final_model_sha256": sha256(model_path), "raw_crossing_test_rows": crossing if selected != "B2_hierarchy" else None,
                  "test_unknown_category_counts": unknown if selected != "B2_hierarchy" else None,
                  "test_fallback_counts": fallback_totals if selected == "B2_hierarchy" else None,
                  "input_sha256": input_hashes, "p1_manifest_sha256": p1_hash, "p2_summary_sha256": p2_hash,
                  "software": {"numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lightgbm().__version__},
                  "elapsed_seconds": time.monotonic() - started,
                  "code_sha256": {n: sha256(PROJECT_ROOT / "src/f4_eta" / n) for n in (
                      "quantile_features.py", "quantile_model.py", "quantile_run.py", "baseline_run.py",
                      "baselines.py", "evaluation.py", "temporal.py", "data.py")}}
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"state": result["state"], "selected": selected,
                    "test_rows": test_rows, "submission_sha256": result["submission_sha256"]})
        return result
    except Exception as exc:
        write_json(output / "status.json", {"state": "failed", "error": str(exc), "smoke_only": smoke})
        raise
