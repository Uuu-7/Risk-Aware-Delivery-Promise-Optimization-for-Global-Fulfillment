"""P2 replay, development-only selection, frozen acceptance and final inference."""

import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .baselines import CANDIDATES, INPUTS, QuantileBaseline, features
from .contracts import BASE_COLUMNS, ContractError, LABEL
from .data import iter_batches
from .evaluation import PROJECT_ROOT, evaluate, read_prediction, validate_prediction
from .profiling import sha256
from .temporal import Window, parse_time

TRAIN_INPUTS = ("pkg_no", *INPUTS, "issue_time", "sign_time", LABEL)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def project_output(value):
    path = (PROJECT_ROOT / value).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or path == PROJECT_ROOT:
        raise ContractError("P2 output must be a project subdirectory/file")
    return path


def load_training(path, chunk_size, limit=None):
    parts = []
    for batch in iter_batches(path, "train", columns=TRAIN_INPUTS, chunk_size=chunk_size, limit=limit):
        batch[LABEL] = pd.to_numeric(batch[LABEL], errors="coerce")
        for c in ("issue_time", "sign_time"):
            batch[c] = parse_time(batch[c])
        parts.append(batch)
    if not parts:
        raise ContractError("Empty training data")
    frame = pd.concat(parts, ignore_index=True)
    del parts
    y = frame[LABEL].to_numpy(dtype=float)
    if not (np.isfinite(y) & (y > 0) & (y < 2160)).all() or frame[["issue_time", "sign_time"]].isna().any().any():
        raise ContractError("Training label/time contract failed")
    for c in INPUTS:
        frame[c] = frame[c].astype("category")
    return frame


def load_role(frame, stat, role):
    info = stat["roles"][role]
    path = project_output(info["path"])
    if sha256(path) != info["sha256"]:
        raise ContractError(f"P1 split hash mismatch: {path}")
    manifest = pd.read_csv(path, dtype={"row_id": "int64", "pkg_no": "string"}, keep_default_na=False)
    if tuple(manifest.columns) != ("row_id", "pkg_no"):
        raise ContractError("Invalid P1 split columns")
    ids = manifest.row_id.to_numpy()
    if len(ids) != info["rows"] or not len(ids) or ids[0] < 0 or ids[-1] >= len(frame) or (np.diff(ids) <= 0).any():
        raise ContractError("Invalid P1 split row IDs/count")
    selected = frame.iloc[ids].reset_index(drop=True)
    if not np.array_equal(selected.pkg_no.to_numpy(), manifest.pkg_no.to_numpy()):
        raise ContractError("P1 split key does not match source row")
    window = Window.from_config(stat)
    expected = window.masks(frame.issue_time, frame.sign_time)[role].to_numpy(dtype=bool)
    if not expected[ids].all() or int(expected.sum()) != len(ids):
        raise ContractError("P1 temporal eligibility/completeness failed")
    return selected


def score_model(model, frame, output, stem):
    values, fallback = model.predict(features(frame))
    pred = pd.DataFrame({"pkg_no": frame.pkg_no, "pred_hours": values})
    metrics, groups = evaluate(frame, pred)
    metrics["fallback_counts"] = {k: int(v) for k, v in fallback.items()}
    metrics["prediction_quantiles"] = {str(q): float(np.quantile(values, q)) for q in (0.01, 0.5, 0.9, 0.97, 0.99)}
    pred.to_csv(output / f"{stem}.pred.csv", index=False)
    groups.to_csv(output / f"{stem}.groups.csv", index=False)
    write_json(output / f"{stem}.metrics.json", metrics)
    return metrics


def select_development(rows):
    eligible = [r for r in rows if r["purpose"] == "development" and r["role"] == "validation"]
    table = pd.DataFrame(eligible)
    if table.empty or set(table.candidate) != set(CANDIDATES):
        raise ContractError("Development scores must cover all baseline candidates")
    coverage = table.groupby("candidate").window.agg(lambda x: tuple(sorted(x)))
    if coverage.nunique() != 1 or any(len(set(x)) != len(x) for x in coverage):
        raise ContractError("Candidates must share the same unique development windows")
    ranking = table.groupby("candidate")[["A", "B", "ME", "pen_ontime", "pen_severe"]].mean().reset_index()
    ranking = ranking.sort_values(["A", "B", "candidate"], kind="stable").reset_index(drop=True)
    return ranking.iloc[0].candidate, ranking


def fit_and_score(frame, fit_ids, roles, candidate, params, output, prefix):
    fit = frame.iloc[fit_ids] if fit_ids is not None else frame
    model = QuantileBaseline(candidate, **params).fit(features(fit), fit[LABEL])
    model_path = output / "models" / f"{prefix}.{candidate}.json"
    model.save(model_path)
    # Use the saved artifact for scoring, so JSON round-trip is exercised.
    model = QuantileBaseline.load(model_path)
    return {role: score_model(model, data, output, f"{prefix}.{candidate}.{role}") for role, data in roles.items()}


def run_baselines(config_path, smoke=False):
    started = time.monotonic()
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    d, params = config["data"], config["baseline"]
    chunk = d["chunk_size"]
    if type(chunk) is not int or chunk <= 0:
        raise ContractError("chunk_size must be a positive integer")
    for candidate in CANDIDATES:
        QuantileBaseline(candidate, **params)
    output = project_output(config["smoke" if smoke else "run"]["output_dir"])
    submission = output / "test_sample_pred.csv" if smoke else project_output(config["run"]["submission"])
    if output.exists() or submission.exists():
        raise ContractError("P2 output already exists; choose a fresh output_dir and submission path in config")
    train_path, test_path = [(PROJECT_ROOT / d[k]).resolve() for k in ("train", "test")]
    p1 = None
    p1_hash = None
    fingerprints = {}
    if not smoke:
        p1_path = PROJECT_ROOT / d["split_manifest"]
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        p1_hash = sha256(p1_path)
        if p1["state"] != "complete":
            raise ContractError("P1 must be complete before full P2")
        for kind, path in (("train", train_path), ("test", test_path)):
            print(f"[P2] Checking {kind} input fingerprint", flush=True)
            fingerprints[kind] = sha256(path)
            if fingerprints[kind] != p1["inputs"][kind]["sha256"]:
                raise ContractError(f"{kind} differs from audited P1 input")
        windows = p1["windows"]
        frozen = [s for s in windows if s["purpose"] == "frozen_acceptance"]
        if len(frozen) != 1 or not any(s["purpose"] == "development" for s in windows):
            raise ContractError("Need development windows and exactly one frozen window")
    else:
        count = config["smoke"]["sample_rows"]
        if type(count) is not int or count < 10:
            raise ContractError("Smoke sample_rows must be an integer >= 10")
    output.mkdir(parents=True)
    write_json(output / "status.json", {"state": "running", "smoke": smoke})
    try:
        print("[P2] Reading narrow training columns", flush=True)
        frame = load_training(train_path, chunk, config["smoke"]["sample_rows"] if smoke else None)
        rows = []
        if smoke:
            n = len(frame)
            if n < 10:
                raise ContractError("Not enough real rows for smoke workflow")
            a, b = int(n * 0.6), int(n * 0.8)
            plans = [("smoke", "development", frame.iloc[:a],
                      {"calibration": frame.iloc[a:b].reset_index(drop=True), "validation": frame.iloc[b:].reset_index(drop=True)})]
        else:
            plans = [(s["name"], s["purpose"], s, None) for s in windows if s["purpose"] == "development"]
        for name, purpose, fit_or_stat, roles in plans:
            if not smoke:
                fit = load_role(frame, fit_or_stat, "fit")
                roles = {r: load_role(frame, fit_or_stat, r) for r in ("calibration", "validation")}
            else:
                fit = fit_or_stat
            for candidate in CANDIDATES:
                print(f"[P2] {name}: fitting/scoring {candidate}", flush=True)
                metrics = fit_and_score(fit, None, roles, candidate, params, output, name)
                for role, result in metrics.items():
                    rows.append({"window": name, "purpose": purpose, "role": role, "candidate": candidate,
                                 **{k: result[k] for k in ("A", "B", "ME", "pen_ontime", "pen_severe", "mae")}})
            del fit, roles
        selected, ranking = select_development(rows)
        ranking.to_csv(output / "development_ranking.csv", index=False)
        # Persist the decision BEFORE scoring the frozen cohort.
        selection = {"candidate": selected, "criterion": "mean validation A across development windows; ties by B then name",
                     "smoke_only": smoke, "frozen_used_for_selection": False, "params": params}
        write_json(output / "selection.json", selection)
        if not smoke:
            stat = frozen[0]
            fit = load_role(frame, stat, "fit")
            roles = {r: load_role(frame, stat, r) for r in ("calibration", "validation")}
            print(f"[P2] Frozen acceptance: {selected} only", flush=True)
            metrics = fit_and_score(fit, None, roles, selected, params, output, stat["name"])
            for role, result in metrics.items():
                rows.append({"window": stat["name"], "purpose": "frozen_acceptance", "role": role, "candidate": selected,
                             **{k: result[k] for k in ("A", "B", "ME", "pen_ontime", "pen_severe", "mae")}})
            del fit, roles
        pd.DataFrame(rows).to_csv(output / "experiment_metrics.csv", index=False)
        print(f"[P2] Final fit: {selected} on {'sample' if smoke else 'all allowed training rows'}", flush=True)
        model = QuantileBaseline(selected, **params).fit(features(frame), frame[LABEL])
        model_path = output / "models/final.json"
        model.save(model_path)
        model = QuantileBaseline.load(model_path)
        train_rows = len(frame)
        del frame
        submission.parent.mkdir(parents=True, exist_ok=True)
        first = True
        test_rows = 0
        fallback = {}
        for batch in iter_batches(test_path, "test", columns=("pkg_no", *INPUTS), chunk_size=chunk,
                                  limit=config["smoke"]["sample_rows"] if smoke else None):
            values, used = model.predict(features(batch))
            for k, n in used.items():
                fallback[k] = fallback.get(k, 0) + int(n)
            pd.DataFrame({"pkg_no": batch.pkg_no, "pred_hours": values}).to_csv(
                submission, index=False, mode="w" if first else "a", header=first)
            first = False
            test_rows += len(batch)
            print(f"[P2] Predicted {test_rows:,} test rows", flush=True)
        reference = pd.read_csv(test_path, usecols=["pkg_no"], dtype="string", keep_default_na=False,
                                nrows=config["smoke"]["sample_rows"] if smoke else None).pkg_no
        check = validate_prediction(read_prediction(submission), reference)
        if not smoke and any(sha256(path) != fingerprints[k] for k, path in (("train", train_path), ("test", test_path))):
            raise ContractError("Input changed during P2 run")
        if not smoke and sha256(p1_path) != p1_hash:
            raise ContractError("P1 manifest changed during P2 run")
        result = {"state": "smoke_complete" if smoke else "complete", "smoke_only": smoke,
                  "warning": "Smoke uses head sampling and an artificial split; scores are NOT temporal validation" if smoke else
                  "Raw baselines without residual calibration; frozen results do not guarantee hidden-test coverage",
                  "config": config, "selected": selection, "train_rows_final_fit": train_rows,
                  "submission": str(submission), "submission_check": check, "fallback_counts": fallback,
                  "input_sha256": fingerprints, "p1_manifest_sha256": p1_hash,
                  "submission_sha256": sha256(submission), "final_model_sha256": sha256(model_path),
                  "elapsed_seconds": time.monotonic() - started,
                  "code_sha256": {n: sha256(PROJECT_ROOT / "src/f4_eta" / n) for n in (
                      "baselines.py", "baseline_run.py", "evaluation.py", "temporal.py", "data.py")}}
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"state": result["state"], "selected": selected,
                    "test_rows": test_rows, "submission_sha256": result["submission_sha256"]})
        return result
    except Exception as exc:
        write_json(output / "status.json", {"state": "failed", "error": str(exc), "smoke": smoke})
        raise
