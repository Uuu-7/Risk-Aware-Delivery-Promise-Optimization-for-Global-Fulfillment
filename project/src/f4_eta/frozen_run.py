"""Precommitted, single-candidate frozen acceptance; no final/test prediction."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import pandas as pd

from .ablation_model import AblationBundle
from .ablation_run import fit_variant
from .baseline_run import load_role, project_output, write_json
from .contracts import ContractError, LABEL
from .evaluation import PROJECT_ROOT, evaluate, read_prediction, validate_prediction
from .profiling import sha256
from .quantile_features import NUM_COLUMNS, raw_inputs
from .quantile_model import QUANTILES, lightgbm, promise
from .quantile_run import load_parcels
from .temporal import Window

FIXED_CANDIDATE = {"variant": "no_dates_m14", "policy": "Q90_Q97", "maturity_days": 14}
REGISTRY = PROJECT_ROOT / "artifacts/locks/frozen_evaluations"
CODE_FILES = ("frozen_run.py", "ablation_model.py", "ablation_run.py", "quantile_features.py",
              "quantile_model.py", "quantile_run.py", "baseline_run.py", "evaluation.py", "data.py", "temporal.py")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def read_config(path):
    config = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if set(config) != {"data", "candidate", "run"} or config["candidate"] != FIXED_CANDIDATE:
        raise ContractError("Frozen protocol permits only the preselected m14/Q90_Q97 candidate; no tuning sections")
    if type(config["data"]["chunk_size"]) is not int or config["data"]["chunk_size"] <= 0:
        raise ContractError("Invalid frozen chunk_size")
    return config


def prepare_frozen(config_path):
    config = read_config(config_path)
    d = config["data"]
    source_path = project_output(d["ablation_summary"])
    verification_path = source_path.parent / "verification.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    best = source["best_development_candidate"]
    if (source["state"] != "complete" or source["smoke_only"] or not verification["passed"] or verification["smoke_only"] or
            source["frozen_evaluated"] or source["test_predictions_generated"] or
            (best["variant"], best["policy"]) != ("no_dates_m14", "Q90_Q97") or
            verification["best_development_candidate"] != best):
        raise ContractError("Verified development-only m14/Q90_Q97 study required")
    for name, value in source["code_sha256"].items():
        if sha256(PROJECT_ROOT / "src/f4_eta" / name) != value:
            raise ContractError(f"Development implementation changed: {name}")
    for name, value in source["reference_sha256"].items():
        if sha256(PROJECT_ROOT / name) != value:
            raise ContractError(f"Development reference changed: {name}")
    p1_path = project_output(d["split_manifest"])
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    if p1["state"] != "complete" or source["input_sha256"] != p1["inputs"]["train"]["sha256"]:
        raise ContractError("P1/input identity mismatch")
    if sha256(p1_path) != source["reference_sha256"].get(str(p1_path.relative_to(PROJECT_ROOT))):
        raise ContractError("Frozen manifest differs from development study")
    frozen = [s for s in p1["windows"] if s["purpose"] == "frozen_acceptance"]
    if len(frozen) != 1:
        raise ContractError("Exactly one frozen window required")
    stat = frozen[0]
    Window.from_config(stat)
    refs = {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in (source_path, verification_path, p1_path)}
    refs["tools/score.py"] = sha256(PROJECT_ROOT / "tools/score.py")
    for role in ("fit", "validation"):
        path = project_output(stat["roles"][role]["path"])
        if sha256(path) != stat["roles"][role]["sha256"]:
            raise ContractError("Frozen role file hash mismatch")
        refs[str(path.relative_to(PROJECT_ROOT))] = sha256(path)
    v1_path = project_output(source["config"]["data"]["v1_summary"])
    baseline_path = v1_path.parent / f"{stat['name']}.validation.B2_hierarchy.metrics.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (baseline["prediction"]["rows"] != stat["roles"]["validation"]["rows"] or
            not np.isclose(baseline["actual_mean"], stat["roles"]["validation"]["label_summary"]["mean"]) or
            not np.isclose(baseline["A"], baseline["ME"] + baseline["pen_ontime"] + baseline["pen_severe"])):
        raise ContractError("Cached B2 frozen reference is inconsistent")
    refs[str(baseline_path.relative_to(PROJECT_ROOT))] = sha256(baseline_path)
    identity = {"protocol": "p3_v2_m14_single_frozen_v1", "candidate": FIXED_CANDIDATE,
                "training": source["config"]["training"], "features": source["config"]["features"],
                "input_sha256": source["input_sha256"], "fit_cut": stat["fit_cut"],
                "validation_start": stat["validation_start"], "validation_end": stat["validation_end"],
                "validation_key_sha256": stat["roles"]["validation"]["sha256"]}
    payload = {**identity, "identity_sha256": canonical_hash(identity), "window": stat,
               "raw_input": p1["inputs"]["train"], "references": refs,
               "baseline": {k: baseline[k] for k in ("A", "B", "ME", "pen_ontime", "pen_severe")},
               "decision_rule": "candidate A < cached B2 A; provider targets reported separately; no automatic replacement",
               "code_sha256": {n: sha256(PROJECT_ROOT / "src/f4_eta" / n) for n in CODE_FILES},
               "lightgbm_version": lightgbm().__version__}
    lock = {"format_version": 1, "payload": payload, "payload_sha256": canonical_hash(payload)}
    lock_path = project_output(config["run"]["lock_file"])
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing != lock:
            raise ContractError("Existing frozen lock differs; do not silently change a precommitted protocol")
        return lock
    exclusive_json(lock_path, lock)
    return lock


def decision(metrics, groups, baseline):
    improves = bool(metrics["A"] < baseline["A"])
    bad_on = groups.loc[groups.on_time_rate < 0.90, "service_provider"].tolist()
    bad_severe = groups.loc[groups.severe_rate > 0.03, "service_provider"].tolist()
    return {"candidate_A": metrics["A"], "baseline_A": baseline["A"],
            "delta_A": metrics["A"] - baseline["A"],
            "improvement_pct": (baseline["A"] - metrics["A"]) / baseline["A"] * 100 if baseline["A"] > 0 else None,
            "beats_baseline": improves, "on_time_bad_providers": bad_on, "severe_bad_providers": bad_severe,
            "all_provider_targets_met": not bad_on and not bad_severe,
            "recommendation": "candidate_improves_baseline" if improves else "retain_baseline",
            "automatic_production_replacement": False}


def run_frozen(config_path, registry_root=None):
    started = time.monotonic()
    config = read_config(config_path)
    lock = prepare_frozen(config_path)
    payload = lock["payload"]
    registry = project_output(str(registry_root)) if registry_root is not None else REGISTRY
    claim_path = registry / f"{payload['identity_sha256']}.claim.json"
    if claim_path.exists():
        raise ContractError("This fixed candidate has already claimed frozen evaluation; reuse saved artifacts, do not rerun")
    output = project_output(config["run"]["output_dir"])
    if output.exists():
        raise ContractError("Frozen output exists; retry before any claim only in a fresh output directory")
    input_path = (PROJECT_ROOT / config["data"]["train"]).resolve()
    if sha256(input_path) != payload["input_sha256"]:
        raise ContractError("Training input differs from locked study")
    output.mkdir(parents=True)
    write_json(output / "candidate_lock.json", lock)
    write_json(output / "status.json", {"state": "training", "frozen_evaluation_claimed": False})
    try:
        frame = load_parcels(input_path, "train", config["data"]["chunk_size"])
        stat = payload["window"]
        fit = load_role(frame, stat, "fit")
        bundle, fit_info = fit_variant(fit, stat["fit_cut"], "no_dates_m14", 14,
                                       payload["training"], payload["features"], output, stat["name"])
        del fit
        validation = load_role(frame, stat, "validation")
        del frame
        truth = validation.loc[:, ["pkg_no", "lgs_company_nm", LABEL]]
        truth.to_csv(output / "truth.csv", index=False)
        probe = raw_inputs(validation.iloc[:2000])
        for column in NUM_COLUMNS:
            probe[column] = probe[column].astype(float)
        probe.assign(pkg_no=validation.pkg_no.iloc[:len(probe)].to_numpy()).to_csv(
            output / "replay_inputs.csv", index=False, float_format="%.17g")
        model_dir = output / "models" / stat["name"] / "no_dates_m14"
        claim = {"identity_sha256": payload["identity_sha256"], "lock_payload_sha256": lock["payload_sha256"],
                 "output_dir": str(output.relative_to(PROJECT_ROOT)), "candidate": FIXED_CANDIDATE,
                 "model_sha256": sha256(model_dir / "model.json"), "claimed_at_utc": datetime.now(timezone.utc).isoformat()}
        # Exclusive creation is the one-evaluation guard, even across run dirs.
        exclusive_json(claim_path, claim)
        write_json(output / "status.json", {"state": "evaluating", "frozen_evaluation_claimed": True})
        q, diagnostics = bundle.predict(raw_inputs(validation))
        values = promise(q, "Q90_Q97")
        pd.DataFrame({"pkg_no": validation.pkg_no, "q50": q[:,0], "q90": q[:,1], "q97": q[:,2]}).to_csv(
            output / "quantiles.csv", index=False)
        pred = pd.DataFrame({"pkg_no": validation.pkg_no, "pred_hours": values})
        pred.to_csv(output / "pred.csv", index=False)
        # Score the actual persisted CSV files, so the independent official CLI
        # can reproduce this result using exactly truth.csv and pred.csv.
        persisted_truth = pd.read_csv(output / "truth.csv", dtype={"pkg_no": "string"}, keep_default_na=False)
        metrics, groups = evaluate(persisted_truth, read_prediction(output / "pred.csv"))
        diagnostics["quantiles"] = {str(alpha): {"coverage": float((validation[LABEL].to_numpy() <= q[:, i]).mean()),
            "pinball_loss": float(np.maximum(alpha * (validation[LABEL].to_numpy() - q[:, i]),
                                               (alpha - 1) * (validation[LABEL].to_numpy() - q[:, i])).mean())}
            for i, alpha in enumerate(QUANTILES)}
        compare = decision(metrics, groups, payload["baseline"])
        groups.to_csv(output / "service_metrics.csv", index=False)
        write_json(output / "metrics.json", metrics)
        write_json(output / "quantile_diagnostics.json", diagnostics)
        write_json(output / "comparison.json", compare)
        validate_prediction(read_prediction(output / "pred.csv"), validation.pkg_no)
        if sha256(input_path) != payload["input_sha256"] or any(
                sha256(PROJECT_ROOT / n) != v for n, v in payload["references"].items()):
            raise ContractError("Locked inputs/references changed during frozen evaluation")
        result = {"state": "complete", "candidate": FIXED_CANDIDATE, "scope": "single_frozen_candidate_only",
                  "lock_payload_sha256": lock["payload_sha256"], "identity_sha256": payload["identity_sha256"],
                  "claim_path": str(claim_path.relative_to(PROJECT_ROOT)), "claim_sha256": sha256(claim_path),
                  "frozen_window": {k: stat[k] for k in ("name", "fit_cut", "validation_start", "validation_end")},
                  "fit": fit_info, "metrics": metrics, "comparison": compare,
                  "model_dir": str(model_dir.relative_to(PROJECT_ROOT)), "model_sha256": sha256(model_dir / "model.json"),
                  "artifacts_sha256": {n: sha256(output / n) for n in (
                      "truth.csv", "pred.csv", "quantiles.csv", "replay_inputs.csv", "service_metrics.csv",
                      "metrics.json", "quantile_diagnostics.json", "comparison.json")},
                  "test_predictions_generated": False, "final_model_retrained": False,
                  "elapsed_seconds": time.monotonic() - started}
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"state": "complete", "frozen_evaluation_claimed": True,
                    "beats_baseline": compare["beats_baseline"], "all_provider_targets_met": compare["all_provider_targets_met"]})
        exclusive_json(registry / f"{payload['identity_sha256']}.complete.json", {
            "state": "complete", "claim_sha256": sha256(claim_path), "output_dir": str(output.relative_to(PROJECT_ROOT)),
            "summary_sha256": sha256(output / "summary.json")})
        return result
    except Exception as exc:
        write_json(output / "status.json", {"state": "failed", "error": str(exc), "frozen_evaluation_claimed": claim_path.exists()})
        raise


def verify_frozen(output):
    output = project_output(str(output))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    lock = json.loads((output / "candidate_lock.json").read_text(encoding="utf-8"))
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    assert summary["state"] == status["state"] == "complete"
    assert lock["payload_sha256"] == canonical_hash(lock["payload"]) == summary["lock_payload_sha256"]
    payload = lock["payload"]
    assert summary["candidate"] == FIXED_CANDIDATE and not summary["test_predictions_generated"] and not summary["final_model_retrained"]
    for n, v in payload["code_sha256"].items():
        assert sha256(PROJECT_ROOT / "src/f4_eta" / n) == v
    for n, v in payload["references"].items():
        assert sha256(PROJECT_ROOT / n) == v
    for n, v in summary["artifacts_sha256"].items():
        assert sha256(output / n) == v
    claim_path = PROJECT_ROOT / summary["claim_path"]
    assert sha256(claim_path) == summary["claim_sha256"]
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["identity_sha256"] == summary["identity_sha256"] == payload["identity_sha256"]
    receipt = json.loads(claim_path.with_name(claim_path.name.replace(".claim.json", ".complete.json")).read_text(encoding="utf-8"))
    assert receipt["summary_sha256"] == sha256(output / "summary.json") and receipt["claim_sha256"] == sha256(claim_path)
    truth = pd.read_csv(output / "truth.csv", dtype={"pkg_no": "string"}, keep_default_na=False)
    pred = read_prediction(output / "pred.csv")
    metrics, groups = evaluate(truth, pred)
    for k in ("A", "B", "ME", "pen_ontime", "pen_severe", "mae"):
        assert np.isclose(metrics[k], summary["metrics"][k])
    info = payload["window"]["roles"]["validation"]
    keys = pd.read_csv(PROJECT_ROOT / info["path"], usecols=["pkg_no"], dtype="string").pkg_no
    assert validate_prediction(pred, keys)["rows"] == info["rows"]
    q = pd.read_csv(output / "quantiles.csv", dtype={"pkg_no": "string"})
    assert np.array_equal(q.pkg_no.to_numpy(), truth.pkg_no.to_numpy())
    values = q[["q50", "q90", "q97"]].to_numpy(dtype=float)
    assert np.isfinite(values).all() and (values > 0).all() and (np.diff(values, axis=1) >= 0).all()
    assert np.allclose(promise(values, "Q90_Q97"), pred.pred_hours.to_numpy(), rtol=0, atol=1e-10)
    assert decision(metrics, groups, payload["baseline"]) == summary["comparison"]
    model_dir = PROJECT_ROOT / summary["model_dir"]
    assert sha256(model_dir / "model.json") == summary["model_sha256"] == claim["model_sha256"]
    bundle = AblationBundle.load(model_dir)
    assert bundle.training == payload["training"] and not bundle.include_day_index
    fit = summary["fit"]
    assert fit["maturity_days"] == 14 and pd.Timestamp(fit["trained_sample"]["sign_max"]) < pd.Timestamp(fit["fit_cut"])
    assert pd.Timestamp(fit["trained_sample"]["issue_max"]) <= pd.Timestamp(fit["mature_issue_cut"])
    assert sha256(model_dir / "training_keys.csv") == fit["training_keys_sha256"]
    probe = pd.read_csv(output / "replay_inputs.csv", dtype="string", keep_default_na=False)
    replay, _ = bundle.predict(raw_inputs(probe))
    assert np.allclose(promise(replay, "Q90_Q97"), pred.pred_hours.iloc[:len(probe)], rtol=0, atol=1e-10)
    result = {"passed": True, "validation_rows": len(truth), "replay_rows": len(probe),
              "A": metrics["A"], "comparison": summary["comparison"], "test_predictions_generated": False,
              "scope": "Locked candidate, saved prediction rescore and replay only; no new model or parameter search"}
    write_json(output / "verification.json", result)
    return result
