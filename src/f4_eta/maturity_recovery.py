"""Audited O5 CSV replay repair, preserving the original sealed experiment."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import time

import pandas as pd

from . import maturity_run
from .baseline_run import project_output, write_json
from .contracts import ContractError, LABEL
from .evaluation import PROJECT_ROOT
from .final_protocol import seal_protocol
from .final_run import read_float_csv
from .frozen_run import canonical_hash
from .fusion_run import read_json
from .profiling import sha256
from .quantile_features import CAT_COLUMNS

LEGACY_RUNNER_SHA256 = "abe0801847b8eaa4e71fb75caf8794e1ef735829359043049e1e82c5e8be0488"
REPAIR = "O5 sparse numeric CSV columns: parse floats with round_trip before restoring blank placeholders"


def read_cohort_exact(path):
    frame = pd.read_csv(path, dtype={"pkg_no":"string", **{n:"string" for n in CAT_COLUMNS}},
        keep_default_na=False, na_values={LABEL:[""], "base_hours":[""]}, float_precision="round_trip")
    if frame.known.dtype != bool: raise ContractError("Invalid cohort known-label flag")
    for col in (LABEL, "base_hours"):
        if not pd.api.types.is_numeric_dtype(frame[col]): raise ContractError("Non-numeric cohort value")
        if frame.loc[frame.known, col].isna().any() or frame.loc[~frame.known, col].notna().any():
            raise ContractError("Invalid known/unknown cohort numeric placeholders")
        # The legacy verifier requires empty-string placeholders. Keep known
        # Python floats, avoiding its lossy second string-to-float conversion.
        frame[col] = frame[col].astype(object)
        frame.loc[~frame.known, col] = ""
    return frame


@contextmanager
def exact_cohort_reader(output):
    original = maturity_run.read_float_csv
    def reader(path):
        if Path(path).resolve().parent == (output/"cohorts").resolve(): return read_cohort_exact(path)
        return read_float_csv(path)
    maturity_run.read_float_csv = reader
    try:
        yield
    finally:
        maturity_run.read_float_csv = original


def tree_hashes(directory):
    return {str(p.relative_to(directory)):sha256(p) for p in directory.rglob("*") if p.is_file()}


def recovery_evidence(output):
    lock = read_json(output/"recovery"/"protocol.json")
    p = lock["payload"]
    if canonical_hash(p) != lock["payload_sha256"] or p["repair"] != REPAIR:
        raise ContractError("O5 recovery protocol changed")
    if read_json(project_output(p["lock_file"])) != lock: raise ContractError("O5 recovery seal differs")
    if project_output(p["destination"]) != output: raise ContractError("O5 recovery destination differs")
    source = project_output(p["source"])
    if tree_hashes(source) != p["source_sha256"]: raise ContractError("Original O5 evidence changed")
    for name, digest in p["repair_code_sha256"].items():
        if sha256(project_output(name)) != digest: raise ContractError("O5 recovery code changed")
    for name, digest in p["preserved_sha256"].items():
        if sha256(output/name) != digest: raise ContractError(f"O5 recovery changed experiment evidence: {name}")
    return p


def verify_recovered(output):
    output = project_output(str(output))
    p = recovery_evidence(output)
    with exact_cohort_reader(output):
        result = maturity_run.verify_maturity(output)
    recovery_evidence(output)
    result.update(repair=REPAIR, recovered_from=p["source"], recovery_payload_sha256=read_json(output/"recovery/protocol.json")["payload_sha256"])
    write_json(output/"verification.json", result)
    return result


def recover_maturity(source, destination, lock_file="artifacts/locks/o5_maturity_recovery_v1.json"):
    started = time.monotonic()
    source, destination = project_output(str(source)), project_output(str(destination))
    if destination.exists() or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ContractError("Recovery needs a fresh separate destination")
    summary, status, original_lock = [read_json(source/f"{n}.json") for n in ("summary", "status", "protocol")]
    p = original_lock["payload"]
    if (canonical_hash(p) != original_lock["payload_sha256"] or p["code_sha256"]["maturity_run.py"] != LEGACY_RUNNER_SHA256 or
            status != {"state":"failed", "error":"O5 saved base model probe differs"} or summary["state"] != "pending_verification"):
        raise ContractError("Recovery only supports the sealed O5 sparse-float replay failure")
    if summary["model_training_performed"] or summary["frozen_evaluated"] or summary["test_predictions_generated"] or summary["P5_replaced"]:
        raise ContractError("Recovery requires development-only original evidence")
    if read_json(project_output(p["config"]["run"]["lock_file"])) != original_lock:
        raise ContractError("Original O5 seal differs")
    for name, digest in summary["artifacts_sha256"].items():
        if sha256(source/name) != digest: raise ContractError(f"Original O5 artifact changed: {name}")
    for name, digest in p["code_sha256"].items():
        if sha256(PROJECT_ROOT/"src/f4_eta"/name) != digest: raise ContractError(f"Original O5 code changed: {name}")
    for name, digest in p["references"].items():
        if sha256(project_output(name)) != digest: raise ContractError(f"Original O5 dependency changed: {name}")
    preserved = {**summary["artifacts_sha256"], "recovery/original_summary.json":sha256(source/"summary.json"),
                 "recovery/original_status.json":sha256(source/"status.json")}
    payload = {"repair":REPAIR, "source":str(source.relative_to(PROJECT_ROOT)), "destination":str(destination.relative_to(PROJECT_ROOT)),
        "lock_file":str(project_output(lock_file).relative_to(PROJECT_ROOT)), "source_sha256":tree_hashes(source),
        "preserved_sha256":preserved, "repair_code_sha256":{n:sha256(PROJECT_ROOT/n) for n in (
            "src/f4_eta/maturity_recovery.py", "scripts/recover_o5_maturity.py")},
        "no_model_training_or_inference_regeneration":True, "no_calibrator_refit_for_selection":True,
        "exact_float_comparison_retained":True}
    # Freeze all source evidence before copying; do not rewrite the experiment lock.
    recovery_lock = seal_protocol(project_output(lock_file), payload)
    shutil.copytree(source, destination)
    audit = destination/"recovery"
    audit.mkdir()
    shutil.copy2(source/"summary.json", audit/"original_summary.json")
    shutil.copy2(source/"status.json", audit/"original_status.json")
    write_json(audit/"protocol.json", recovery_lock)
    write_json(destination/"status.json", {"state":"running", "stage":"recovery-verification"})
    try:
        print("O5 recovery replaying saved offsets, model probes and 10 official scores; exact comparisons retained", flush=True)
        result = verify_recovered(destination)
        summary.update(state="complete", verification_passed=True, recovered_from=payload["source"], repair=REPAIR,
                       recovery_elapsed_seconds=time.monotonic()-started)
        write_json(destination/"summary.json", summary)
        write_json(destination/"status.json", {"state":"complete", "verification_passed":True,
            "selected_development_candidate":result["selected_development_candidate"], "repair":REPAIR})
        return {"output_dir":str(destination), **result}
    except Exception as exc:
        write_json(destination/"status.json", {"state":"failed", "stage":"recovery-verification", "error":str(exc)})
        raise
