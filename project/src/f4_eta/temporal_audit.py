"""Independent, streaming audit of persisted split membership against raw CSV."""

from contextlib import ExitStack
import csv

import numpy as np

from .contracts import ContractError
from .data import iter_batches
from .evaluation import PROJECT_ROOT
from .temporal import parse_time


def audit_split_files(train_path, windows, stats, chunk_size):
    counts = {}
    with ExitStack() as stack:
        cursors = {}
        for stat in stats:
            for role, info in stat["roles"].items():
                path = (PROJECT_ROOT / info["path"]).resolve()
                if not path.is_relative_to(PROJECT_ROOT):
                    raise ContractError("Split path escapes project")
                handle = stack.enter_context(path.open(encoding="utf-8", newline=""))
                reader = csv.reader(handle)
                if next(reader, None) != ["row_id", "pkg_no"]:
                    raise ContractError("Split file has invalid header")
                key = stat["name"], role
                cursors[key] = [reader, next(reader, None)]
                counts[key] = 0
        offset = 0
        for batch in iter_batches(train_path, "train", columns=("pkg_no", "issue_time", "sign_time"), chunk_size=chunk_size):
            issue, sign = parse_time(batch.issue_time), parse_time(batch.sign_time)
            keys = batch.pkg_no.to_numpy()
            for window in windows:
                # Reconstruct criteria without Window.masks() so writer changes
                # cannot silently change the audit expectation.
                expected = {
                    "fit": (issue < window.fit_cut) & (sign < window.fit_cut),
                    "calibration": (issue >= window.fit_cut) & (issue < window.calibration_end) & (sign < window.validation_start),
                    "validation": (issue >= window.validation_start) & (issue < window.validation_end),
                }
                for role, mask in expected.items():
                    key = window.name, role
                    cursor = cursors[key]
                    actual_ids = []
                    while cursor[1] is not None:
                        row = cursor[1]
                        if len(row) != 2:
                            raise ContractError(f"Invalid split record: {key}")
                        row_id = int(row[0])
                        if row_id >= offset + len(batch):
                            break
                        if row_id < offset or row[1] != keys[row_id - offset]:
                            raise ContractError(f"Split row/key mismatch: {key}, row {row_id}")
                        actual_ids.append(row_id)
                        cursor[1] = next(cursor[0], None)
                    expected_ids = offset + np.flatnonzero(mask.to_numpy(dtype=bool))
                    if not np.array_equal(np.asarray(actual_ids, dtype=np.int64), expected_ids):
                        raise ContractError(f"Split temporal membership/completeness mismatch: {key}")
                    counts[key] += len(actual_ids)
            offset += len(batch)
        if any(cursor[1] is not None for cursor in cursors.values()):
            raise ContractError("Split contains records beyond end of source")
    for stat in stats:
        for role, info in stat["roles"].items():
            if counts[stat["name"], role] != info["rows"]:
                raise ContractError("Split row count differs from manifest")
    return {"passed": True, "source_rows_rechecked": offset,
            "roles": {f"{name}.{role}": count for (name, role), count in counts.items()},
            "checks": ["exact_source_row_and_key", "strict_label_availability", "disjoint_role_membership",
                       "complete_validation_including_slow_parcels", "no_duplicate_or_extra_manifest_rows"]}
