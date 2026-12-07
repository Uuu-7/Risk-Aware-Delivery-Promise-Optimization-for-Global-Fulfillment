"""Bounded CSV reading; event fields are opt-in for offline history work."""

from pathlib import Path

import pandas as pd

from .contracts import BASE_COLUMNS, TRAIN_COLUMNS, ContractError, check_schema


def iter_batches(path: Path, kind: str, *, columns=None, chunk_size=10000, limit=None):
    if chunk_size <= 0 or (limit is not None and limit <= 0):
        raise ContractError("chunk_size and limit must be positive integers")
    check_schema(path, kind)
    columns = tuple(columns if columns is not None else BASE_COLUMNS)
    allowed = TRAIN_COLUMNS if kind == "train" else BASE_COLUMNS
    if not columns or len(columns) != len(set(columns)) or set(columns) - set(allowed):
        raise ContractError("Requested columns must be unique and belong to the schema")
    # Read as strings to preserve anonymous identifiers and distinguish missing
    # events from zero durations. Numeric/time parsing belongs to consumers.
    with pd.read_csv(
        path, usecols=list(columns), dtype="string", keep_default_na=False,
        chunksize=min(chunk_size, limit) if limit else chunk_size, nrows=limit,
        encoding="utf-8-sig",
    ) as reader:
        for batch in reader:
            yield batch.loc[:, list(columns)]


def sample(path: Path, kind: str, rows: int, columns=None, chunk_size=10000):
    batches = list(iter_batches(path, kind, columns=columns, chunk_size=chunk_size, limit=rows))
    if not batches or sum(len(batch) for batch in batches) == 0:
        raise ContractError(f"No sample rows in {path}")
    return pd.concat(batches, ignore_index=True)
