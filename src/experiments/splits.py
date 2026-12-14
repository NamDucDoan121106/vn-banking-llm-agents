"""Chronological Purged & Embargoed Walk-Forward time splits for financial panels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Metadata and boolean masks for a single purged walk-forward split."""

    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train_rows: int
    n_purged_rows: int
    n_test_rows: int


def generate_walk_forward_splits(
    df: pd.DataFrame,
    date_col: str = "date",
    label_avail_col: str = "label_available_date",
    min_train_sessions: int = 504,
    test_sessions: int = 126,
    step_sessions: Optional[int] = None,
    purge_sessions: int = 5,
    expanding: bool = True,
) -> List[tuple[WalkForwardFold, np.ndarray, np.ndarray]]:
    """Create chronological walk-forward folds with horizon purging.

    All rows sharing the same trading session `date` are kept together in either
    train or test. Any training row whose forward label resolves on or after
    `test_start` (`label_available_date >= test_start`) OR falls within the final
    `purge_sessions` before `test_start` is purged to eliminate label-overlap leakage.

    Args:
        df: Panel DataFrame containing `date_col` and optionally `label_avail_col`.
        date_col: Session date column name.
        label_avail_col: Date when the forward label is realized (`exit_date`).
        min_train_sessions: Minimum number of unique market sessions in fold 0 train.
        test_sessions: Number of unique market sessions per out-of-sample test block.
        step_sessions: Step between successive test blocks (defaults to `test_sessions`).
        purge_sessions: Additional session buffer purged right before `test_start`.
        expanding: If True, expanding window from session 0; if False, rolling window
            of length `min_train_sessions`.

    Returns:
        List of `(WalkForwardFold, train_mask, test_mask)` tuples aligned to `df.index`.
    """
    if min_train_sessions < 10:
        raise ValueError("min_train_sessions must be >= 10")
    if test_sessions < 1:
        raise ValueError("test_sessions must be >= 1")
    if purge_sessions < 0:
        raise ValueError("purge_sessions must be >= 0")

    step = step_sessions if step_sessions is not None else test_sessions
    if step < 1:
        raise ValueError("step_sessions must be >= 1")

    dates = pd.to_datetime(df[date_col]).dt.normalize()
    unique_dates = pd.DatetimeIndex(sorted(dates.dropna().unique()))
    n_dates = len(unique_dates)

    if n_dates < min_train_sessions + purge_sessions + 1:
        raise ValueError(
            f"Not enough unique sessions ({n_dates}) for min_train={min_train_sessions}, "
            f"purge={purge_sessions}"
        )

    has_avail = label_avail_col in df.columns
    avail_dates = (
        pd.to_datetime(df[label_avail_col]).dt.normalize()
        if has_avail
        else None
    )

    folds: List[tuple[WalkForwardFold, np.ndarray, np.ndarray]] = []
    fold_id = 0
    cursor = min_train_sessions + purge_sessions

    while cursor < n_dates:
        test_end_idx = min(cursor + test_sessions - 1, n_dates - 1)
        test_start = unique_dates[cursor]
        test_end = unique_dates[test_end_idx]

        raw_train_end_idx = cursor - purge_sessions - 1
        if raw_train_end_idx < 0:
            break
        raw_train_start_idx = 0 if expanding else max(0, raw_train_end_idx - min_train_sessions + 1)

        train_start_bound = unique_dates[raw_train_start_idx]
        train_end_bound = unique_dates[raw_train_end_idx]

        unpurged_train_mask = (dates >= train_start_bound) & (dates < test_start)
        base_train_mask = (dates >= train_start_bound) & (dates <= train_end_bound)
        if has_avail:
            no_overlap = avail_dates.notna() & (avail_dates < test_start)
            purged_train_mask = base_train_mask & no_overlap
        else:
            purged_train_mask = base_train_mask

        test_mask = (dates >= test_start) & (dates <= test_end)

        n_unpurged = int(unpurged_train_mask.sum())
        n_train = int(purged_train_mask.sum())
        n_test = int(test_mask.sum())

        if n_train > 0 and n_test > 0:
            actual_train_dates = dates[purged_train_mask]
            fold = WalkForwardFold(
                fold_id=fold_id,
                train_start=actual_train_dates.min(),
                train_end=actual_train_dates.max(),
                test_start=test_start,
                test_end=test_end,
                n_train_rows=n_train,
                n_purged_rows=max(0, n_unpurged - n_train),
                n_test_rows=n_test,
            )
            folds.append((fold, purged_train_mask.to_numpy(), test_mask.to_numpy()))
            fold_id += 1

        if test_end_idx == n_dates - 1:
            break
        cursor += step

    return folds
