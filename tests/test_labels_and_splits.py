"""Unit tests for forward return label builder and purged walk-forward splits."""

import numpy as np
import pandas as pd
import pytest

from src.experiments.splits import generate_walk_forward_splits
from src.features.labels import assert_labels_no_overlap, build_forward_labels


def _make_panel(n_days: int = 80, include_acb_gap: bool = True) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rows = []
    for ticker in ["VCB", "ACB"]:
        for i, d in enumerate(dates):
            if include_acb_gap and ticker == "ACB" and i in (20, 21, 22, 23, 24):
                continue
            px = 50.0 + i * 0.2 + (5.0 if ticker == "VCB" else 0.0)
            rows.append({
                "date": d,
                "ticker": ticker,
                "Open": px * 0.998,
                "High": px * 1.01,
                "Low": px * 0.99,
                "Close": px,
                "Volume": 1_000_000,
                "VNI_Open": 1200.0 + i * 0.5,
                "VNI_Close": 1200.5 + i * 0.5,
            })
    return pd.DataFrame(rows)


def test_build_forward_labels_execution_timing_and_acb_gap():
    panel = _make_panel(n_days=40, include_acb_gap=True)
    labeled = build_forward_labels(panel, horizon_h=5)

    # Check VCB row 0: entry at day 1 Open, exit at day 5 Close
    vcb = labeled[labeled["ticker"] == "VCB"].sort_values("date").reset_index(drop=True)
    expected_ret = vcb.loc[5, "Close"] / vcb.loc[1, "Open"] - 1.0
    assert np.isclose(vcb.loc[0, "fwd_ret_exec_5d"], expected_ret)
    assert vcb.loc[0, "entry_date"] == vcb.loc[1, "date"]
    assert vcb.loc[0, "exit_date"] == vcb.loc[5, "date"]
    assert vcb["fwd_ret_exec_5d"].iloc[-5:].isna().all()

    # Check ACB row 15: exit session is day 20 (missing for ACB), so label must be NaN
    acb = labeled[labeled["ticker"] == "ACB"].sort_values("date").reset_index(drop=True)
    dates_all = pd.bdate_range("2024-01-02", periods=40)
    row_day15 = acb[acb["date"] == dates_all[15]]
    assert row_day15["fwd_ret_exec_5d"].isna().all()


def test_purged_walk_forward_splits_no_label_overlap():
    panel = _make_panel(n_days=120, include_acb_gap=False)
    labeled = build_forward_labels(panel, horizon_h=5)

    folds = generate_walk_forward_splits(
        labeled,
        min_train_sessions=40,
        test_sessions=20,
        step_sessions=20,
        purge_sessions=5,
        expanding=True,
    )
    assert len(folds) >= 3

    for fold, train_mask, test_mask in folds:
        assert not (train_mask & test_mask).any()
        train_df = labeled.loc[train_mask]
        test_df = labeled.loc[test_mask]
        assert train_df["date"].max() < fold.test_start
        assert test_df["date"].min() == fold.test_start
        assert fold.n_purged_rows == 5 * 2  # 5 purged sessions * 2 tickers
        assert_labels_no_overlap(train_df, fold.test_start)
