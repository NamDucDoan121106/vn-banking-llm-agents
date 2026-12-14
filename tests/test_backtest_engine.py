"""Unit tests for HOSE-compliant backtest engine and PIT guardrails."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestConfig, run_backtest


def _make_market(n_days: int = 12) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    rows = []
    for i, d in enumerate(dates):
        rows.append({
            "date": d,
            "ticker": "VCB",
            "Open": 50.0 + i,
            "High": 51.0 + i,
            "Low": 49.5 + i,
            "Close": 50.5 + i,
            "Volume": 1_000_000,
            "VNI_Close": 1200.0 + i * 2.0,
        })
        rows.append({
            "date": d,
            "ticker": "MBB",
            "Open": 20.0,
            "High": 20.2,
            "Low": 19.8,
            "Close": 20.0,
            "Volume": 1_000_000,
            "VNI_Close": 1200.0 + i * 2.0,
        })
    return pd.DataFrame(rows)


def test_pit_guardrail_blocks_unverified_fundamentals():
    mkt = _make_market(10)
    mkt["pit_status"] = "STATUTORY_DEADLINE_CONSERVATIVE_PIT"
    sig = pd.DataFrame([{"date": mkt["date"].min(), "ticker": "VCB", "target_weight": 1.0}])

    with pytest.raises(ValueError, match="PIT_BLOCKED"):
        run_backtest(mkt, sig, BacktestConfig(allow_unverified_fundamentals=False))


def test_execution_lag_and_t_plus_2_5_settlement():
    mkt = _make_market(10)
    dates = sorted(mkt["date"].unique())

    # Decide at day 0 close -> buy VCB at day 1 Open
    # Decide at day 1 close -> try to sell VCB at day 2 Open (only 1 session held -> MUST BE DEFERRED)
    # Decide at day 3 close -> sell VCB at day 4 Open (4 - 1 = 3 sessions held -> EXECUTED)
    sig = pd.DataFrame([
        {"date": dates[0], "ticker": "VCB", "target_weight": 1.0},
        {"date": dates[0], "ticker": "MBB", "target_weight": 0.0},
        {"date": dates[1], "ticker": "VCB", "target_weight": 0.0},
        {"date": dates[1], "ticker": "MBB", "target_weight": 0.0},
        {"date": dates[3], "ticker": "VCB", "target_weight": 0.0},
        {"date": dates[3], "ticker": "MBB", "target_weight": 0.0},
    ])

    res = run_backtest(mkt, sig, BacktestConfig(min_holding_sessions=3))
    trades = res.trade_log

    buy_vcb = trades[(trades["ticker"] == "VCB") & (trades["side"] == "BUY") & (trades["status"] == "EXECUTED")]
    assert len(buy_vcb) == 1
    assert buy_vcb["exec_date"].iloc[0] == dates[1]  # Next-day Open execution

    deferred = trades[(trades["ticker"] == "VCB") & (trades["status"] == "DEFERRED_T_PLUS_2_5")]
    assert len(deferred) == 1
    assert deferred["exec_date"].iloc[0] == dates[2]

    sell_vcb = trades[(trades["ticker"] == "VCB") & (trades["side"] == "SELL") & (trades["status"] == "EXECUTED")]
    assert len(sell_vcb) == 1
    assert sell_vcb["exec_date"].iloc[0] == dates[4]


def test_hose_ceiling_lock_and_zero_volume_skip():
    mkt = _make_market(6)
    dates = sorted(mkt["date"].unique())
    # Day 1: VCB jumps > 7% at Open (ceiling lock) and MBB has 0 volume
    mkt.loc[(mkt["date"] == dates[1]) & (mkt["ticker"] == "VCB"), "Open"] = 60.0
    mkt.loc[(mkt["date"] == dates[1]) & (mkt["ticker"] == "MBB"), "Volume"] = 0

    sig = pd.DataFrame([
        {"date": dates[0], "ticker": "VCB", "target_weight": 0.5},
        {"date": dates[0], "ticker": "MBB", "target_weight": 0.5},
    ])
    res = run_backtest(mkt, sig)
    statuses = dict(zip(res.trade_log["ticker"], res.trade_log["status"]))
    assert statuses["VCB"] == "SKIPPED_CEILING_LOCK"
    assert statuses["MBB"] == "SKIPPED_ZERO_VOLUME"
    assert res.daily_nav["nav"].iloc[-1] == pytest.approx(1_000_000_000.0)
