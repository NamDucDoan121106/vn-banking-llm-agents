"""Unit tests for HOSE Paper-Trading Account engine & Training-Effectiveness helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.exchange.paper_account import (
    PaperAccountConfig,
    run_paper_account_simulation,
    save_paper_account_artifacts,
)
from src.experiments.paper_trading_eval import compute_early_vs_late_split


def test_paper_account_pnl_identity_and_artifacts(tmp_path: Path):
    dates = pd.bdate_range("2025-07-01", periods=15)
    rows = []
    for i, d in enumerate(dates):
        for t, base in (("ACB", 25.0), ("VCB", 60.0)):
            px = base + (0.25 * i if t == "ACB" else -0.10 * i)
            rows.append({
                "date": d,
                "ticker": t,
                "Open": px,
                "High": px * 1.01,
                "Low": px * 0.99,
                "Close": px * 1.003,
                "Volume": 4_000_000.0,
                "VNI_Close": 1250.0 + i,
                "market_regime": "BULL_CALM",
            })
    mkt_df = pd.DataFrame(rows)

    sig_df = pd.DataFrame([
        {"date": dates[0], "ticker": "ACB", "target_weight": 0.5},
        {"date": dates[0], "ticker": "VCB", "target_weight": 0.5},
        {"date": dates[5], "ticker": "ACB", "target_weight": 1.0},
        {"date": dates[5], "ticker": "VCB", "target_weight": 0.0},
    ])
    dec_df = pd.DataFrame([
        {"date": dates[0], "ticker": "ACB", "judge_action": "BUY", "judge_score": 0.5, "rationale": "Strong"},
        {"date": dates[0], "ticker": "VCB", "judge_action": "BUY", "judge_score": 0.4, "rationale": "Good"},
        {"date": dates[5], "ticker": "ACB", "judge_action": "BUY", "judge_score": 0.7, "rationale": "Hold winner"},
        {"date": dates[5], "ticker": "VCB", "judge_action": "REDUCE", "judge_score": -0.3, "rationale": "Exit"},
    ])

    cfg = PaperAccountConfig(account_name="TestAcc", initial_capital_vnd=500_000_000.0)
    res = run_paper_account_simulation(mkt_df, sig_df, config=cfg, decisions_df=dec_df)
    st = res.account_state

    # Accounting identity: Cash + Stock == Ending NAV, and Realized + Unrealized == Net Profit
    assert abs((st["cash_vnd"] + st["stock_value_vnd"]) - st["ending_nav_vnd"]) < 1.0
    assert abs((st["realized_pnl_vnd"] + st["unrealized_pnl_vnd"]) - st["net_profit_vnd"]) < 1.0

    # VCB was sold at session 6 (>= min_holding_sessions=3) -> closed sell recorded
    assert st["n_closed_sells"] == 1
    assert not res.trade_ledger_df.empty
    assert (res.trade_ledger_df["shares"] % 100 == 0).all()

    state_p, ledger_p, eq_p = save_paper_account_artifacts(res, tmp_path, prefix="unit")
    assert state_p.is_file() and ledger_p.is_file() and eq_p.is_file()
    loaded = json.loads(state_p.read_text(encoding="utf-8"))
    assert loaded["initial_capital_vnd"] == 500_000_000.0

    # Verify early/late split helper
    el = compute_early_vs_late_split(res.daily_equity_df, dates[7], "TestAcc")
    assert len(el) == 2
    assert {r["phase"] for r in el} == {"Early_Dates_1_30", "Late_Dates_31_60"}
