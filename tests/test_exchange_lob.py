"""Unit tests for HOSE Limit Order Book, Execution Realism Simulator, and Microstructure Bot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.exchange.execution_sim import build_calibrated_hose_book, run_hose_lob_backtest
from src.exchange.lob_bot_experiment import run_lob_bot_experiment
from src.exchange.order_book import (
    InventoryLedger,
    LimitOrderBook,
    hose_price_limits,
    hose_tick_size,
    round_to_hose_lot,
    round_to_hose_tick,
)


def test_hose_tick_limits_and_lot_rules():
    assert hose_tick_size(9_950) == 10.0
    assert hose_tick_size(25_000) == 50.0
    assert hose_tick_size(58_000) == 100.0

    assert round_to_hose_tick(22_930, side="down") == 22_900.0
    assert round_to_hose_tick(22_930, side="up") == 22_950.0
    assert round_to_hose_lot(1_299) == 1_200
    assert round_to_hose_lot(99) == 0

    floor_px, ceil_px = hose_price_limits(20_000.0)
    assert floor_px == 18_600.0
    assert ceil_px == 21_400.0


def test_limit_order_book_price_time_priority_and_cancel():
    book = LimitOrderBook("TCB")
    _, f1 = book.submit_limit_order("SELL", 25_100, 300, timestamp=1, owner="M1")
    o2, _ = book.submit_limit_order("SELL", 25_050, 200, timestamp=2, owner="M2")
    o3, _ = book.submit_limit_order("SELL", 25_050, 400, timestamp=3, owner="M3")
    assert f1 == []
    assert book.best_ask() == 25_050.0

    # Cancel resting M3 before match
    assert book.cancel_order(o3.order_id) is True
    assert book.cancel_order(999999) is False

    # Re-add M4 at 25_050 after M2 -> FIFO must fill M2 first, then M1 at 25_100
    book.submit_limit_order("SELL", 25_050, 100, timestamp=4, owner="M4")
    fills = book.submit_market_order("BUY", 400, timestamp=5, owner="BOT")
    assert [f.maker_owner for f in fills] == ["M2", "M4", "M1"]
    assert [f.qty for f in fills] == [200, 100, 100]
    assert [f.price_vnd for f in fills] == [25_050.0, 25_050.0, 25_100.0]

    snap = book.snapshot(levels=5)
    assert snap.best_ask == 25_100.0
    assert snap.ask_depth_l1 == 200

    # Crossing limit order partially fills and rests remaining
    book.submit_limit_order("BUY", 25_050, 500, timestamp=6, owner="B1")
    snap2 = book.snapshot(levels=5)
    assert snap2.best_bid == 25_050.0
    assert snap2.spread_vnd == 50.0


def test_inventory_ledger_t25_fifo_and_pnl():
    ledger = InventoryLedger(initial_cash_vnd=100_000_000.0, min_holding_sessions=3)
    book = LimitOrderBook("VCB")
    book.submit_limit_order("SELL", 50_000, 500, timestamp=0, owner="MM")
    fills_buy = book.submit_market_order("BUY", 500, timestamp=0, owner="BOT")
    qty_b, notional_b, fee_b = ledger.record_buy("VCB", fills_buy, session_idx=0, fee_rate=0.001)
    assert qty_b == 500
    assert notional_b == 25_000_000.0
    assert ledger.position_qty("VCB") == 500
    assert ledger.sellable_qty("VCB", current_session_idx=2) == 0
    assert ledger.sellable_qty("VCB", current_session_idx=3) == 500

    # Sell at higher price on session 3
    book.clear()
    book.submit_limit_order("BUY", 52_000, 300, timestamp=3, owner="MM")
    fills_sell = book.submit_market_order("SELL", 300, timestamp=3, owner="BOT")
    qty_s, notional_s, fee_s = ledger.record_sell("VCB", fills_sell, session_idx=3, fee_rate=0.002)
    assert qty_s == 300
    assert ledger.position_qty("VCB") == 200
    expected_realized = (52_000.0 - 50_000.0) * 300.0 - fee_b - fee_s
    assert abs(ledger.realized_pnl_vnd - expected_realized) < 1e-6
    assert abs(ledger.unrealized_pnl_vnd({"VCB": 53_000.0}) - 200.0 * 3_000.0) < 1e-6


def test_calibrated_hose_book_locks_and_backtest_end_to_end():
    ceil_book, st_ceil = build_calibrated_hose_book(
        ticker="TCB",
        open_vnd=21_400.0,
        high_vnd=21_400.0,
        low_vnd=20_000.0,
        prev_close_vnd=20_000.0,
        daily_volume_shares=2_000_000.0,
    )
    assert st_ceil == "CEILING_LOCKED"
    assert ceil_book.best_ask() is None
    assert ceil_book.best_bid() is not None

    dates = pd.bdate_range("2025-01-02", periods=15)
    mkt_rows = []
    sig_rows = []
    for i, d in enumerate(dates):
        for t, base in (("ACB", 25.0), ("VCB", 60.0)):
            px = base + 0.1 * i
            mkt_rows.append({
                "date": d, "ticker": t, "Open": px, "High": px * 1.01, "Low": px * 0.99,
                "Close": px * 1.002, "Volume": 3_000_000.0, "VNI_Close": 1200.0 + i,
            })
        if i % 5 == 0:
            sig_rows.append({"date": d, "ticker": "ACB", "target_weight": 0.5})
            sig_rows.append({"date": d, "ticker": "VCB", "target_weight": 0.5})

    res = run_hose_lob_backtest(pd.DataFrame(mkt_rows), pd.DataFrame(sig_rows), initial_capital_vnd=1e9)
    assert res["n_sessions"] == 15
    assert res["n_orders_submitted"] >= 2
    assert 0.0 <= res["fill_rate_pct"] <= 100.0
    assert res["eff_lob_slippage_bps"] >= 0.0


def test_run_lob_bot_experiment_creates_outputs(tmp_path: Path):
    t_dir = tmp_path / "tables"
    f_dir = tmp_path / "figures"
    df = run_lob_bot_experiment(n_steps=500, horizon=5, seed=42, tables_dir=t_dir, figures_dir=f_dir)
    assert len(df) == 5
    assert set(df["bot_strategy"]) >= {"Baseline_Random_Bot", "LOB_Logistic_Raw_p50", "LOB_SmallMLP_Raw_p50"}
    assert (t_dir / "lob_microstructure_bot_benchmark.csv").is_file()
    assert (f_dir / "lob_microstructure_bot_demo.png").is_file()
