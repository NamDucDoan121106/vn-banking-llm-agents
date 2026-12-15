"""HOSE-Calibrated Limit Order Book Execution Realism & Capital Capacity Stress Test.

Replays real HOSE strategy weights (`M5_rule` on 1,172 OOS sessions and
`M5_llm_v2_pit31` on 60 rebalance dates) through a calibrated HOSE Price-Time
Priority `LimitOrderBook` respecting:
- Real unit scaling (`technical_features_v1_1.parquet` prices * 1,000 -> VND).
- HOSE tick sizes (`10 / 50 / 100 VND`), ±7% ceiling/floor locks, and 100-share lots.
- FIFO T+2.5 settlement lots (`min_holding_sessions=3`) and explicit VN fees.
- Realistic opening book depth (~2.5% of session volume across 5 price ticks) to
  measure endogenous slippage, partial fills, implementation shortfall, and capacity
  across `1B -> 5B -> 20B -> 50B VND`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.backtest.engine import BacktestConfig, enforce_pit_guardrail, run_backtest
from src.exchange.order_book import (
    InventoryLedger,
    LimitOrderBook,
    OrderBookSnapshot,
    hose_price_limits,
    hose_tick_size,
    round_to_hose_lot,
    round_to_hose_tick,
)
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("hose_lob_exec")

PRICE_SCALE_TO_VND = 1000.0
DEFAULT_DEPTH_WEIGHTS = (0.12, 0.18, 0.22, 0.24, 0.24)


def build_calibrated_hose_book(
    ticker: str,
    open_vnd: float,
    high_vnd: float,
    low_vnd: float,
    prev_close_vnd: Optional[float],
    daily_volume_shares: float,
    opening_book_vol_fraction: float = 0.06,
    n_levels: int = 5,
    session_idx: int = 0,
    hedge_limit_threshold: float = 0.069,
) -> Tuple[LimitOrderBook, str]:
    """Construct a calibrated opening HOSE Limit Order Book for one ticker/session."""
    book = LimitOrderBook(ticker=ticker)
    if not (np.isfinite(open_vnd) and open_vnd > 0 and np.isfinite(daily_volume_shares) and daily_volume_shares > 0):
        return book, "EMPTY_NO_LIQUIDITY"

    ref_px = float(prev_close_vnd) if (prev_close_vnd is not None and np.isfinite(prev_close_vnd) and prev_close_vnd > 0) else float(open_vnd)
    floor_px, ceil_px = hose_price_limits(ref_px)

    ceiling_locked = prev_close_vnd is not None and np.isfinite(prev_close_vnd) and open_vnd >= prev_close_vnd * (1.0 + hedge_limit_threshold)
    floor_locked = prev_close_vnd is not None and np.isfinite(prev_close_vnd) and open_vnd <= prev_close_vnd * (1.0 - hedge_limit_threshold)

    hl_range = max(0.0, float(high_vnd - low_vnd)) if (np.isfinite(high_vnd) and np.isfinite(low_vnd)) else 0.0
    anchor = round_to_hose_tick(open_vnd, side="nearest")
    tick_at_anchor = hose_tick_size(anchor)
    # VN30 banks typically quote at 1 HOSE tick spread around the open
    best_bid = round_to_hose_tick(max(floor_px, anchor - tick_at_anchor * 0.5), side="down")
    best_ask = round_to_hose_tick(min(ceil_px, best_bid + tick_at_anchor), side="up")
    if hl_range / max(anchor, 1.0) > 0.045 and not (ceiling_locked or floor_locked):
        best_ask = round_to_hose_tick(min(ceil_px, best_ask + tick_at_anchor), side="up")
    if best_bid >= best_ask and not (ceiling_locked or floor_locked):
        best_ask = round_to_hose_tick(min(ceil_px, best_bid + hose_tick_size(best_bid)), side="up")

    total_side_depth = max(100, round_to_hose_lot(float(daily_volume_shares) * float(opening_book_vol_fraction)))
    weights = np.array(DEFAULT_DEPTH_WEIGHTS[:n_levels], dtype=float)
    if len(weights) < n_levels:
        weights = np.ones(n_levels, dtype=float)
    weights = weights / weights.sum()

    # Populate bid ladder downward from best_bid
    if not floor_locked:
        px = best_bid
        for w in weights:
            qty = max(100, round_to_hose_lot(total_side_depth * float(w)))
            if px >= floor_px - 1e-9:
                book.submit_limit_order("BUY", px, qty, timestamp=session_idx, owner="LIQUIDITY", round_tick=True)
            step = hose_tick_size(max(10.0, px - 1.0))
            px = round_to_hose_tick(px - step, side="down")
            if px < floor_px:
                break

    # Populate ask ladder upward from best_ask
    if not ceiling_locked:
        px = best_ask
        for w in weights:
            qty = max(100, round_to_hose_lot(total_side_depth * float(w)))
            if px <= ceil_px + 1e-9:
                book.submit_limit_order("SELL", px, qty, timestamp=session_idx, owner="LIQUIDITY", round_tick=True)
            step = hose_tick_size(px)
            px = round_to_hose_tick(px + step, side="up")
            if px > ceil_px:
                break

    status = "CEILING_LOCKED" if ceiling_locked else ("FLOOR_LOCKED" if floor_locked else "OPEN")
    return book, status


def run_hose_lob_backtest(
    market_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    initial_capital_vnd: float = 1_000_000_000.0,
    buy_fee_bps: float = 15.0,
    sell_fee_bps: float = 25.0,
    min_holding_sessions: int = 3,
    opening_book_vol_fraction: float = 0.06,
    price_scale_to_vnd: float = PRICE_SCALE_TO_VND,
    risk_free_rate_annual: float = 0.03,
) -> Dict[str, Any]:
    """Simulate a portfolio through daily calibrated HOSE Limit Order Books."""
    enforce_pit_guardrail(market_df, allow_unverified_fundamentals=False)

    mkt = market_df.copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    sig = signals_df.copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()

    calendar = pd.DatetimeIndex(sorted(mkt["date"].unique()))
    tickers = sorted(mkt["ticker"].unique().tolist())

    open_mat = mkt.pivot(index="date", columns="ticker", values="Open").reindex(calendar) * price_scale_to_vnd
    close_mat = mkt.pivot(index="date", columns="ticker", values="Close").reindex(calendar) * price_scale_to_vnd
    high_mat = (
        mkt.pivot(index="date", columns="ticker", values="High").reindex(calendar) * price_scale_to_vnd
        if "High" in mkt.columns
        else close_mat
    )
    low_mat = (
        mkt.pivot(index="date", columns="ticker", values="Low").reindex(calendar) * price_scale_to_vnd
        if "Low" in mkt.columns
        else close_mat
    )
    vol_mat = mkt.pivot(index="date", columns="ticker", values="Volume").reindex(calendar)
    prev_close_mat = close_mat.ffill().shift(1)

    vni_close = (
        mkt[["date", "VNI_Close"]]
        .drop_duplicates("date")
        .set_index("date")["VNI_Close"]
        .astype(float)
        .reindex(calendar)
    )
    vni_ret_s = vni_close.pct_change(fill_method=None).fillna(0.0)

    sig_lookup: Dict[pd.Timestamp, Dict[str, float]] = {
        d: dict(zip(grp["ticker"], grp["target_weight"].astype(float)))
        for d, grp in sig.groupby("date")
    }
    first_dec = min(sig_lookup.keys()) if sig_lookup else calendar[0]
    start_idx = max(0, min(int(np.searchsorted(calendar, first_dec)), len(calendar) - 1))

    ledger = InventoryLedger(initial_cash_vnd=initial_capital_vnd, min_holding_sessions=min_holding_sessions)
    buy_fee_rate = buy_fee_bps / 10_000.0
    sell_fee_rate = sell_fee_bps / 10_000.0

    last_known_close: Dict[str, float] = {}
    pending_weights: Optional[Dict[str, float]] = None

    nav_list: List[float] = []
    vni_rets: List[float] = []
    exposures: List[float] = []

    n_orders_submitted = 0
    n_partial_or_unfilled = 0
    total_intended_shares = 0
    total_filled_shares = 0
    total_filled_notional = 0.0
    slippage_bps_weighted_sum = 0.0

    prev_nav = float(initial_capital_vnd)

    for idx in range(start_idx, len(calendar)):
        cur_date = calendar[idx]
        for t in tickers:
            c_val = close_mat.at[cur_date, t]
            if pd.notna(c_val) and c_val > 0:
                last_known_close[t] = float(c_val)

        if pending_weights is not None:
            open_marks: Dict[str, float] = {}
            for t in tickers:
                op = open_mat.at[cur_date, t]
                open_marks[t] = float(op) if (pd.notna(op) and op > 0) else last_known_close.get(t, 0.0)
            eq_open = ledger.equity_vnd(open_marks)

            sell_cmds: List[Tuple[str, int, float]] = []
            buy_cmds: List[Tuple[str, int, float]] = []

            for t in tickers:
                op = open_mat.at[cur_date, t]
                if pd.isna(op) or op <= 0:
                    continue
                op_vnd = float(op)
                cur_sh = ledger.position_qty(t)
                tgt_w = float(pending_weights.get(t, 0.0))
                desired_sh = round_to_hose_lot((eq_open * tgt_w) / op_vnd) if tgt_w > 1e-9 else 0
                delta_sh = desired_sh - cur_sh
                if delta_sh < -99:
                    sellable = round_to_hose_lot(ledger.sellable_qty(t, idx))
                    req_sell = min(abs(delta_sh), sellable)
                    if req_sell >= 100:
                        sell_cmds.append((t, req_sell, op_vnd))
                elif delta_sh >= 100:
                    buy_cmds.append((t, delta_sh, op_vnd))

            # Execute sells first through calibrated HOSE book
            for t, req_sh, op_vnd in sell_cmds:
                hi = float(high_mat.at[cur_date, t]) if pd.notna(high_mat.at[cur_date, t]) else op_vnd
                lo = float(low_mat.at[cur_date, t]) if pd.notna(low_mat.at[cur_date, t]) else op_vnd
                pc = float(prev_close_mat.at[cur_date, t]) if pd.notna(prev_close_mat.at[cur_date, t]) else None
                vol = float(vol_mat.at[cur_date, t]) if pd.notna(vol_mat.at[cur_date, t]) else 0.0

                book, _ = build_calibrated_hose_book(
                    ticker=t, open_vnd=op_vnd, high_vnd=hi, low_vnd=lo,
                    prev_close_vnd=pc, daily_volume_shares=vol,
                    opening_book_vol_fraction=opening_book_vol_fraction,
                    session_idx=idx,
                )
                n_orders_submitted += 1
                total_intended_shares += req_sh
                fills = book.submit_market_order("SELL", req_sh, timestamp=idx, owner="BOT")
                filled_qty, filled_notional, _ = ledger.record_sell(t, fills, session_idx=idx, fee_rate=sell_fee_rate)
                total_filled_shares += filled_qty
                total_filled_notional += filled_notional
                if filled_qty < req_sh:
                    n_partial_or_unfilled += 1
                if filled_qty > 0:
                    vwap = filled_notional / filled_qty
                    slip_bps = max(0.0, (op_vnd - vwap) / op_vnd * 10_000.0)
                    slippage_bps_weighted_sum += slip_bps * filled_notional

            # Execute buys from available cash through calibrated HOSE book
            for t, req_sh, op_vnd in buy_cmds:
                hi = float(high_mat.at[cur_date, t]) if pd.notna(high_mat.at[cur_date, t]) else op_vnd
                lo = float(low_mat.at[cur_date, t]) if pd.notna(low_mat.at[cur_date, t]) else op_vnd
                pc = float(prev_close_mat.at[cur_date, t]) if pd.notna(prev_close_mat.at[cur_date, t]) else None
                vol = float(vol_mat.at[cur_date, t]) if pd.notna(vol_mat.at[cur_date, t]) else 0.0

                book, _ = build_calibrated_hose_book(
                    ticker=t, open_vnd=op_vnd, high_vnd=hi, low_vnd=lo,
                    prev_close_vnd=pc, daily_volume_shares=vol,
                    opening_book_vol_fraction=opening_book_vol_fraction,
                    session_idx=idx,
                )
                max_afford = round_to_hose_lot(ledger.cash_vnd / (op_vnd * (1.0 + buy_fee_rate) * 1.02))
                adj_sh = min(req_sh, max_afford)
                if adj_sh < 100:
                    continue
                n_orders_submitted += 1
                total_intended_shares += adj_sh
                fills = book.submit_market_order("BUY", adj_sh, timestamp=idx, owner="BOT")
                filled_qty, filled_notional, _ = ledger.record_buy(t, fills, session_idx=idx, fee_rate=buy_fee_rate)
                total_filled_shares += filled_qty
                total_filled_notional += filled_notional
                if filled_qty < adj_sh:
                    n_partial_or_unfilled += 1
                if filled_qty > 0:
                    vwap = filled_notional / filled_qty
                    slip_bps = max(0.0, (vwap - op_vnd) / op_vnd * 10_000.0)
                    slippage_bps_weighted_sum += slip_bps * filled_notional

            pending_weights = None

        close_marks = {t: last_known_close.get(t, 0.0) for t in tickers}
        eq_close = ledger.equity_vnd(close_marks)
        inv_close = ledger.inventory_value_vnd(close_marks)
        nav_list.append(eq_close)
        vni_rets.append(float(vni_ret_s.at[cur_date]))
        exposures.append(inv_close / eq_close if eq_close > 0 else 0.0)

        if cur_date in sig_lookup:
            pending_weights = sig_lookup[cur_date]

    nav_arr = np.asarray(nav_list, dtype=float)
    n_sessions = len(nav_arr)
    rets = np.zeros(n_sessions, dtype=float)
    if n_sessions > 1:
        rets[1:] = nav_arr[1:] / nav_arr[:-1] - 1.0

    total_return = float(nav_arr[-1] / initial_capital_vnd - 1.0)
    years = n_sessions / 252.0
    cagr = float((nav_arr[-1] / initial_capital_vnd) ** (1.0 / years) - 1.0) if (years > 0 and nav_arr[-1] > 0) else 0.0
    std_d = float(np.std(rets, ddof=1)) if n_sessions > 1 else 0.0
    rf_d = risk_free_rate_annual / 252.0
    sharpe = (float(np.mean(rets - rf_d)) / std_d * np.sqrt(252.0)) if std_d > 1e-12 else 0.0
    running_max = np.maximum.accumulate(nav_arr)
    max_dd = float(np.min(nav_arr / np.where(running_max > 0, running_max, 1.0) - 1.0))

    bmk_tot = float(np.prod(1.0 + np.asarray(vni_rets[1:], dtype=float)) - 1.0) if n_sessions > 1 else 0.0
    eff_slip_bps = (slippage_bps_weighted_sum / total_filled_notional) if total_filled_notional > 0 else 0.0
    fill_rate_pct = (total_filled_shares / total_intended_shares * 100.0) if total_intended_shares > 0 else 100.0
    partial_rate_pct = (n_partial_or_unfilled / n_orders_submitted * 100.0) if n_orders_submitted > 0 else 0.0

    final_close_marks = {t: last_known_close.get(t, 0.0) for t in tickers}
    return {
        "n_sessions": int(n_sessions),
        "initial_capital_bn_vnd": round(initial_capital_vnd / 1e9, 2),
        "total_return": total_return,
        "cagr": cagr,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "excess_return": total_return - bmk_tot,
        "avg_equity_exposure": float(np.mean(exposures)) if exposures else 0.0,
        "n_orders_submitted": int(n_orders_submitted),
        "fill_rate_pct": round(fill_rate_pct, 2),
        "partial_or_unfilled_pct": round(partial_rate_pct, 2),
        "eff_lob_slippage_bps": round(eff_slip_bps, 2),
        "total_fees_pct": float(ledger.total_fees_vnd / initial_capital_vnd),
        "realized_pnl_vnd": float(ledger.realized_pnl_vnd),
        "unrealized_pnl_vnd": float(ledger.unrealized_pnl_vnd(final_close_marks)),
    }


def _save_hose_lob_demo_figure(
    tech_panel: pd.DataFrame,
    decisions_llm: pd.DataFrame,
    stress_df: pd.DataFrame,
    out_path: Path,
    sample_ticker: str = "TCB",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Panel 1: Real HOSE Candlestick Chart + BUY/REDUCE LLM markers
        sub = tech_panel[tech_panel["ticker"] == sample_ticker].sort_values("date").tail(60).reset_index(drop=True)
        x = np.arange(len(sub))
        for i, row in sub.iterrows():
            op = float(row["Open"]) * PRICE_SCALE_TO_VND
            cl = float(row["Close"]) * PRICE_SCALE_TO_VND
            hi = float(row["High"]) * PRICE_SCALE_TO_VND
            lo = float(row["Low"]) * PRICE_SCALE_TO_VND
            col = "#27ae60" if cl >= op else "#c0392b"
            axes[0].plot([i, i], [lo, hi], color=col, linewidth=1.0)
            axes[0].bar(i, max(abs(cl - op), 40.0), bottom=min(op, cl), width=0.58, color=col, alpha=0.88)

        if not decisions_llm.empty:
            dec_sub = decisions_llm[decisions_llm["ticker"] == sample_ticker].copy()
            dec_sub["date"] = pd.to_datetime(dec_sub["date"]).dt.normalize()
            merged_sig = sub.merge(dec_sub[["date", "judge_action"]], on="date", how="inner")
            for idx_s, r in merged_sig.iterrows():
                pos_list = sub.index[sub["date"] == r["date"]].tolist()
                if not pos_list:
                    continue
                xp = pos_list[0]
                if r["judge_action"] == "BUY":
                    axes[0].scatter(xp, float(r["Low"]) * PRICE_SCALE_TO_VND * 0.988, marker="^", s=65, color="#0b5394", zorder=5)
                elif r["judge_action"] == "REDUCE":
                    axes[0].scatter(xp, float(r["High"]) * PRICE_SCALE_TO_VND * 1.012, marker="v", s=65, color="#8e44ad", zorder=5)

        axes[0].set_title(f"Real HOSE Candles: {sample_ticker} + LLM Signals (Last 60 Sessions)")
        axes[0].set_xlabel("Session Index")
        axes[0].set_ylabel("Price (VND)")
        axes[0].grid(alpha=0.25)

        # Panel 2: HOSE LOB Depth Chart on last session of sample_ticker
        if not sub.empty:
            last_r = sub.iloc[-1]
            prev_c = float(sub.iloc[-2]["Close"]) * PRICE_SCALE_TO_VND if len(sub) > 1 else None
            book, _ = build_calibrated_hose_book(
                ticker=sample_ticker,
                open_vnd=float(last_r["Open"]) * PRICE_SCALE_TO_VND,
                high_vnd=float(last_r["High"]) * PRICE_SCALE_TO_VND,
                low_vnd=float(last_r["Low"]) * PRICE_SCALE_TO_VND,
                prev_close_vnd=prev_c,
                daily_volume_shares=float(last_r["Volume"]),
            )
            snap: OrderBookSnapshot = book.snapshot(levels=5)
            if snap.bid_levels:
                bp = [p for p, _ in snap.bid_levels]
                bc = np.cumsum([q for _, q in snap.bid_levels]) / 1000.0
                axes[1].step(bp, bc, where="pre", color="#27ae60", linewidth=2.0, label="Cumulative Bids")
                axes[1].fill_between(bp, 0, bc, step="pre", color="#27ae60", alpha=0.2)
            if snap.ask_levels:
                ap = [p for p, _ in snap.ask_levels]
                ac = np.cumsum([q for _, q in snap.ask_levels]) / 1000.0
                axes[1].step(ap, ac, where="post", color="#c0392b", linewidth=2.0, label="Cumulative Asks")
                axes[1].fill_between(ap, 0, ac, step="post", color="#c0392b", alpha=0.2)
            sp_txt = f"{snap.spread_bps:.1f} bps" if snap.spread_bps is not None else "Locked"
            axes[1].set_title(f"HOSE 5-Level LOB Depth ({sample_ticker} @ {last_r['date'].strftime('%Y-%m-%d')}, Spread={sp_txt})")
            axes[1].set_xlabel("Price (VND, HOSE Ticks)")
            axes[1].set_ylabel("Cumulative Depth (k shares)")
            axes[1].legend(loc="best", fontsize=8)
            axes[1].grid(alpha=0.25)

        # Panel 3: Capital Capacity & Market Impact across 1B -> 50B VND
        lob_only = stress_df[stress_df["engine"] == "HOSE_LOB_Engine"].copy()
        ax3 = axes[2]
        ax3_slip = ax3.twinx()
        for strat, col in [("M5_rule_full1172", "#1f77b4"), ("M5_llm_v2_pit31_60d", "#e67e22")]:
            s_sub = lob_only[lob_only["strategy"] == strat].sort_values("initial_capital_bn_vnd")
            if s_sub.empty:
                continue
            ax3.plot(s_sub["initial_capital_bn_vnd"], s_sub["sharpe_ratio"], marker="o", linewidth=2.0, color=col, label=f"{strat} Sharpe")
            ax3_slip.plot(s_sub["initial_capital_bn_vnd"], s_sub["eff_lob_slippage_bps"], marker="x", linestyle="--", linewidth=1.4, color=col, label=f"{strat} Slip (bps)")
        ax3.set_xscale("log")
        ax3.set_title("Capital Capacity & LOB Market Impact (1B -> 50B VND)")
        ax3.set_xlabel("Initial Capital (Billion VND, log scale)")
        ax3.set_ylabel("Net Sharpe Ratio")
        ax3_slip.set_ylabel("Effective Slippage (bps)")
        ax3.grid(alpha=0.25)
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3_slip.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="best", fontsize=7)

        fig.suptitle("HOSE Limit Order Book Realism: Candlesticks, Book Depth & Capital Capacity Stress Test", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save HOSE LOB demo figure: {exc}")


def run_hose_execution_stress_test(
    tech_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    capital_levels_vnd: Tuple[float, ...] = (1e9, 5e9, 20e9, 50e9),
) -> pd.DataFrame:
    """Compare flat-5bps backtest vs calibrated HOSE LOB execution across capital scales."""
    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    tech_df = tech_df.sort_values(["date", "ticker"]).reset_index(drop=True)

    configs: List[Tuple[str, Path]] = [
        ("M5_rule_full1172", out_tables / "multi_agent_decisions_m5.csv"),
        ("M5_llm_v2_pit31_60d", out_tables / "multi_agent_decisions_m5_llm_v2_pit31.csv"),
    ]

    rows: List[Dict[str, Any]] = []
    llm_dec_df = pd.DataFrame()

    for label, dec_path in configs:
        if not dec_path.is_file():
            continue
        dec = pd.read_csv(dec_path, parse_dates=["date"])
        dec["date"] = pd.to_datetime(dec["date"]).dt.normalize()
        if "v2_pit31" in label:
            llm_dec_df = dec.copy()

        reb_dates = list(pd.DatetimeIndex(sorted(dec["date"].unique())))
        sig = allocate_weights_with_hysteresis(
            dec,
            rebalance_dates=reb_dates,
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=3,
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.22,
        )
        mkt_win = tech_df[tech_df["date"] >= reb_dates[0]][
            ["date", "ticker", "Open", "High", "Low", "Close", "Volume", "VNI_Close"]
        ].copy()

        # Naive Flat-5bps Baseline (1B VND reference)
        flat_res = run_backtest(mkt_win[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]], sig, BacktestConfig())
        m = flat_res.metrics
        rows.append({
            "strategy": label,
            "engine": "Flat_5bps_Baseline",
            "n_sessions": m["n_sessions"],
            "initial_capital_bn_vnd": 1.0,
            "total_return": m["total_return"],
            "cagr": m["cagr"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "excess_return": m["excess_return"],
            "avg_equity_exposure": np.nan,
            "n_orders_submitted": m["n_executed_trades"],
            "fill_rate_pct": 100.0,
            "partial_or_unfilled_pct": 0.0,
            "eff_lob_slippage_bps": 5.0,
            "total_fees_pct": m["total_costs_pct"],
            "realized_pnl_vnd": np.nan,
            "unrealized_pnl_vnd": np.nan,
        })

        for cap in capital_levels_vnd:
            lob_metrics = run_hose_lob_backtest(mkt_win, sig, initial_capital_vnd=cap)
            rows.append({
                "strategy": label,
                "engine": "HOSE_LOB_Engine",
                **lob_metrics,
            })

    out_df = pd.DataFrame(rows)
    out_csv = out_tables / "hose_lob_execution_stress_test.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    if not out_df.empty:
        _save_hose_lob_demo_figure(tech_df, llm_dec_df, out_df, out_figs / "hose_lob_execution_demo.png")
    logger.info(f"Saved HOSE LOB stress test -> {out_csv} ({len(out_df)} rows)")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HOSE LOB Execution Realism & Capacity Stress Test.")
    parser.parse_args()
    df = run_hose_execution_stress_test()
    cols = [
        "strategy", "engine", "initial_capital_bn_vnd", "total_return",
        "sharpe_ratio", "max_drawdown", "fill_rate_pct", "eff_lob_slippage_bps",
        "partial_or_unfilled_pct",
    ]
    print("\n=== HOSE LOB EXECUTION & CAPACITY STRESS TEST ===")
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
