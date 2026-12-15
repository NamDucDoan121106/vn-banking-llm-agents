"""Persistent HOSE Paper-Trading Account Engine (Calibrated LOB + FIFO T+2.5 Ledger).

Maintains an auditable simulated brokerage account in VND backed by the
calibrated HOSE Price-Time Priority `LimitOrderBook`:
- Configurable starting balance (default `500,000,000 VND`).
- Lot-100 board rounding, HOSE ticks (`10 / 50 / 100 VND`), ±7% ceiling/floor locks.
- FIFO T+2.5 holding enforcement (`min_holding_sessions = 3`) & Vietnam fees
  (`15 bps` buy, `25 bps` sell incl. 0.10% transfer tax).
- Full JSON account statement (`account_state.json`), trade-by-trade execution ledger
  (`trade_ledger.csv`), and daily mark-to-market equity curve (`daily_equity_curve.csv`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtest.engine import enforce_pit_guardrail
from src.exchange.execution_sim import PRICE_SCALE_TO_VND, build_calibrated_hose_book
from src.exchange.order_book import InventoryLedger, round_to_hose_lot


@dataclass(frozen=True)
class PaperAccountConfig:
    """Configuration for a realistic HOSE paper-trading account."""

    account_name: str = "M6_SelfLearning_Bot"
    initial_capital_vnd: float = 500_000_000.0
    buy_fee_bps: float = 15.0
    sell_fee_bps: float = 25.0
    min_holding_sessions: int = 3
    opening_book_vol_fraction: float = 0.06
    price_scale_to_vnd: float = PRICE_SCALE_TO_VND
    risk_free_rate_annual: float = 0.03


@dataclass
class PaperAccountResult:
    """Complete paper-trading statement, trade ledger, and daily equity curve."""

    account_state: Dict[str, Any]
    trade_ledger_df: pd.DataFrame
    daily_equity_df: pd.DataFrame


def run_paper_account_simulation(
    market_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: Optional[PaperAccountConfig] = None,
    decisions_df: Optional[pd.DataFrame] = None,
) -> PaperAccountResult:
    """Simulate a persistent HOSE paper account over an out-of-sample period."""
    cfg = config or PaperAccountConfig()
    enforce_pit_guardrail(market_df, allow_unverified_fundamentals=False)

    mkt = market_df.copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    sig = signals_df.copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()

    calendar = pd.DatetimeIndex(sorted(mkt["date"].unique()))
    tickers = sorted(mkt["ticker"].unique().tolist())

    scale = float(cfg.price_scale_to_vnd)
    open_mat = mkt.pivot(index="date", columns="ticker", values="Open").reindex(calendar) * scale
    close_mat = mkt.pivot(index="date", columns="ticker", values="Close").reindex(calendar) * scale
    high_mat = (
        mkt.pivot(index="date", columns="ticker", values="High").reindex(calendar) * scale
        if "High" in mkt.columns
        else close_mat
    )
    low_mat = (
        mkt.pivot(index="date", columns="ticker", values="Low").reindex(calendar) * scale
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

    regime_by_date: Dict[pd.Timestamp, str] = {}
    if "market_regime" in mkt.columns:
        regime_by_date = (
            mkt[["date", "market_regime"]].drop_duplicates("date").set_index("date")["market_regime"].to_dict()
        )

    dec_lookup: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]] = {}
    if decisions_df is not None and not decisions_df.empty:
        d_cp = decisions_df.copy()
        d_cp["date"] = pd.to_datetime(d_cp["date"]).dt.normalize()
        for _, r in d_cp.iterrows():
            dec_lookup[(r["date"], str(r["ticker"]))] = {
                "bot_action": str(r.get("judge_action", "")),
                "bot_score": float(r["judge_score"]) if pd.notna(r.get("judge_score")) else np.nan,
                "bot_rationale": str(r.get("rationale", "")) if pd.notna(r.get("rationale")) else "",
            }

    sig_lookup: Dict[pd.Timestamp, Dict[str, float]] = {
        d: dict(zip(grp["ticker"], grp["target_weight"].astype(float)))
        for d, grp in sig.groupby("date")
    }
    first_dec = min(sig_lookup.keys()) if sig_lookup else calendar[0]
    start_idx = max(0, min(int(np.searchsorted(calendar, first_dec)), len(calendar) - 1))

    ledger = InventoryLedger(
        initial_cash_vnd=cfg.initial_capital_vnd,
        min_holding_sessions=cfg.min_holding_sessions,
    )
    buy_fee_rate = cfg.buy_fee_bps / 10_000.0
    sell_fee_rate = cfg.sell_fee_bps / 10_000.0

    last_known_close: Dict[str, float] = {}
    pending_weights: Optional[Dict[str, float]] = None
    pending_dec_date: Optional[pd.Timestamp] = None

    equity_rows: List[Dict[str, Any]] = []
    ledger_rows: List[Dict[str, Any]] = []
    running_peak_nav = float(cfg.initial_capital_vnd)

    total_filled_notional = 0.0
    slippage_weighted_sum = 0.0

    for idx in range(start_idx, len(calendar)):
        cur_date = calendar[idx]
        for t in tickers:
            c_val = close_mat.at[cur_date, t]
            if pd.notna(c_val) and c_val > 0:
                last_known_close[t] = float(c_val)

        if pending_weights is not None and pending_dec_date is not None:
            open_marks = {
                t: float(open_mat.at[cur_date, t])
                if (pd.notna(open_mat.at[cur_date, t]) and open_mat.at[cur_date, t] > 0)
                else last_known_close.get(t, 0.0)
                for t in tickers
            }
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

            def _exec_side(side: str, cmds: List[Tuple[str, int, float]]) -> None:
                nonlocal total_filled_notional, slippage_weighted_sum
                for t, req_sh, op_vnd in cmds:
                    hi = float(high_mat.at[cur_date, t]) if pd.notna(high_mat.at[cur_date, t]) else op_vnd
                    lo = float(low_mat.at[cur_date, t]) if pd.notna(low_mat.at[cur_date, t]) else op_vnd
                    pc = float(prev_close_mat.at[cur_date, t]) if pd.notna(prev_close_mat.at[cur_date, t]) else None
                    vol = float(vol_mat.at[cur_date, t]) if pd.notna(vol_mat.at[cur_date, t]) else 0.0
                    book, _ = build_calibrated_hose_book(
                        ticker=t, open_vnd=op_vnd, high_vnd=hi, low_vnd=lo,
                        prev_close_vnd=pc, daily_volume_shares=vol,
                        opening_book_vol_fraction=cfg.opening_book_vol_fraction,
                        session_idx=idx,
                    )
                    qty_to_send = req_sh
                    if side == "BUY":
                        max_aff = round_to_hose_lot(ledger.cash_vnd / (op_vnd * (1.0 + buy_fee_rate) * 1.02))
                        qty_to_send = min(req_sh, max_aff)
                    if qty_to_send < 100:
                        continue

                    fills = book.submit_market_order(side, qty_to_send, timestamp=idx, owner=cfg.account_name)
                    pnl_before = ledger.realized_pnl_vnd
                    if side == "SELL":
                        filled_qty, filled_notional, fee = ledger.record_sell(
                            t, fills, session_idx=idx, fee_rate=sell_fee_rate
                        )
                    else:
                        filled_qty, filled_notional, fee = ledger.record_buy(
                            t, fills, session_idx=idx, fee_rate=buy_fee_rate
                        )
                    if filled_qty <= 0:
                        continue

                    vwap = filled_notional / filled_qty
                    slip_bps = (
                        max(0.0, (op_vnd - vwap) / op_vnd * 10_000.0)
                        if side == "SELL"
                        else max(0.0, (vwap - op_vnd) / op_vnd * 10_000.0)
                    )
                    total_filled_notional += filled_notional
                    slippage_weighted_sum += slip_bps * filled_notional

                    meta = dec_lookup.get((pending_dec_date, t), {})
                    ledger_rows.append({
                        "decision_date": pending_dec_date.strftime("%Y-%m-%d"),
                        "exec_date": cur_date.strftime("%Y-%m-%d"),
                        "ticker": t,
                        "side": side,
                        "shares": int(filled_qty),
                        "open_ref_vnd": round(op_vnd, 2),
                        "fill_vwap_vnd": round(vwap, 2),
                        "slippage_bps": round(slip_bps, 2),
                        "gross_vnd": round(filled_notional, 2),
                        "fee_vnd": round(fee, 2),
                        "trade_realized_pnl_vnd": round(ledger.realized_pnl_vnd - pnl_before, 2),
                        "cash_after_vnd": round(ledger.cash_vnd, 2),
                        "bot_action": meta.get("bot_action", side),
                        "bot_score": meta.get("bot_score", np.nan),
                        "bot_rationale": meta.get("bot_rationale", ""),
                    })

            _exec_side("SELL", sell_cmds)
            _exec_side("BUY", buy_cmds)
            pending_weights = None
            pending_dec_date = None

        close_marks = {t: last_known_close.get(t, 0.0) for t in tickers}
        stock_val = ledger.inventory_value_vnd(close_marks)
        nav = ledger.cash_vnd + stock_val
        running_peak_nav = max(running_peak_nav, nav)
        cum_ret_pct = (nav / cfg.initial_capital_vnd - 1.0) * 100.0
        dd_pct = (nav / running_peak_nav - 1.0) * 100.0 if running_peak_nav > 0 else 0.0

        equity_rows.append({
            "date": cur_date.strftime("%Y-%m-%d"),
            "cash_vnd": round(ledger.cash_vnd, 2),
            "stock_value_vnd": round(stock_val, 2),
            "nav_vnd": round(nav, 2),
            "cum_return_pct": round(cum_ret_pct, 4),
            "drawdown_pct": round(dd_pct, 4),
            "vni_ret": float(vni_ret_s.at[cur_date]),
            "market_regime": str(regime_by_date.get(cur_date, "UNKNOWN")),
        })

        if cur_date in sig_lookup:
            pending_weights = sig_lookup[cur_date]
            pending_dec_date = cur_date

    eq_df = pd.DataFrame(equity_rows)
    ledger_df = pd.DataFrame(ledger_rows)

    nav_arr = eq_df["nav_vnd"].to_numpy(dtype=float) if not eq_df.empty else np.array([cfg.initial_capital_vnd])
    n_sessions = len(nav_arr)
    rets = np.zeros(n_sessions, dtype=float)
    if n_sessions > 1:
        rets[1:] = nav_arr[1:] / nav_arr[:-1] - 1.0

    ending_nav = float(nav_arr[-1])
    net_profit = ending_nav - float(cfg.initial_capital_vnd)
    total_ret = ending_nav / float(cfg.initial_capital_vnd) - 1.0
    years = n_sessions / 252.0
    cagr = ((ending_nav / float(cfg.initial_capital_vnd)) ** (1.0 / years) - 1.0) if (years > 0 and ending_nav > 0) else 0.0
    std_d = float(np.std(rets, ddof=1)) if n_sessions > 1 else 0.0
    rf_d = cfg.risk_free_rate_annual / 252.0
    sharpe = (float(np.mean(rets - rf_d)) / std_d * np.sqrt(252.0)) if std_d > 1e-12 else 0.0
    max_dd = float(eq_df["drawdown_pct"].min() / 100.0) if not eq_df.empty else 0.0

    bmk_tot = float(np.prod(1.0 + eq_df["vni_ret"].to_numpy(dtype=float)[1:]) - 1.0) if n_sessions > 1 else 0.0

    # Open positions mark-to-market snapshot
    final_marks = {t: last_known_close.get(t, 0.0) for t in tickers}
    open_positions: List[Dict[str, Any]] = []
    for t in tickers:
        q_lots = ledger.lots.get(t)
        if not q_lots:
            continue
        tot_sh = sum(l.qty for l in q_lots)
        if tot_sh <= 0:
            continue
        tot_cost = sum(l.qty * l.cost_price_vnd for l in q_lots)
        avg_cost = tot_cost / tot_sh
        mkt_px = final_marks.get(t, avg_cost)
        mkt_val = tot_sh * mkt_px
        upnl = tot_sh * (mkt_px - avg_cost)
        open_positions.append({
            "ticker": t,
            "shares": int(tot_sh),
            "avg_cost_vnd": round(avg_cost, 2),
            "last_close_vnd": round(mkt_px, 2),
            "market_value_vnd": round(mkt_val, 2),
            "unrealized_pnl_vnd": round(upnl, 2),
            "unrealized_return_pct": round((mkt_px / avg_cost - 1.0) * 100.0, 2) if avg_cost > 0 else 0.0,
        })

    # Closed sell trade win rate & profit factor
    if not ledger_df.empty and (ledger_df["side"] == "SELL").any():
        sells_df = ledger_df[ledger_df["side"] == "SELL"]
        sell_pnls = sells_df["trade_realized_pnl_vnd"].to_numpy(dtype=float)
        n_sells = len(sell_pnls)
        wins = sell_pnls[sell_pnls > 0]
        losses = sell_pnls[sell_pnls < 0]
        win_rate_pct = float((sell_pnls > 0).mean() * 100.0)
        sum_wins = float(np.sum(wins)) if len(wins) > 0 else 0.0
        sum_losses = float(abs(np.sum(losses))) if len(losses) > 0 else 0.0
        profit_factor = (sum_wins / sum_losses) if sum_losses > 1e-6 else (99.0 if sum_wins > 0 else 0.0)
        avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    else:
        n_sells = 0
        win_rate_pct = 0.0
        profit_factor = 0.0
        avg_win = 0.0
        avg_loss = 0.0

    unrealized_pnl = ledger.unrealized_pnl_vnd(final_marks)
    eff_slip = (slippage_weighted_sum / total_filled_notional) if total_filled_notional > 0 else 0.0

    account_state: Dict[str, Any] = {
        "account_name": cfg.account_name,
        "start_date": eq_df["date"].iloc[0] if not eq_df.empty else "",
        "end_date": eq_df["date"].iloc[-1] if not eq_df.empty else "",
        "n_sessions": int(n_sessions),
        "initial_capital_vnd": round(float(cfg.initial_capital_vnd), 2),
        "ending_nav_vnd": round(ending_nav, 2),
        "cash_vnd": round(float(ledger.cash_vnd), 2),
        "stock_value_vnd": round(float(ledger.inventory_value_vnd(final_marks)), 2),
        "net_profit_vnd": round(net_profit, 2),
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "vnindex_return_pct": round(bmk_tot * 100.0, 2),
        "excess_return_pct": round((total_ret - bmk_tot) * 100.0, 2),
        "realized_pnl_vnd": round(float(ledger.realized_pnl_vnd), 2),
        "unrealized_pnl_vnd": round(float(unrealized_pnl), 2),
        "total_fees_vnd": round(float(ledger.total_fees_vnd), 2),
        "eff_slippage_bps": round(eff_slip, 2),
        "n_orders_executed": int(len(ledger_df)),
        "n_closed_sells": int(n_sells),
        "closed_sell_win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 3),
        "avg_win_vnd": round(avg_win, 2),
        "avg_loss_vnd": round(avg_loss, 2),
        "open_positions": open_positions,
    }

    return PaperAccountResult(
        account_state=account_state,
        trade_ledger_df=ledger_df,
        daily_equity_df=eq_df,
    )


def save_paper_account_artifacts(
    result: PaperAccountResult,
    out_dir: Path,
    prefix: str = "",
) -> Tuple[Path, Path, Path]:
    """Write `account_state.json`, `trade_ledger.csv`, and `daily_equity_curve.csv`."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    tag = f"_{prefix.strip()}" if prefix.strip() else ""

    state_p = target / f"account_state{tag}.json"
    ledger_p = target / f"trade_ledger{tag}.csv"
    eq_p = target / f"daily_equity_curve{tag}.csv"

    state_p.write_text(json.dumps(result.account_state, ensure_ascii=False, indent=2), encoding="utf-8")
    result.trade_ledger_df.to_csv(ledger_p, index=False, encoding="utf-8-sig")
    result.daily_equity_df.to_csv(eq_p, index=False, encoding="utf-8-sig")
    return state_p, ledger_p, eq_p
