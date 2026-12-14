"""HOSE-compliant portfolio backtest engine with strict PIT and execution guards.

Design principles
-----------------
1. Zero look-ahead bias: Signals generated at `AFTER_MARKET_CLOSE_T` execute at
   the next trading session's `Open[t+1]`.
2. PIT Guardrail: Refuses to run when unverified fundamental columns/statuses
   are supplied unless explicitly overridden for exploratory inspection.
3. Vietnam HOSE market rules:
   - Long-only (no retail short selling; weights in [0, 1], sum <= 1).
   - T+2.5 settlement constraint: shares bought at session `s` cannot be sold
     until session `s + min_holding_sessions` (default `3` sessions).
   - Liquidity & ±7% price-limit proxy at `Open[t+1]` (`Volume == 0`, ceiling
     lock `Open >= prev_Close * 1.069`, floor lock `Open <= prev_Close * 0.931`).
   - Realistic Vietnam transaction costs (buy 15 bps, sell 25 bps incl. 10 bps
     transfer tax, plus configurable slippage).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


UNVERIFIED_PIT_MARKERS = {
    "UNVERIFIED",
    "BLOCKED",
    "MISSING_RELEASE_DATE",
    "STATUTORY_DEADLINE_CONSERVATIVE_PIT",
    "REVIEW_PILOT_13_NOT_BACKTEST",
}


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for HOSE-compliant portfolio simulation."""

    initial_capital: float = 1_000_000_000.0  # 1 tỷ VND
    buy_fee_bps: float = 15.0                 # 0.15% brokerage + exchange fee
    sell_fee_bps: float = 25.0                # 0.15% brokerage + 0.10% tax
    slippage_bps: float = 5.0                 # 0.05% per trade side
    min_holding_sessions: int = 3             # T+2.5 conservative daily bar rule
    enforce_hose_limits: bool = True
    hose_limit_threshold: float = 0.069       # ~7% ceiling/floor lock proxy
    allow_unverified_fundamentals: bool = False
    risk_free_rate_annual: float = 0.03       # 3%/year VN risk-free proxy


@dataclass
class BacktestResult:
    """Container for daily equity curve, trade ledger, and summary metrics."""

    daily_nav: pd.DataFrame
    trade_log: pd.DataFrame
    metrics: Dict[str, Any]


def enforce_pit_guardrail(
    market_df: pd.DataFrame,
    allow_unverified_fundamentals: bool = False,
) -> None:
    """Block backtesting if unverified fundamental data is attached."""
    if allow_unverified_fundamentals:
        return

    if "pit_eligible" in market_df.columns:
        elig = market_df["pit_eligible"].fillna(False).astype(bool)
        if not elig.all():
            raise ValueError(
                "PIT_BLOCKED: Input data contains rows with pit_eligible=False. "
                "Verify disclosure lineage first or use Track A (technical-only)."
            )

    if "pit_status" in market_df.columns:
        statuses = set(market_df["pit_status"].dropna().astype(str).unique())
        blocked = statuses & UNVERIFIED_PIT_MARKERS
        if blocked:
            raise ValueError(
                f"PIT_BLOCKED: Found unverified fundamental pit_status={sorted(blocked)}. "
                "Do not run official backtests with unverified fundamentals."
            )


def compute_performance_metrics(
    daily_nav: pd.DataFrame,
    trade_log: pd.DataFrame,
    initial_capital: float,
    risk_free_rate_annual: float = 0.03,
) -> Dict[str, Any]:
    """Compute standardized risk/return and trading-activity metrics."""
    if daily_nav.empty or len(daily_nav) < 2:
        return {
            "n_sessions": len(daily_nav),
            "total_return": 0.0,
            "cagr": 0.0,
            "ann_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown": 0.0,
            "calmar_ratio": 0.0,
            "benchmark_total_return": 0.0,
            "excess_return": 0.0,
            "information_ratio": 0.0,
            "n_executed_trades": 0,
            "n_skipped_orders": 0,
            "total_costs_pct": 0.0,
            "avg_daily_turnover": 0.0,
        }

    ret = daily_nav["portfolio_ret"].fillna(0.0).to_numpy(dtype=float)
    nav = daily_nav["nav"].to_numpy(dtype=float)
    n_sessions = len(daily_nav)
    years = n_sessions / 252.0

    total_return = float(nav[-1] / initial_capital - 1.0)
    cagr = float((nav[-1] / initial_capital) ** (1.0 / years) - 1.0) if years > 0 and nav[-1] > 0 else 0.0

    std_daily = float(np.std(ret, ddof=1)) if n_sessions > 1 else 0.0
    ann_vol = std_daily * np.sqrt(252.0)

    rf_daily = risk_free_rate_annual / 252.0
    excess_rf = ret - rf_daily
    sharpe = (float(np.mean(excess_rf)) / std_daily * np.sqrt(252.0)) if std_daily > 1e-12 else 0.0

    downside = np.minimum(excess_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (float(np.mean(excess_rf)) / downside_dev * np.sqrt(252.0)) if downside_dev > 1e-12 else 0.0

    running_max = np.maximum.accumulate(nav)
    drawdown = nav / np.where(running_max > 0, running_max, 1.0) - 1.0
    max_dd = float(np.min(drawdown))
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    bmk_ret = daily_nav["vni_ret"].fillna(0.0).to_numpy(dtype=float)
    bmk_nav = np.cumprod(1.0 + bmk_ret)
    bmk_total_ret = float(bmk_nav[-1] - 1.0)
    active_ret = ret - bmk_ret
    active_std = float(np.std(active_ret, ddof=1)) if n_sessions > 1 else 0.0
    info_ratio = (float(np.mean(active_ret)) / active_std * np.sqrt(252.0)) if active_std > 1e-12 else 0.0

    if trade_log.empty:
        n_exec = 0
        n_skip = 0
        total_costs_pct = 0.0
        avg_turnover = 0.0
    else:
        exec_trades = trade_log[trade_log["status"] == "EXECUTED"]
        n_exec = int(len(exec_trades))
        n_skip = int((trade_log["status"] != "EXECUTED").sum())
        total_costs_pct = float(exec_trades["cost_vnd"].sum() / initial_capital)
        total_notional = float(exec_trades["notional_vnd"].sum())
        avg_turnover = float(total_notional / (2.0 * float(np.mean(nav)) * n_sessions)) if n_sessions > 0 else 0.0

    return {
        "n_sessions": int(n_sessions),
        "total_return": total_return,
        "cagr": cagr,
        "ann_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "benchmark_total_return": bmk_total_ret,
        "excess_return": total_return - bmk_total_ret,
        "information_ratio": info_ratio,
        "n_executed_trades": n_exec,
        "n_skipped_orders": n_skip,
        "total_costs_pct": total_costs_pct,
        "avg_daily_turnover": avg_turnover,
    }


def run_backtest(
    market_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Simulate a daily HOSE-compliant portfolio from target weights.

    Args:
        market_df: Panel containing `date`, `ticker`, `Open`, `Close`, `Volume`, `VNI_Close`.
        signals_df: Decision table containing `date` (decision close `t`), `ticker`,
            and `target_weight` (long-only in `[0, 1]`, sum per date `<= 1.0`).
            Weights at decision date `t` are executed at `Open[t+1]`.
        config: Optional `BacktestConfig`.

    Returns:
        BacktestResult with `daily_nav`, `trade_log`, and `metrics`.
    """
    cfg = config or BacktestConfig()
    enforce_pit_guardrail(market_df, allow_unverified_fundamentals=cfg.allow_unverified_fundamentals)

    req_mkt = {"date", "ticker", "Open", "Close", "Volume", "VNI_Close"}
    missing_mkt = req_mkt - set(market_df.columns)
    if missing_mkt:
        raise ValueError(f"market_df missing columns: {sorted(missing_mkt)}")

    req_sig = {"date", "ticker", "target_weight"}
    missing_sig = req_sig - set(signals_df.columns)
    if missing_sig:
        raise ValueError(f"signals_df missing columns: {sorted(missing_sig)}")

    mkt = market_df.copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    if mkt.duplicated(["ticker", "date"]).any():
        raise ValueError("market_df contains duplicate (ticker, date) rows")

    sig = signals_df.copy()
    sig["date"] = pd.to_datetime(sig["date"]).dt.normalize()
    if sig.duplicated(["ticker", "date"]).any():
        raise ValueError("signals_df contains duplicate (ticker, date) rows")

    if (sig["target_weight"] < -1e-9).any():
        raise ValueError("Long-only violation: negative target_weight detected")
    weight_sums = sig.groupby("date")["target_weight"].sum()
    if (weight_sums > 1.0 + 1e-6).any():
        bad_date = weight_sums[weight_sums > 1.0 + 1e-6].index[0]
        raise ValueError(f"Sum of target_weight exceeds 1.0 on {bad_date.strftime('%Y-%m-%d')}")

    calendar = pd.DatetimeIndex(sorted(mkt["date"].unique()))
    if len(calendar) < 2:
        raise ValueError("Need at least 2 trading sessions to run backtest")

    tickers = sorted(mkt["ticker"].unique().tolist())

    # Build fast lookup matrices aligned to `calendar`
    open_mat = mkt.pivot(index="date", columns="ticker", values="Open").reindex(calendar)
    close_mat = mkt.pivot(index="date", columns="ticker", values="Close").reindex(calendar)
    vol_mat = mkt.pivot(index="date", columns="ticker", values="Volume").reindex(calendar)
    prev_close_mat = close_mat.ffill().shift(1)

    vni_close = (
        mkt[["date", "VNI_Close"]]
        .drop_duplicates("date")
        .set_index("date")["VNI_Close"]
        .astype(float)
        .reindex(calendar)
    )
    vni_ret_series = vni_close.pct_change(fill_method=None).fillna(0.0)

    # Map decision date t -> execution session t+1 (next trading session)
    decision_dates = set(sig["date"].unique())
    sig_lookup: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d, grp in sig.groupby("date"):
        sig_lookup[d] = dict(zip(grp["ticker"], grp["target_weight"].astype(float)))

    # Restrict simulation window to start at first decision date (if inside calendar)
    first_dec = min(decision_dates) if decision_dates else calendar[0]
    start_idx = int(np.searchsorted(calendar, first_dec))
    start_idx = max(0, min(start_idx, len(calendar) - 1))

    cash = float(cfg.initial_capital)
    lots: Dict[str, Deque[Tuple[int, float]]] = {t: deque() for t in tickers}
    last_known_close: Dict[str, float] = {}

    buy_cost_rate = (cfg.buy_fee_bps + cfg.slippage_bps) / 10_000.0
    sell_cost_rate = (cfg.sell_fee_bps + cfg.slippage_bps) / 10_000.0

    daily_records: List[Dict[str, Any]] = []
    trade_records: List[Dict[str, Any]] = []
    prev_nav = float(cfg.initial_capital)

    pending_weights: Optional[Dict[str, float]] = None
    pending_decision_date: Optional[pd.Timestamp] = None

    for idx in range(start_idx, len(calendar)):
        cur_date = calendar[idx]

        # Update last known close for valuation continuity across ticker gaps
        for t in tickers:
            c_val = close_mat.at[cur_date, t]
            if pd.notna(c_val) and c_val > 0:
                last_known_close[t] = float(c_val)

        # 1. Execute any pending signals from yesterday's close at today's Open
        if pending_weights is not None:
            # Estimate portfolio NAV at today's Open for target sizing
            open_prices: Dict[str, float] = {}
            equity_at_open = cash
            for t in tickers:
                sh = sum(qty for _, qty in lots[t])
                op = open_mat.at[cur_date, t]
                px_val = float(op) if (pd.notna(op) and op > 0) else last_known_close.get(t, np.nan)
                if pd.notna(op) and op > 0:
                    open_prices[t] = float(op)
                if sh > 0 and np.isfinite(px_val):
                    equity_at_open += sh * px_val

            # Compute desired share deltas
            sells: List[Tuple[str, float, float]] = []
            buys: List[Tuple[str, float, float]] = []

            for t in tickers:
                cur_shares = sum(qty for _, qty in lots[t])
                tgt_w = float(pending_weights.get(t, 0.0))

                if t not in open_prices:
                    if abs(tgt_w) > 1e-9 or cur_shares > 1e-9:
                        trade_records.append({
                            "decision_date": pending_decision_date,
                            "exec_date": cur_date,
                            "ticker": t,
                            "side": "REBALANCE",
                            "shares": 0.0,
                            "exec_price": np.nan,
                            "notional_vnd": 0.0,
                            "cost_vnd": 0.0,
                            "status": "SKIPPED_MISSING_QUOTE",
                        })
                    continue

                op_px = open_prices[t]
                vol_val = vol_mat.at[cur_date, t]
                prev_c = prev_close_mat.at[cur_date, t]

                desired_shares = (equity_at_open * tgt_w) / op_px if tgt_w > 1e-9 else 0.0
                delta = desired_shares - cur_shares

                if abs(delta) * op_px < 1.0:  # ignore sub-1-VND dust
                    continue

                if pd.isna(vol_val) or vol_val <= 0:
                    trade_records.append({
                        "decision_date": pending_decision_date,
                        "exec_date": cur_date,
                        "ticker": t,
                        "side": "BUY" if delta > 0 else "SELL",
                        "shares": abs(delta),
                        "exec_price": op_px,
                        "notional_vnd": 0.0,
                        "cost_vnd": 0.0,
                        "status": "SKIPPED_ZERO_VOLUME",
                    })
                    continue

                if delta < 0:
                    if cfg.enforce_hose_limits and pd.notna(prev_c) and prev_c > 0:
                        if op_px <= prev_c * (1.0 - cfg.hose_limit_threshold):
                            trade_records.append({
                                "decision_date": pending_decision_date,
                                "exec_date": cur_date,
                                "ticker": t,
                                "side": "SELL",
                                "shares": abs(delta),
                                "exec_price": op_px,
                                "notional_vnd": 0.0,
                                "cost_vnd": 0.0,
                                "status": "SKIPPED_FLOOR_LOCK",
                            })
                            continue
                    sells.append((t, abs(delta), op_px))
                else:
                    if cfg.enforce_hose_limits and pd.notna(prev_c) and prev_c > 0:
                        if op_px >= prev_c * (1.0 + cfg.hose_limit_threshold):
                            trade_records.append({
                                "decision_date": pending_decision_date,
                                "exec_date": cur_date,
                                "ticker": t,
                                "side": "BUY",
                                "shares": delta,
                                "exec_price": op_px,
                                "notional_vnd": 0.0,
                                "cost_vnd": 0.0,
                                "status": "SKIPPED_CEILING_LOCK",
                            })
                            continue
                    buys.append((t, delta, op_px))

            # Execute sells first (respecting T+2.5 settlement FIFO lots)
            for t, req_sell, op_px in sells:
                sold = 0.0
                rem = req_sell
                kept_lots: Deque[Tuple[int, float]] = deque()
                blocked_qty = 0.0

                while lots[t]:
                    buy_idx, qty = lots[t].popleft()
                    if idx - buy_idx >= cfg.min_holding_sessions:
                        if rem > 0:
                            take = min(qty, rem)
                            sold += take
                            rem -= take
                            leftover = qty - take
                            if leftover > 1e-9:
                                kept_lots.append((buy_idx, leftover))
                        else:
                            kept_lots.append((buy_idx, qty))
                    else:
                        kept_lots.append((buy_idx, qty))
                        if rem > 0:
                            blocked_qty += min(qty, rem)

                lots[t] = kept_lots

                if sold > 1e-9:
                    notional = sold * op_px
                    cost = notional * sell_cost_rate
                    cash += notional - cost
                    trade_records.append({
                        "decision_date": pending_decision_date,
                        "exec_date": cur_date,
                        "ticker": t,
                        "side": "SELL",
                        "shares": sold,
                        "exec_price": op_px,
                        "notional_vnd": notional,
                        "cost_vnd": cost,
                        "status": "EXECUTED",
                    })
                if blocked_qty > 1e-9 and rem > 1e-9:
                    trade_records.append({
                        "decision_date": pending_decision_date,
                        "exec_date": cur_date,
                        "ticker": t,
                        "side": "SELL",
                        "shares": min(rem, blocked_qty),
                        "exec_price": op_px,
                        "notional_vnd": 0.0,
                        "cost_vnd": 0.0,
                        "status": "DEFERRED_T_PLUS_2_5",
                    })

            # Execute buys bounded by available cash
            total_buy_cash_needed = sum(qty * px * (1.0 + buy_cost_rate) for _, qty, px in buys)
            scale = 1.0
            if total_buy_cash_needed > cash and total_buy_cash_needed > 0:
                scale = max(0.0, cash / total_buy_cash_needed)

            for t, req_buy, op_px in buys:
                buy_shares = req_buy * scale
                if buy_shares * op_px < 1.0:
                    continue
                notional = buy_shares * op_px
                cost = notional * buy_cost_rate
                cash -= notional + cost
                lots[t].append((idx, buy_shares))
                trade_records.append({
                    "decision_date": pending_decision_date,
                    "exec_date": cur_date,
                    "ticker": t,
                    "side": "BUY",
                    "shares": buy_shares,
                    "exec_price": op_px,
                    "notional_vnd": notional,
                    "cost_vnd": cost,
                    "status": "EXECUTED",
                })

            pending_weights = None
            pending_decision_date = None

        # 2. Mark-to-market at today's Close
        holdings_value = 0.0
        for t in tickers:
            sh = sum(qty for _, qty in lots[t])
            if sh > 0 and t in last_known_close:
                holdings_value += sh * last_known_close[t]

        nav = cash + holdings_value
        port_ret = (nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        prev_nav = nav

        daily_records.append({
            "date": cur_date,
            "cash": cash,
            "holdings_value": holdings_value,
            "nav": nav,
            "portfolio_ret": port_ret,
            "vni_ret": float(vni_ret_series.at[cur_date]),
            "equity_weight": holdings_value / nav if nav > 0 else 0.0,
        })

        # 3. Queue today's close signal for tomorrow's Open
        if cur_date in sig_lookup:
            pending_weights = sig_lookup[cur_date]
            pending_decision_date = cur_date

    daily_nav = pd.DataFrame(daily_records)
    trade_log = pd.DataFrame(
        trade_records,
        columns=[
            "decision_date", "exec_date", "ticker", "side",
            "shares", "exec_price", "notional_vnd", "cost_vnd", "status",
        ],
    )
    metrics = compute_performance_metrics(
        daily_nav=daily_nav,
        trade_log=trade_log,
        initial_capital=cfg.initial_capital,
        risk_free_rate_annual=cfg.risk_free_rate_annual,
    )
    return BacktestResult(daily_nav=daily_nav, trade_log=trade_log, metrics=metrics)
