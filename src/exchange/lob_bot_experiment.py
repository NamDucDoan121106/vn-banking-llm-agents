"""Standalone Microstructure Exchange & AI Order-Book Trading Bot Experiment.

Implements the exact 6-step pipeline & caveats from VolkanJS Part 3
("Build a stock exchange + an AI trading bot") under HOSE tick/lot rules:
1. Build a Price-Time Priority `LimitOrderBook`.
2. Populate it with market makers + drifting informed/noise traders.
3. Render simulated OHLC candles and Order Book depth charts.
4. Extract real-time order-book microstructure features (`spread_bps`, `obi_l1`,
   `obi_l3`, `obi_l5`, `depth_ratio`, `recent_trade_flow_5`, `mid_ret_1`,
   `mid_ret_5`, `mid_vol_10`).
5. Train `LogisticRegression` and a small neural network (`MLPClassifier(32, 16)`)
   strictly chronologically (70% train, 5-step purge gap, 30% unseen OOS test).
6. Trade live against the simulated order book (crossing the spread + 15 bps fee +
   ±500 share inventory cap) and track realized/unrealized PnL vs directional
   accuracy honestly — demonstrating why ~55% accuracy can still lose money.

Kept strictly isolated in `src/exchange/lob_bot_experiment.py` so simulated
microstructure data never contaminates real HOSE BM02 backtests.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.exchange.order_book import (
    LimitOrderBook,
    OrderBookSnapshot,
    hose_tick_size,
    round_to_hose_tick,
)
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, TABLES_DIR

logger = setup_logger("lob_bot_experiment")

LOB_FEATURE_COLS = [
    "spread_bps",
    "obi_l1",
    "obi_l3",
    "obi_l5",
    "depth_ratio",
    "recent_trade_flow_5",
    "mid_ret_1",
    "mid_ret_5",
    "mid_vol_10",
]


def _simulate_exchange_stream(
    n_steps: int = 4000,
    seed: int = 42,
    initial_fair_vnd: float = 50_000.0,
) -> Tuple[pd.DataFrame, List[OrderBookSnapshot]]:
    """Simulate an order-driven exchange with market makers & informed/noise flow."""
    rng = np.random.default_rng(seed)
    fair = float(initial_fair_vnd)
    latent_drift = 0.0
    signed_flows: List[float] = []
    mid_hist: List[float] = []

    rows: List[Dict[str, Any]] = []
    snapshots: List[OrderBookSnapshot] = []
    book = LimitOrderBook(ticker="SIM_BANK")

    for t in range(n_steps):
        # Persistent latent microstructure drift + fundamental innovation
        latent_drift = 0.72 * latent_drift + float(rng.normal(0.0, 28.0))
        fair = max(10_000.0, fair + latent_drift + float(rng.normal(0.0, 45.0)))

        # Refresh resting market-maker quotes around current latent fair value
        book.clear()
        tick = hose_tick_size(fair)
        # Informed MM shades depth asymmetrically with latent drift, creating OBI signal
        skew = float(np.clip(latent_drift / 60.0, -0.55, 0.55))
        best_bid = round_to_hose_tick(fair - tick, side="down")
        best_ask = round_to_hose_tick(fair + tick, side="up")
        if best_bid >= best_ask:
            best_ask = best_bid + tick

        for lvl in range(1, 6):
            bid_px = round_to_hose_tick(best_bid - (lvl - 1) * tick, side="down")
            ask_px = round_to_hose_tick(best_ask + (lvl - 1) * tick, side="up")
            base_q = int(rng.integers(3, 10)) * 100
            bid_q = max(100, int(round(base_q * (1.0 + skew * (1.1 - 0.15 * lvl)) / 100.0) * 100))
            ask_q = max(100, int(round(base_q * (1.0 - skew * (1.1 - 0.15 * lvl)) / 100.0) * 100))
            book.submit_limit_order("BUY", bid_px, bid_q, timestamp=t, owner="MM", round_tick=False)
            book.submit_limit_order("SELL", ask_px, ask_q, timestamp=t, owner="MM", round_tick=False)

        # Simulated informed + noise taker flow hitting the book
        n_takers = int(rng.integers(1, 4))
        step_flow = 0.0
        for _ in range(n_takers):
            p_buy = float(np.clip(0.5 + 0.25 * skew + float(rng.normal(0.0, 0.08)), 0.15, 0.85))
            side = "BUY" if rng.random() < p_buy else "SELL"
            qty = int(rng.integers(1, 5)) * 100
            fills = book.submit_market_order(side, qty, timestamp=t, owner="SIM_TRADER")
            filled = sum(f.qty for f in fills)
            step_flow += filled if side == "BUY" else -filled

        signed_flows.append(step_flow)
        snap = book.snapshot(levels=5)
        snapshots.append(snap)

        mid = float(snap.mid_price) if snap.mid_price is not None else fair
        mid_hist.append(mid)

        b_l3 = sum(q for _, q in snap.bid_levels[:3])
        a_l3 = sum(q for _, q in snap.ask_levels[:3])
        obi_l1 = (
            (snap.bid_depth_l1 - snap.ask_depth_l1) / (snap.bid_depth_l1 + snap.ask_depth_l1)
            if (snap.bid_depth_l1 + snap.ask_depth_l1) > 0
            else 0.0
        )
        obi_l3 = ((b_l3 - a_l3) / (b_l3 + a_l3)) if (b_l3 + a_l3) > 0 else 0.0
        depth_ratio = (snap.bid_depth_top_k + 100.0) / (snap.ask_depth_top_k + 100.0)

        recent_flow = float(np.mean(signed_flows[-5:])) / 1000.0
        mid_ret_1 = (mid / mid_hist[-2] - 1.0) if len(mid_hist) >= 2 else 0.0
        mid_ret_5 = (mid / mid_hist[-6] - 1.0) if len(mid_hist) >= 6 else 0.0
        if len(mid_hist) >= 11:
            rets_w = np.diff(mid_hist[-11:]) / np.asarray(mid_hist[-11:-1], dtype=float)
            mid_vol_10 = float(np.std(rets_w))
        else:
            mid_vol_10 = 0.0

        rows.append({
            "step": t,
            "best_bid": float(snap.best_bid) if snap.best_bid is not None else mid,
            "best_ask": float(snap.best_ask) if snap.best_ask is not None else mid,
            "mid_price": mid,
            "spread_bps": float(snap.spread_bps) if snap.spread_bps is not None else 0.0,
            "obi_l1": float(obi_l1),
            "obi_l3": float(obi_l3),
            "obi_l5": float(snap.order_book_imbalance),
            "depth_ratio": float(np.log(depth_ratio)),
            "recent_trade_flow_5": recent_flow,
            "mid_ret_1": float(mid_ret_1),
            "mid_ret_5": float(mid_ret_5),
            "mid_vol_10": float(mid_vol_10),
        })

    df = pd.DataFrame(rows)
    return df, snapshots


def _simulate_bot_trading_oos(
    oos_df: pd.DataFrame,
    probs_up: np.ndarray,
    strategy_label: str,
    threshold_upper: float = 0.50,
    threshold_lower: float = 0.50,
    fee_bps: float = 15.0,
    lot_qty: int = 100,
    max_abs_inventory: int = 500,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Execute predicted directional trades on OOS stream crossing bid/ask + fee."""
    cash = 0.0
    inventory = 0
    fee_rate = fee_bps / 10_000.0

    y_true = oos_df["y_up"].to_numpy(dtype=int)
    pred_dir = (probs_up >= 0.5).astype(int)
    dir_acc = float((pred_dir == y_true).mean()) if len(y_true) > 0 else 0.0

    # Conditional accuracy on signals that actually trigger a trade
    signal_mask = (probs_up >= threshold_upper) | (probs_up < threshold_lower)
    triggered_pred = (probs_up[signal_mask] >= threshold_upper).astype(int)
    triggered_acc = float((triggered_pred == y_true[signal_mask]).mean()) if signal_mask.any() else np.nan

    n_trades = 0
    total_fees_vnd = 0.0
    pnl_series: List[float] = []
    inv_series: List[int] = []

    best_bids = oos_df["best_bid"].to_numpy(dtype=float)
    best_asks = oos_df["best_ask"].to_numpy(dtype=float)
    mids = oos_df["mid_price"].to_numpy(dtype=float)

    for i in range(len(oos_df)):
        p = float(probs_up[i])
        if p >= threshold_upper and (inventory + lot_qty) <= max_abs_inventory:
            exec_px = best_asks[i]  # Buy lifts the ask
            notional = exec_px * lot_qty
            fee = notional * fee_rate
            cash -= notional + fee
            inventory += lot_qty
            total_fees_vnd += fee
            n_trades += 1
        elif p < threshold_lower and (inventory - lot_qty) >= -max_abs_inventory:
            exec_px = best_bids[i]  # Sell hits the bid
            notional = exec_px * lot_qty
            fee = notional * fee_rate
            cash += notional - fee
            inventory -= lot_qty
            total_fees_vnd += fee
            n_trades += 1

        eq = cash + inventory * mids[i]
        pnl_series.append(eq)
        inv_series.append(inventory)

    pnl_arr = np.asarray(pnl_series, dtype=float)
    running_max = np.maximum.accumulate(np.insert(pnl_arr, 0, 0.0))[1:]
    max_dd_vnd = float(np.min(pnl_arr - running_max)) if len(pnl_arr) > 0 else 0.0
    final_pnl = float(pnl_arr[-1]) if len(pnl_arr) > 0 else 0.0

    trace = pd.DataFrame({
        "step": oos_df["step"].to_numpy(),
        "pnl_vnd": pnl_arr,
        "inventory": inv_series,
    })
    summary = {
        "bot_strategy": strategy_label,
        "oos_steps": int(len(oos_df)),
        "all_step_accuracy_pct": round(dir_acc * 100.0, 2),
        "triggered_accuracy_pct": round(triggered_acc * 100.0, 2) if np.isfinite(triggered_acc) else np.nan,
        "n_trades": int(n_trades),
        "ending_inventory_shares": int(inventory),
        "total_fees_vnd": round(total_fees_vnd, 0),
        "net_pnl_vnd": round(final_pnl, 0),
        "max_pnl_drawdown_vnd": round(max_dd_vnd, 0),
    }
    return summary, trace


def _save_lob_bot_demo_figure(
    stream_df: pd.DataFrame,
    snapshots: List[OrderBookSnapshot],
    traces: Dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Panel 1: 20-step simulated OHLC candlesticks (last 60 candles)
        candles = (
            stream_df.assign(candle=stream_df["step"] // 20)
            .groupby("candle")["mid_price"]
            .agg(Open="first", High="max", Low="min", Close="last")
            .tail(60)
            .reset_index(drop=True)
        )
        for i, row in candles.iterrows():
            col = "#27ae60" if row["Close"] >= row["Open"] else "#c0392b"
            axes[0].plot([i, i], [row["Low"], row["High"]], color=col, linewidth=1.0)
            axes[0].bar(i, max(abs(row["Close"] - row["Open"]), 25.0), bottom=min(row["Open"], row["Close"]), width=0.6, color=col, alpha=0.88)
        axes[0].set_title("Simulated Exchange Candles (20-tick bars)")
        axes[0].set_xlabel("Candle Index")
        axes[0].set_ylabel("Mid Price (VND)")
        axes[0].grid(alpha=0.25)

        # Panel 2: Final Snapshot Depth Chart
        snap = snapshots[-1]
        if snap.bid_levels:
            bp = [p for p, _ in snap.bid_levels]
            bc = np.cumsum([q for _, q in snap.bid_levels])
            axes[1].step(bp, bc, where="pre", color="#27ae60", linewidth=2.0, label="Cumulative Bids")
            axes[1].fill_between(bp, 0, bc, step="pre", color="#27ae60", alpha=0.2)
        if snap.ask_levels:
            ap = [p for p, _ in snap.ask_levels]
            ac = np.cumsum([q for _, q in snap.ask_levels])
            axes[1].step(ap, ac, where="post", color="#c0392b", linewidth=2.0, label="Cumulative Asks")
            axes[1].fill_between(ap, 0, ac, step="post", color="#c0392b", alpha=0.2)
        axes[1].set_title(f"Simulated LOB Depth Chart (OBI={snap.order_book_imbalance:+.2f})")
        axes[1].set_xlabel("Price (VND)")
        axes[1].set_ylabel("Cumulative Depth (shares)")
        axes[1].legend(loc="best", fontsize=8)
        axes[1].grid(alpha=0.25)

        # Panel 3: Honest OOS Net PnL across Bots (showing Accuracy vs Cost Trap)
        for label, tr in traces.items():
            axes[2].plot(tr["step"], tr["pnl_vnd"] / 1000.0, linewidth=1.6, label=label)
        axes[2].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        axes[2].set_title("Unseen OOS Net PnL After Bid-Ask Spread & Fees")
        axes[2].set_xlabel("Simulation Step")
        axes[2].set_ylabel("Cumulative Net PnL (thousand VND)")
        axes[2].legend(loc="best", fontsize=7)
        axes[2].grid(alpha=0.25)

        fig.suptitle("Microstructure LOB Experiment: Simulated Exchange, Depth Chart & Accuracy-vs-PnL Audit", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save LOB bot demo figure: {exc}")


def run_lob_bot_experiment(
    n_steps: int = 4000,
    horizon: int = 5,
    seed: int = 42,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Run chronological 70/30 train-test Order-Book Bot benchmark."""
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    df, snapshots = _simulate_exchange_stream(n_steps=n_steps, seed=seed)
    df["fwd_mid"] = df["mid_price"].shift(-horizon)
    df["y_up"] = (df["fwd_mid"] > df["mid_price"]).astype(float)
    valid_df = df.dropna(subset=["fwd_mid"]).reset_index(drop=True)

    # Strict chronological 70% train / purge gap / 30% unseen OOS test
    split_idx = int(len(valid_df) * 0.70)
    train_df = valid_df.iloc[: max(10, split_idx - horizon)].copy()
    test_df = valid_df.iloc[split_idx:].copy().reset_index(drop=True)

    X_train = train_df[LOB_FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["y_up"].to_numpy(dtype=int)
    X_test = test_df[LOB_FEATURE_COLS].to_numpy(dtype=float)

    logit_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
    ])
    logit_pipe.fit(X_train, y_train)
    probs_logit = logit_pipe.predict_proba(X_test)[:, 1]

    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=600, early_stopping=True, n_iter_no_change=15, random_state=seed)),
    ])
    mlp_pipe.fit(X_train, y_train)
    probs_mlp = mlp_pipe.predict_proba(X_test)[:, 1]

    rng = np.random.default_rng(seed + 1)
    probs_rand = rng.uniform(0.0, 1.0, size=len(test_df))

    bot_specs = [
        ("Baseline_Random_Bot", probs_rand, 0.50, 0.50),
        ("LOB_Logistic_Raw_p50", probs_logit, 0.50, 0.50),
        ("LOB_Logistic_ConfFilter_p58", probs_logit, 0.58, 0.42),
        ("LOB_SmallMLP_Raw_p50", probs_mlp, 0.50, 0.50),
        ("LOB_SmallMLP_ConfFilter_p58", probs_mlp, 0.58, 0.42),
    ]

    summary_rows: List[Dict[str, Any]] = []
    traces: Dict[str, pd.DataFrame] = {}
    for label, probs, up_thr, dn_thr in bot_specs:
        summary, trace = _simulate_bot_trading_oos(
            oos_df=test_df,
            probs_up=probs,
            strategy_label=label,
            threshold_upper=up_thr,
            threshold_lower=dn_thr,
        )
        summary_rows.append(summary)
        traces[label] = trace

    res_df = pd.DataFrame(summary_rows)
    out_csv = out_tables / "lob_microstructure_bot_benchmark.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    _save_lob_bot_demo_figure(df, snapshots, traces, out_figs / "lob_microstructure_bot_demo.png")
    logger.info(f"Saved LOB Microstructure Bot benchmark -> {out_csv} ({len(res_df)} bots)")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Simulated LOB AI Trading Bot benchmark.")
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    df = run_lob_bot_experiment(n_steps=args.steps)
    print("\n=== MICROSTRUCTURE LOB BOT BENCHMARK (ACCURACY VS NET PNL) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
