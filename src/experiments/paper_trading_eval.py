"""500M VND HOSE Paper-Trading Simulation & Training Effectiveness Evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.exchange.paper_account import (
    PaperAccountConfig,
    PaperAccountResult,
    run_paper_account_simulation,
    save_paper_account_artifacts,
)
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, LOGS_DIR, OUTPUTS_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("paper_trading_eval")


def _load_rationales_from_jsonl(trace_path: Path) -> Dict[Tuple[pd.Timestamp, str], str]:
    """Extract per-`(date, ticker)` judge rationales from JSONL reasoning traces."""
    out: Dict[Tuple[pd.Timestamp, str], str] = {}
    if not trace_path.is_file():
        return out
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        ln = line.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            d = pd.to_datetime(obj["as_of"]).normalize()
            t = str(obj["ticker"])
            rat = str(obj.get("judge", {}).get("rationale", ""))
            out[(d, t)] = rat
        except Exception:
            continue
    return out


def compute_early_vs_late_split(
    daily_equity_df: pd.DataFrame,
    split_date: pd.Timestamp,
    account_label: str,
    rf_annual: float = 0.03,
) -> List[Dict[str, Any]]:
    """Evaluate account performance on First Half (`< split_date`) vs Second Half (`>= split_date`)."""
    if daily_equity_df.empty:
        return []
    df = daily_equity_df.copy()
    df["dt"] = pd.to_datetime(df["date"]).dt.normalize()
    split_ts = pd.to_datetime(split_date).normalize()

    halves = [
        ("Early_Dates_1_30", df[df["dt"] < split_ts].copy()),
        ("Late_Dates_31_60", df[df["dt"] >= split_ts].copy()),
    ]
    rows: List[Dict[str, Any]] = []
    rf_d = rf_annual / 252.0

    for phase, sub in halves:
        if len(sub) < 2:
            continue
        nav = sub["nav_vnd"].to_numpy(dtype=float)
        rets = np.zeros(len(nav), dtype=float)
        rets[1:] = nav[1:] / nav[:-1] - 1.0
        period_ret = (nav[-1] / nav[0] - 1.0) * 100.0
        period_pnl = nav[-1] - nav[0]
        std_d = float(np.std(rets[1:], ddof=1)) if len(rets) > 2 else 0.0
        sharpe = (float(np.mean(rets[1:] - rf_d)) / std_d * np.sqrt(252.0)) if std_d > 1e-12 else 0.0
        peak = np.maximum.accumulate(nav)
        max_dd = float(np.min(nav / np.where(peak > 0, peak, 1.0) - 1.0) * 100.0)
        rows.append({
            "account": account_label,
            "phase": phase,
            "start_date": sub["date"].iloc[0],
            "end_date": sub["date"].iloc[-1],
            "n_sessions": int(len(sub)),
            "start_nav_vnd": round(float(nav[0]), 0),
            "end_nav_vnd": round(float(nav[-1]), 0),
            "period_pnl_vnd": round(float(period_pnl), 0),
            "period_return_pct": round(float(period_ret), 2),
            "period_sharpe": round(float(sharpe), 3),
            "period_maxdd_pct": round(float(max_dd), 2),
        })
    return rows


def _save_paper_dashboard(
    results_by_name: Dict[str, PaperAccountResult],
    early_late_df: pd.DataFrame,
    out_path: Path,
    initial_capital_vnd: float,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
        cap_m = initial_capital_vnd / 1e6

        palette = {
            "Acc0_BuyHold_7Banks": ("#7f8c8d", "--", 1.5),
            "Acc1_Untrained_Random_Bot": ("#c0392b", ":", 1.6),
            "Acc2_PreUpgrade_LLM_v1": ("#e67e22", "-.", 1.6),
            "Acc3_Trained_5Agent_LLM_v2_pit31": ("#2980b9", "-", 2.0),
            "Acc4_SelfLearning_Bot_M6": ("#27ae60", "-", 2.3),
        }

        # Panel 1: Account NAV (Million VND)
        for name, res in results_by_name.items():
            eq = res.daily_equity_df
            if eq.empty:
                continue
            col, ls, lw = palette.get(name, ("#34495e", "-", 1.5))
            dts = pd.to_datetime(eq["date"])
            axes[0].plot(dts, eq["nav_vnd"] / 1e6, label=name.replace("Acc", "A"), color=col, linestyle=ls, linewidth=lw)
        axes[0].axhline(cap_m, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        axes[0].set_title(f"Paper Account Equity ({cap_m:,.0f}M VND Start)")
        axes[0].set_xlabel("Date")
        axes[0].set_ylabel("Account NAV (Million VND)")
        axes[0].legend(loc="best", fontsize=7.5)
        axes[0].grid(alpha=0.25)

        # Panel 2: Net Profit vs Transaction Fees (Million VND)
        names = list(results_by_name.keys())
        short_names = [n.split("_", 1)[1] if "_" in n else n for n in names]
        net_m = [results_by_name[n].account_state["net_profit_vnd"] / 1e6 for n in names]
        fees_m = [results_by_name[n].account_state["total_fees_vnd"] / 1e6 for n in names]
        x = np.arange(len(names))
        w = 0.36
        bar_cols = ["#27ae60" if v >= 0 else "#c0392b" for v in net_m]
        axes[1].bar(x - w / 2, net_m, width=w, color=bar_cols, alpha=0.9, label="Net Profit (M VND)")
        axes[1].bar(x + w / 2, [-f for f in fees_m], width=w, color="#95a5a6", alpha=0.8, label="Fees Paid (-M VND)")
        axes[1].axhline(0.0, color="black", linewidth=0.9)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_names, rotation=22, ha="right", fontsize=7.5)
        axes[1].set_title("Net Profit vs Trading Fee Drag (Million VND)")
        axes[1].set_ylabel("Million VND")
        axes[1].legend(loc="best", fontsize=7.5)
        axes[1].grid(axis="y", alpha=0.25)

        # Panel 3: Early vs Late Return (%)
        if not early_late_df.empty:
            accs = list(dict.fromkeys(early_late_df["account"].tolist()))
            e_vals = []
            l_vals = []
            for a in accs:
                e_sub = early_late_df[(early_late_df["account"] == a) & (early_late_df["phase"] == "Early_Dates_1_30")]
                l_sub = early_late_df[(early_late_df["account"] == a) & (early_late_df["phase"] == "Late_Dates_31_60")]
                e_vals.append(float(e_sub["period_return_pct"].iloc[0]) if not e_sub.empty else 0.0)
                l_vals.append(float(l_sub["period_return_pct"].iloc[0]) if not l_sub.empty else 0.0)
            xa = np.arange(len(accs))
            axes[2].bar(xa - w / 2, e_vals, width=w, color="#5dade2", label="Early (Dates 1-30)")
            axes[2].bar(xa + w / 2, l_vals, width=w, color="#1b4f72", label="Late (Dates 31-60)")
            axes[2].axhline(0.0, color="black", linewidth=0.9)
            axes[2].set_xticks(xa)
            axes[2].set_xticklabels([a.split("_", 1)[1] if "_" in a else a for a in accs], rotation=22, ha="right", fontsize=7.5)
            axes[2].set_title("Training Progression: Early vs Late Half Return (%)")
            axes[2].set_ylabel("Sub-period Return (%)")
            axes[2].legend(loc="best", fontsize=7.5)
            axes[2].grid(axis="y", alpha=0.25)

        fig.suptitle(f"HOSE Simulated Brokerage ({cap_m:,.0f}M VND): Training & Self-Learning Effectiveness", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save paper trading dashboard: {exc}")


def _write_paper_report(
    out_path: Path,
    comp_df: pd.DataFrame,
    early_late_df: pd.DataFrame,
    primary_res: PaperAccountResult,
    v2_pit31_res: Optional[PaperAccountResult],
    initial_capital_vnd: float,
) -> None:
    st = primary_res.account_state
    lines: List[str] = [
        f"# BÁO CÁO TÀI KHOẢN GIẢ LẬP & ĐÁNH GIÁ HIỆU QUẢ TRAINING ({initial_capital_vnd / 1e6:,.0f} TRIỆU VND)",
        "",
        f"- **Thời gian kiểm định thực chiến (Unseen OOS):** `{st['start_date']}` → `{st['end_date']}` (`{st['n_sessions']}` phiên giao dịch, 60 kỳ tái cân bằng T+2.5).",
        f"- **Cơ chế khớp lệnh:** Sổ lệnh HOSE chuẩn bước giá, biên độ ±7%, lô 100 cổ phiếu, phí mua 0.15%, phí+thuế bán 0.25%, trượt giá nội sinh từ độ sâu sổ lệnh.",
        "",
        "---",
        "",
        "## 1. Sao kê Tài khoản Chính — Bot Tự học (`Acc4_SelfLearning_Bot_M6`)",
        f"- **Vốn gốc:** `{st['initial_capital_vnd']:,.0f} VND`",
        f"- **Tổng tài sản ròng cuối kỳ (Ending NAV):** **`{st['ending_nav_vnd']:,.0f} VND`**",
        f"- **Tiền mặt còn lại:** `{st['cash_vnd']:,.0f} VND` | **Giá trị cổ phiếu:** `{st['stock_value_vnd']:,.0f} VND`",
        f"- **Lợi nhuận ròng (Net Profit):** **`{st['net_profit_vnd']:+,.0f} VND` (`{st['total_return_pct']:+.2f}%`)** vs VN-Index `{st['vnindex_return_pct']:+.2f}%`",
        f"- **Sharpe Ratio:** `{st['sharpe_ratio']:+.3f}` | **Max Drawdown:** `{st['max_drawdown_pct']:.2f}%`",
        f"- **Lãi/lỗ đã chốt (Realized):** `{st['realized_pnl_vnd']:+,.0f} VND` | **Đang mở (Unrealized):** `{st['unrealized_pnl_vnd']:+,.0f} VND`",
        f"- **Tổng phí giao dịch:** `{st['total_fees_vnd']:,.0f} VND` | **Trượt giá LOB trung bình:** `{st['eff_slippage_bps']:.2f} bps`",
        f"- **Tổng lệnh khớp:** `{st['n_orders_executed']}` | **Lệnh bán chốt sổ:** `{st['n_closed_sells']}` (Win rate: `{st['closed_sell_win_rate_pct']:.2f}%`, Profit Factor: `{st['profit_factor']:.2f}`)",
        "",
        "### Vị thế Cổ phiếu Đang nắm giữ Cuối kỳ",
    ]
    if st["open_positions"]:
        lines.append("| Ticker | Shares | Avg Cost (VND) | Last Close (VND) | Market Value (VND) | Unrealized PnL (VND) | Return (%) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for p in st["open_positions"]:
            lines.append(
                f"| {p['ticker']} | {p['shares']:,} | {p['avg_cost_vnd']:,.0f} | {p['last_close_vnd']:,.0f} | "
                f"{p['market_value_vnd']:,.0f} | {p['unrealized_pnl_vnd']:+,.0f} | {p['unrealized_return_pct']:+.2f}% |"
            )
    else:
        lines.append("_Tài khoản đang giữ 100% tiền mặt cuối kỳ (do tín hiệu phòng thủ / BEAR_STRESS)._")

    if v2_pit31_res is not None:
        s3 = v2_pit31_res.account_state
        lines.extend([
            "",
            "### Sao kê Đối chứng — `Acc3_Trained_5Agent_LLM_v2_pit31`",
            f"- **Ending NAV:** **`{s3['ending_nav_vnd']:,.0f} VND`** | **Net Profit:** **`{s3['net_profit_vnd']:+,.0f} VND` (`{s3['total_return_pct']:+.2f}%`)** | **Sharpe:** `{s3['sharpe_ratio']:+.3f}` | **Win Rate bán:** `{s3['closed_sell_win_rate_pct']:.2f}%` | **Profit Factor:** `{s3['profit_factor']:.2f}`.",
        ])

    lines.extend([
        "",
        "### 10 Giao dịch Gần nhất (`Acc4_SelfLearning_Bot_M6`)",
    ])
    led = primary_res.trade_ledger_df
    if not led.empty:
        lines.append("| Exec Date | Ticker | Side | Shares | VWAP (VND) | Gross (VND) | Fee (VND) | Realized PnL (VND) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in led.tail(10).iterrows():
            lines.append(
                f"| {r['exec_date']} | {r['ticker']} | {r['side']} | {int(r['shares']):,} | "
                f"{r['fill_vwap_vnd']:,.0f} | {r['gross_vnd']:,.0f} | {r['fee_vnd']:,.0f} | {r['trade_realized_pnl_vnd']:+,.0f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Đánh giá Hiệu quả Training (5 Tài khoản Giả lập Đồng chuẩn)",
        "| Account | Ending NAV (VND) | Net Profit (VND) | Return (%) | Sharpe | MaxDD (%) | Alpha vs Untrained (VND) | Gain vs LLM_v1 (VND) | Closed WinRate (%) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for _, r in comp_df.iterrows():
        lines.append(
            f"| {r['account']} | {r['ending_nav_vnd']:,.0f} | {r['net_profit_vnd']:+,.0f} | "
            f"{r['total_return_pct']:+.2f}% | {r['sharpe_ratio']:+.3f} | {r['max_drawdown_pct']:.2f}% | "
            f"{r['alpha_vs_untrained_vnd']:+,.0f} | {r['gain_vs_llm_v1_vnd']:+,.0f} | {r['closed_sell_win_rate_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Phân tích Tiến bộ Theo Thời gian (Nửa đầu Kỳ 1–30 vs Nửa sau Kỳ 31–60)",
        "| Account | Phase | Window | PnL (VND) | Return (%) | Sharpe | MaxDD (%) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for _, r in early_late_df.iterrows():
        lines.append(
            f"| {r['account']} | {r['phase']} | `{r['start_date']}..{r['end_date']}` | "
            f"{r['period_pnl_vnd']:+,.0f} | {r['period_return_pct']:+.2f}% | {r['period_sharpe']:+.3f} | {r['period_maxdd_pct']:.2f}% |"
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_paper_trading_evaluation(
    initial_capital_vnd: float = 500_000_000.0,
    max_dates: int = 60,
    tech_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run 5 identical HOSE paper-trading accounts and evaluate training effectiveness."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR
    l_dir = Path(logs_dir) if logs_dir else LOGS_DIR
    f_dir = Path(figures_dir) if figures_dir else FIGURES_DIR
    p_dir = Path(out_dir) if out_dir else (OUTPUTS_DIR / "paper_trading")
    p_dir.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    tech_df = detect_market_regimes(tech_df)
    tech_df = tech_df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Identify exact 60 rebalance dates from `v2_pit31` or `m6_self_learning`
    ref_p = t_dir / "multi_agent_decisions_m5_llm_v2_pit31.csv"
    m6_p = t_dir / "multi_agent_decisions_m6_self_learning.csv"
    ref_csv = m6_p if m6_p.is_file() else ref_p
    ref_dec = pd.read_csv(ref_csv, parse_dates=["date"])
    ref_dec["date"] = pd.to_datetime(ref_dec["date"]).dt.normalize()
    live_rebal = list(pd.DatetimeIndex(sorted(ref_dec["date"].unique()))[-max_dates:])

    mkt_win = tech_df[tech_df["date"] >= live_rebal[0]][
        ["date", "ticker", "Open", "High", "Low", "Close", "Volume", "VNI_Close", "market_regime"]
    ].copy()
    all_tickers = sorted(mkt_win["ticker"].unique().tolist())

    # 1. Buy & Hold 7 Banks
    ew_w = 1.0 / len(all_tickers)
    sig_bh = pd.DataFrame([{"date": live_rebal[0], "ticker": t, "target_weight": ew_w} for t in all_tickers])

    # 2. Untrained Random Bot (same regime exposure & hysteresis, random conviction)
    rng = np.random.default_rng(42)
    reg_by_d = mkt_win[["date", "market_regime"]].drop_duplicates("date").set_index("date")["market_regime"].to_dict()
    exp_map = {"BULL_CALM": 1.0, "BULL_VOLATILE": 0.65, "SIDEWAYS": 0.50, "BEAR_STRESS": 0.25}
    rand_rows = []
    for d in live_rebal:
        cap = exp_map.get(str(reg_by_d.get(d, "SIDEWAYS")), 0.50)
        for t in all_tickers:
            sc = float(rng.uniform(-0.50, 0.50))
            rand_rows.append({
                "date": d,
                "ticker": t,
                "judge_score": sc,
                "judge_action": "BUY" if sc >= 0.08 else ("REDUCE" if sc <= -0.08 else "HOLD"),
                "max_equity_exposure": cap,
                "rationale": "Untrained random uniform baseline.",
            })
    dec_rand = pd.DataFrame(rand_rows)

    def _prep_dec_and_sig(dec_df: pd.DataFrame, trace_p: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        d_cp = dec_df[dec_df["date"].isin(live_rebal)].copy()
        if trace_p is not None and trace_p.is_file():
            rats = _load_rationales_from_jsonl(trace_p)
            d_cp["rationale"] = [
                rats.get((pd.to_datetime(r["date"]).normalize(), str(r["ticker"])), "")
                for _, r in d_cp.iterrows()
            ]
        sig = allocate_weights_with_hysteresis(
            d_cp,
            rebalance_dates=live_rebal,
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=eff_top_k,
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.22,
        )
        return d_cp, sig

    accounts_spec: List[Tuple[str, Optional[pd.DataFrame], pd.DataFrame]] = [
        ("Acc0_BuyHold_7Banks", None, sig_bh),
        ("Acc1_Untrained_Random_Bot", *_prep_dec_and_sig(dec_rand)),
    ]

    for acc_name, csv_p, tr_p in [
        ("Acc2_PreUpgrade_LLM_v1", t_dir / "multi_agent_decisions_m5_llm.csv", l_dir / "multi_agent_traces_m5_llm.jsonl"),
        ("Acc3_Trained_5Agent_LLM_v2_pit31", t_dir / "multi_agent_decisions_m5_llm_v2_pit31.csv", l_dir / "multi_agent_traces_m5_llm_v2_pit31.jsonl"),
        ("Acc4_SelfLearning_Bot_M6", t_dir / "multi_agent_decisions_m6_self_learning.csv", l_dir / "self_learning_bot_traces.jsonl"),
    ]:
        if csv_p.is_file():
            raw_d = pd.read_csv(csv_p, parse_dates=["date"])
            raw_d["date"] = pd.to_datetime(raw_d["date"]).dt.normalize()
            accounts_spec.append((acc_name, *_prep_dec_and_sig(raw_d, tr_p)))

    results: Dict[str, PaperAccountResult] = {}
    mid_split_date = live_rebal[len(live_rebal) // 2]
    early_late_rows: List[Dict[str, Any]] = []

    for acc_name, dec_d, sig_d in accounts_spec:
        res = run_paper_account_simulation(
            market_df=mkt_win,
            signals_df=sig_d,
            config=PaperAccountConfig(account_name=acc_name, initial_capital_vnd=initial_capital_vnd),
            decisions_df=dec_d,
        )
        results[acc_name] = res
        if acc_name != "Acc0_BuyHold_7Banks":
            early_late_rows.extend(compute_early_vs_late_split(res.daily_equity_df, mid_split_date, acc_name))

    # Build comparison table with training-effectiveness deltas
    rand_prof = results["Acc1_Untrained_Random_Bot"].account_state["net_profit_vnd"]
    rand_ret = results["Acc1_Untrained_Random_Bot"].account_state["total_return_pct"]
    v1_prof = results["Acc2_PreUpgrade_LLM_v1"].account_state["net_profit_vnd"] if "Acc2_PreUpgrade_LLM_v1" in results else rand_prof
    v1_ret = results["Acc2_PreUpgrade_LLM_v1"].account_state["total_return_pct"] if "Acc2_PreUpgrade_LLM_v1" in results else rand_ret
    bh_prof = results["Acc0_BuyHold_7Banks"].account_state["net_profit_vnd"]

    comp_rows: List[Dict[str, Any]] = []
    for acc_name, res in results.items():
        st = res.account_state
        comp_rows.append({
            "account": acc_name,
            "initial_capital_vnd": st["initial_capital_vnd"],
            "ending_nav_vnd": st["ending_nav_vnd"],
            "net_profit_vnd": st["net_profit_vnd"],
            "total_return_pct": st["total_return_pct"],
            "cagr_pct": st["cagr_pct"],
            "sharpe_ratio": st["sharpe_ratio"],
            "max_drawdown_pct": st["max_drawdown_pct"],
            "realized_pnl_vnd": st["realized_pnl_vnd"],
            "unrealized_pnl_vnd": st["unrealized_pnl_vnd"],
            "total_fees_vnd": st["total_fees_vnd"],
            "eff_slippage_bps": st["eff_slippage_bps"],
            "n_orders_executed": st["n_orders_executed"],
            "n_closed_sells": st["n_closed_sells"],
            "closed_sell_win_rate_pct": st["closed_sell_win_rate_pct"],
            "profit_factor": st["profit_factor"],
            "alpha_vs_untrained_vnd": round(st["net_profit_vnd"] - rand_prof, 2),
            "alpha_vs_untrained_pct": round(st["total_return_pct"] - rand_ret, 2),
            "gain_vs_llm_v1_vnd": round(st["net_profit_vnd"] - v1_prof, 2),
            "gain_vs_llm_v1_pct": round(st["total_return_pct"] - v1_ret, 2),
            "alpha_vs_buyhold_vnd": round(st["net_profit_vnd"] - bh_prof, 2),
        })

    comp_df = pd.DataFrame(comp_rows)
    el_df = pd.DataFrame(early_late_rows)

    comp_df.to_csv(p_dir / "account_comparison_500m_vnd.csv", index=False, encoding="utf-8-sig")
    el_df.to_csv(p_dir / "early_vs_late_learning_progress.csv", index=False, encoding="utf-8-sig")

    primary_key = "Acc4_SelfLearning_Bot_M6" if "Acc4_SelfLearning_Bot_M6" in results else "Acc3_Trained_5Agent_LLM_v2_pit31"
    primary_res = results[primary_key]
    save_paper_account_artifacts(primary_res, p_dir, prefix="")

    v2p_res = results.get("Acc3_Trained_5Agent_LLM_v2_pit31")
    if v2p_res is not None:
        save_paper_account_artifacts(v2p_res, p_dir, prefix="v2_pit31")

    _write_paper_report(
        out_path=p_dir / "PAPER_TRADING_EVALUATION_REPORT.md",
        comp_df=comp_df,
        early_late_df=el_df,
        primary_res=primary_res,
        v2_pit31_res=v2p_res,
        initial_capital_vnd=initial_capital_vnd,
    )
    _save_paper_dashboard(results, el_df, f_dir / "paper_trading_500m_dashboard.png", initial_capital_vnd)
    logger.info(f"Saved Paper Trading Evaluation ({initial_capital_vnd:,.0f} VND) -> {p_dir}")
    return comp_df, el_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HOSE Paper-Trading Account & Training Effectiveness Eval.")
    parser.add_argument("--capital", type=float, default=500_000_000.0, help="Starting balance in VND (default 500M)")
    parser.add_argument("--max-dates", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    comp_df, el_df = run_paper_trading_evaluation(
        initial_capital_vnd=args.capital,
        max_dates=args.max_dates,
        out_dir=args.out_dir,
    )
    cols = [
        "account", "ending_nav_vnd", "net_profit_vnd", "total_return_pct",
        "sharpe_ratio", "max_drawdown_pct", "closed_sell_win_rate_pct",
        "profit_factor", "alpha_vs_untrained_vnd", "gain_vs_llm_v1_vnd",
    ]
    print("\n=== 500M VND HOSE PAPER-TRADING TRAINING EFFECTIVENESS ===")
    print(comp_df[[c for c in cols if c in comp_df.columns]].to_string(index=False))
    print("\n=== EARLY (DATES 1-30) VS LATE (DATES 31-60) PROGRESSION ===")
    print(el_df.to_string(index=False))


if __name__ == "__main__":
    main()
