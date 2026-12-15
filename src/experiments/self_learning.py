"""End-to-End Causal Self-Learning & Token-Efficiency Benchmark (M6 vs M5/v1/v2/v2_pit31)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.agents.orchestrator import allocate_weights_with_hysteresis, save_snapshots_jsonl
from src.agents.schemas import MultiAgentSnapshot
from src.agents.self_learning_bot import REAL_TICKER_RE, SelfLearningHOSEBot
from src.backtest.engine import BacktestConfig, run_backtest
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.reporting.llm_audit import BM02_BUDGET_VND, REF_INPUT_USD_PER_1M, REF_OUTPUT_USD_PER_1M, VND_PER_USD
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, LOGS_DIR, OUTPUTS_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("self_learning_exp")


def _build_realized_fwd_lookup(oos_preds: pd.DataFrame) -> Tuple[Dict[Tuple[pd.Timestamp, str], Dict[str, Any]], Dict[pd.Timestamp, pd.Timestamp]]:
    """Build strict PIT lookup mapping `(decision_date, ticker) -> {target_excess_ret_5d, label_available_date}`."""
    lookup: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]] = {}
    settle_by_date: Dict[pd.Timestamp, pd.Timestamp] = {}

    for _, r in oos_preds.iterrows():
        d = pd.to_datetime(r["date"]).normalize()
        t = str(r["ticker"])
        avail = pd.to_datetime(r["label_available_date"]).normalize() if pd.notna(r.get("label_available_date")) else (d + pd.Timedelta(days=10))
        val = float(r["target_excess_ret_5d"]) if pd.notna(r.get("target_excess_ret_5d")) else np.nan
        if np.isfinite(val):
            lookup[(d, t)] = {"target_excess_ret_5d": val, "label_available_date": avail}
        if d not in settle_by_date:
            settle_by_date[d] = avail
    return lookup, settle_by_date


def _rank_ic_stats(dec_df: pd.DataFrame, fwd_df: pd.DataFrame) -> Tuple[float, float, float]:
    d = dec_df.merge(fwd_df, on=["date", "ticker"], how="left").dropna(subset=["fwd5"])
    ics: List[float] = []
    top2: List[float] = []
    for _, grp in d.groupby("date"):
        if grp["judge_score"].nunique() > 1:
            corr = float(spearmanr(grp["judge_score"], grp["fwd5"]).correlation)
            if np.isfinite(corr):
                ics.append(corr)
        t2 = grp.nlargest(2, "judge_score")["fwd5"].mean()
        top2.append(float(t2 - grp["fwd5"].mean()))
    mean_ic = float(np.mean(ics)) if ics else 0.0
    hit = float((pd.Series(ics) > 0).mean()) if ics else 0.0
    t2_ex = float(np.mean(top2)) if top2 else 0.0
    return mean_ic, hit, t2_ex


def _evaluate_bot_on_dates(
    bot: SelfLearningHOSEBot,
    panel_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    fundamental_df: Optional[pd.DataFrame],
    news_df: Optional[pd.DataFrame],
    realized_lookup: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]],
    settle_by_date: Dict[pd.Timestamp, pd.Timestamp],
    checkpoint_jsonl: Optional[Path] = None,
) -> Tuple[pd.DataFrame, List[MultiAgentSnapshot]]:
    snaps_all: List[MultiAgentSnapshot] = []
    rows: List[Dict[str, Any]] = []

    if checkpoint_jsonl is not None:
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_jsonl.write_text("", encoding="utf-8")

    for idx, d in enumerate(rebalance_dates, start=1):
        day_panel = panel_df[panel_df["date"] == d]
        snaps = bot.evaluate_day(
            day_panel=day_panel,
            fundamental_df=fundamental_df,
            news_df=news_df,
            realized_fwd_lookup=realized_lookup,
            settle_date=settle_by_date.get(d),
        )
        snaps_all.extend(snaps)
        if bot.mode == "llm_compact" and (idx == 1 or idx % 10 == 0 or idx == len(rebalance_dates)):
            logger.info(f"[{idx}/{len(rebalance_dates)}] Completed M6 Self-Learning date {d.strftime('%Y-%m-%d')}")
        if checkpoint_jsonl is not None and snaps:
            with checkpoint_jsonl.open("a", encoding="utf-8") as fh:
                for s in snaps:
                    fh.write(s.model_dump_json() + "\n")
        for s in snaps:
            rows.append({
                "date": pd.to_datetime(s.as_of).normalize(),
                "ticker": s.ticker,
                "judge_score": s.judge.target_score,
                "judge_action": s.judge.action,
                "judge_conviction": s.judge.conviction,
                "max_equity_exposure": s.regime.max_equity_exposure,
                "market_regime": s.regime.regime,
                "tech_score": s.technical.score,
                "news_score": s.news.score,
                "fund_pit_status": s.fundamental.pit_status,
            })

    return pd.DataFrame(rows), snaps_all


def _count_real_ticker_leaks(snaps: List[MultiAgentSnapshot]) -> int:
    leaks = 0
    for s in snaps:
        if REAL_TICKER_RE.search(str(s.judge.rationale or "")):
            leaks += 1
    return leaks


def _save_self_learning_figure(
    weight_hist_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    nav_curves: Dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

        # Panel 1: Online Regime Hedge Learned Weights over time (Full OOS BULL_CALM & BEAR_STRESS avg or chronological)
        if not weight_hist_df.empty:
            wh = weight_hist_df.copy()
            wh["settled_on"] = pd.to_datetime(wh["settled_on"])
            wh_bull = wh[wh["regime"] == "BULL_CALM"].sort_values("settled_on")
            plot_w = wh_bull if len(wh_bull) >= 10 else wh.sort_values("settled_on")
            for col, lbl in [
                ("w_ml_logistic", "ML_Logistic"),
                ("w_ml_mlp", "ML_MLP"),
                ("w_technical", "Technical"),
                ("w_fundamental", "Fundamental"),
                ("w_news", "News"),
            ]:
                if col in plot_w.columns:
                    axes[0].plot(plot_w["settled_on"], plot_w[col], linewidth=1.7, label=lbl)
            axes[0].set_title(f"Causal Hedge Weights Evolution ({plot_w['regime'].iloc[0] if not plot_w.empty else 'All'})")
            axes[0].set_xlabel("Settlement Date")
            axes[0].set_ylabel("Normalized Channel Trust")
            axes[0].legend(loc="best", fontsize=8)
            axes[0].grid(alpha=0.25)

        # Panel 2: Token Efficiency Pareto (Tokens/Date vs Net Sharpe Ratio)
        sub_b = bench_df.copy()
        for _, r in sub_b.iterrows():
            toks = float(r["tokens_per_date"])
            sh = float(r["sharpe_ratio"])
            col = "#27ae60" if "M6" in str(r["variant"]) else ("#1f77b4" if toks == 0 else "#e67e22")
            axes[1].scatter(toks, sh, s=95, color=col, zorder=4)
            axes[1].annotate(
                str(r["variant"]).replace("_0Tok", "").replace("_Compact", ""),
                (toks, sh),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )
        axes[1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        axes[1].set_title("Token-Efficiency Pareto (60 Rebalance Dates)")
        axes[1].set_xlabel("Total LLM Tokens / Rebalance Date (0 = Rule/Hedge)")
        axes[1].set_ylabel("Net Portfolio Sharpe Ratio")
        axes[1].grid(alpha=0.25)

        # Panel 3: Normalized NAV Curves on 60-date OOS window
        for label, ndf in nav_curves.items():
            if ndf.empty:
                continue
            norm = ndf["nav"] / ndf["nav"].iloc[0]
            lw = 2.2 if "M6" in label else 1.5
            axes[2].plot(ndf["date"], norm, linewidth=lw, label=label)
        axes[2].set_title("60-Date Live OOS NAV: M6 Self-Learning vs Prior Variants")
        axes[2].set_xlabel("Date")
        axes[2].set_ylabel("Normalized NAV (Start = 1.0)")
        axes[2].legend(loc="best", fontsize=7.5)
        axes[2].grid(alpha=0.25)

        fig.suptitle("Causal Self-Learning & Token-Optimized HOSE Trading Bot (M6)", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save self-learning analysis figure: {exc}")


def run_self_learning_benchmark(
    run_live_llm: bool = True,
    provider: str = "gemini",
    model_name: str = "gemini-3.1-flash-lite",
    max_dates: int = 60,
    reflect_every_k: int = 10,
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    memory_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Run Full-OOS 0-token Hedge benchmark + 60-date Live M6 Token-Efficiency benchmark."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    src_news = Path(news_path) if news_path else RESEARCH_DATA_DIR / "news_structured_pit.parquet"

    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_logs = Path(logs_dir) if logs_dir else LOGS_DIR
    out_mem = Path(memory_dir) if memory_dir else (OUTPUTS_DIR / "memory")
    out_tables.mkdir(parents=True, exist_ok=True)
    out_mem.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    tech_df = tech_df.sort_values(["ticker", "date"])
    g = tech_df.groupby("ticker")["Open"]
    tech_df["fwd5"] = g.shift(-6) / g.shift(-1) - 1.0
    fwd_df = tech_df[["date", "ticker", "fwd5"]].copy()

    oos_preds = pd.read_parquet(src_oos)
    oos_preds["date"] = pd.to_datetime(oos_preds["date"]).dt.normalize()
    pred_cols = [c for c in oos_preds.columns if c.startswith("pred_")]

    merged = tech_df.merge(
        oos_preds[["date", "ticker"] + pred_cols],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )
    merged = detect_market_regimes(merged)
    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)

    news_df = pd.read_parquet(src_news) if src_news.is_file() else None
    calendar = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
    strict_fund, _ = build_track_b_pit_fundamental_tables(market_calendar=calendar)
    realized_lookup, settle_by_date = _build_realized_fwd_lookup(oos_preds)

    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    full_rebal = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    mkt_full = merged[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()

    # Part A: Full OOS 0-Token Self-Learning Hedge
    bot_full = SelfLearningHOSEBot(mode="online_hedge", anonymize_tickers=True)
    dec_full, _ = _evaluate_bot_on_dates(
        bot=bot_full,
        panel_df=merged,
        rebalance_dates=full_rebal,
        fundamental_df=strict_fund,
        news_df=news_df,
        realized_lookup=realized_lookup,
        settle_by_date=settle_by_date,
    )
    sig_full = allocate_weights_with_hysteresis(
        dec_full, full_rebal, score_col="judge_score", exposure_col="max_equity_exposure",
        top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
    )
    res_full = run_backtest(mkt_full, sig_full, bt_cfg)
    wh_df = pd.DataFrame(bot_full.hedge_learner.weight_history)
    wh_df.to_csv(out_tables / "self_learning_weight_evolution.csv", index=False, encoding="utf-8-sig")
    logger.info(
        f"Full-OOS 0-Token OnlineHedge: Return={res_full.metrics['total_return']:+.2%}, "
        f"Sharpe={res_full.metrics['sharpe_ratio']:+.3f}, MaxDD={res_full.metrics['max_drawdown']:+.2%}"
    )

    # Part B: 60-Date Live Window Head-to-Head Comparison
    live_rebal = full_rebal[-max_dates:]
    mkt_live = merged[merged["date"] >= live_rebal[0]][
        ["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]
    ].copy()
    audit_df = pd.read_csv(out_tables / "llm_limitations_audit.csv") if (out_tables / "llm_limitations_audit.csv").is_file() else pd.DataFrame()
    audit_by_var = audit_df.set_index("variant").to_dict(orient="index") if not audit_df.empty else {}

    bench_rows: List[Dict[str, Any]] = []
    nav_curves: Dict[str, pd.DataFrame] = {}

    def _add_existing_variant(label: str, dec_csv: Path, token_key: Optional[str]) -> None:
        if not dec_csv.is_file():
            return
        d_df = pd.read_csv(dec_csv, parse_dates=["date"])
        d_df["date"] = pd.to_datetime(d_df["date"]).dt.normalize()
        d_df = d_df[d_df["date"].isin(live_rebal)].copy()
        sig = allocate_weights_with_hysteresis(
            d_df, live_rebal, score_col="judge_score", exposure_col="max_equity_exposure",
            top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
        )
        res = run_backtest(mkt_live, sig, bt_cfg)
        nav_curves[label] = res.daily_nav
        ic, hit, t2 = _rank_ic_stats(d_df, fwd_df)
        aud = audit_by_var.get(token_key or label, {})
        tot_tok = int(aud.get("est_total_tokens", 0)) if pd.notna(aud.get("est_total_tokens")) else 0
        calls = int(aud.get("est_api_calls", 0)) if pd.notna(aud.get("est_api_calls")) else 0
        cost_vnd = float(aud.get("est_cost_vnd_ref", 0.0)) if pd.notna(aud.get("est_cost_vnd_ref")) else 0.0
        leaks = int(aud.get("n_real_ticker_leaks", 0)) if pd.notna(aud.get("n_real_ticker_leaks")) else 0
        m = res.metrics
        bench_rows.append({
            "variant": label,
            "api_calls": calls,
            "total_tokens": tot_tok,
            "tokens_per_date": round(tot_tok / len(live_rebal), 1) if tot_tok > 0 else 0.0,
            "est_cost_vnd": round(cost_vnd, 0),
            "pct_of_bm02_budget": round(100.0 * cost_vnd / BM02_BUDGET_VND, 4),
            "n_real_ticker_leaks": leaks,
            "mean_rank_ic": round(ic, 4),
            "rank_ic_hit_rate": round(hit, 4),
            "top2_excess_fwd5": round(t2, 4),
            "total_return": m["total_return"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "n_executed_trades": m["n_executed_trades"],
        })

    _add_existing_variant("M5_rule", out_tables / "multi_agent_decisions_m5.csv", None)
    _add_existing_variant("M5_llm_v1", out_tables / "multi_agent_decisions_m5_llm.csv", "M5_llm_v1")
    _add_existing_variant("M5_llm_v2", out_tables / "multi_agent_decisions_m5_llm_v2.csv", "M5_llm_v2")
    _add_existing_variant("M5_llm_v2_pit31", out_tables / "multi_agent_decisions_m5_llm_v2_pit31.csv", "M5_llm_v2_pit31")

    # 60-Date 0-Token Self-Learning OnlineHedge
    bot_live_hedge = SelfLearningHOSEBot(mode="online_hedge", anonymize_tickers=True)
    dec_hedge, _ = _evaluate_bot_on_dates(
        bot=bot_live_hedge, panel_df=merged, rebalance_dates=live_rebal,
        fundamental_df=strict_fund, news_df=news_df,
        realized_lookup=realized_lookup, settle_by_date=settle_by_date,
    )
    sig_hedge = allocate_weights_with_hysteresis(
        dec_hedge, live_rebal, score_col="judge_score", exposure_col="max_equity_exposure",
        top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
    )
    res_hedge = run_backtest(mkt_live, sig_hedge, bt_cfg)
    nav_curves["M5_OnlineHedge_0Tok"] = res_hedge.daily_nav
    ic_h, hit_h, t2_h = _rank_ic_stats(dec_hedge, fwd_df)
    bench_rows.append({
        "variant": "M5_SelfLearning_OnlineHedge_0Tok",
        "api_calls": 0,
        "total_tokens": 0,
        "tokens_per_date": 0.0,
        "est_cost_vnd": 0.0,
        "pct_of_bm02_budget": 0.0,
        "n_real_ticker_leaks": 0,
        "mean_rank_ic": round(ic_h, 4),
        "rank_ic_hit_rate": round(hit_h, 4),
        "top2_excess_fwd5": round(t2_h, 4),
        "total_return": res_hedge.metrics["total_return"],
        "sharpe_ratio": res_hedge.metrics["sharpe_ratio"],
        "max_drawdown": res_hedge.metrics["max_drawdown"],
        "n_executed_trades": res_hedge.metrics["n_executed_trades"],
    })

    # Live M6 Self-Learning Compact LLM Bot
    if run_live_llm:
        client = LLMClient(
            provider=provider,
            model_name=model_name,
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            num_predict=None,
        )
        client.reset_usage_stats()
        bot_m6 = SelfLearningHOSEBot(
            mode="llm_compact",
            llm_client=client,
            anonymize_tickers=True,
            reflect_every_k=reflect_every_k,
        )
        ckpt = out_logs / "self_learning_bot_traces.jsonl"
        dec_m6, snaps_m6 = _evaluate_bot_on_dates(
            bot=bot_m6,
            panel_df=merged,
            rebalance_dates=live_rebal,
            fundamental_df=strict_fund,
            news_df=news_df,
            realized_lookup=realized_lookup,
            settle_by_date=settle_by_date,
            checkpoint_jsonl=ckpt,
        )
        dec_m6.to_csv(out_tables / "multi_agent_decisions_m6_self_learning.csv", index=False, encoding="utf-8-sig")
        save_snapshots_jsonl(snaps_m6, ckpt)
        bot_m6.memory.save(out_mem / "self_learning_bot_memory.json", bot_m6.hedge_learner)

        usage = client.get_usage_summary()
        in_tok = int(usage["est_input_tokens"])
        out_tok = int(usage["est_output_tokens"])
        tot_tok = int(usage["est_total_tokens"])
        cost_usd = in_tok / 1e6 * REF_INPUT_USD_PER_1M + out_tok / 1e6 * REF_OUTPUT_USD_PER_1M
        cost_vnd = cost_usd * VND_PER_USD

        sig_m6 = allocate_weights_with_hysteresis(
            dec_m6, live_rebal, score_col="judge_score", exposure_col="max_equity_exposure",
            top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
        )
        res_m6 = run_backtest(mkt_live, sig_m6, bt_cfg)
        nav_curves["M6_SelfLearning_CompactLLM"] = res_m6.daily_nav
        ic_6, hit_6, t2_6 = _rank_ic_stats(dec_m6, fwd_df)
        bench_rows.append({
            "variant": "M6_SelfLearning_LLM_Compact",
            "api_calls": int(usage["total_calls"]),
            "total_tokens": tot_tok,
            "tokens_per_date": round(tot_tok / len(live_rebal), 1),
            "est_cost_vnd": round(cost_vnd, 0),
            "pct_of_bm02_budget": round(100.0 * cost_vnd / BM02_BUDGET_VND, 4),
            "n_real_ticker_leaks": _count_real_ticker_leaks(snaps_m6),
            "mean_rank_ic": round(ic_6, 4),
            "rank_ic_hit_rate": round(hit_6, 4),
            "top2_excess_fwd5": round(t2_6, 4),
            "total_return": res_m6.metrics["total_return"],
            "sharpe_ratio": res_m6.metrics["sharpe_ratio"],
            "max_drawdown": res_m6.metrics["max_drawdown"],
            "n_executed_trades": res_m6.metrics["n_executed_trades"],
        })

    bench_df = pd.DataFrame(bench_rows)
    ref_v2p = bench_df.loc[bench_df["variant"] == "M5_llm_v2_pit31", "total_tokens"]
    base_tok = float(ref_v2p.iloc[0]) if not ref_v2p.empty and float(ref_v2p.iloc[0]) > 0 else np.nan
    bench_df["token_savings_vs_v2_pit31_pct"] = (
        ((1.0 - bench_df["total_tokens"] / base_tok) * 100.0).round(2)
        if np.isfinite(base_tok)
        else np.nan
    )

    out_csv = out_tables / "self_learning_token_efficiency_benchmark.csv"
    bench_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    _save_self_learning_figure(wh_df, bench_df, nav_curves, out_figs / "self_learning_bot_analysis.png")
    logger.info(f"Saved Self-Learning & Token-Efficiency Benchmark -> {out_csv}")
    return bench_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Causal Self-Learning & Token-Optimized Bot Benchmark.")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--max-dates", type=int, default=60)
    parser.add_argument("--reflect-k", type=int, default=10)
    parser.add_argument("--offline-only", action="store_true", help="Run only 0-token OnlineHedge without LLM API calls")
    args = parser.parse_args()

    try:
        df = run_self_learning_benchmark(
            run_live_llm=not args.offline_only,
            provider=args.provider,
            model_name=args.model,
            max_dates=args.max_dates,
            reflect_every_k=args.reflect_k,
        )
    except LLMQuotaExhaustedError as exc:
        logger.error(f"Hết quota LLM trong khi chạy Self-Learning Bot: {exc}")
        raise SystemExit(2)

    print("\n=== SELF-LEARNING & TOKEN-EFFICIENCY BENCHMARK (60 REBALANCE DATES) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
