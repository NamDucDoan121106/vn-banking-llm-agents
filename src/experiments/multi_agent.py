"""Multi-Agent & Hybrid Ablation Runner (M1..M5) on Out-of-Sample Walk-Forward Window.

Supports:
- `--mode rule`: full 1,172-session OOS evaluation using deterministic specialist
  agents, Regime exposure control, Turnover Hysteresis, and ML Logistic prior.
- `--mode llm`: live LLM Multi-Agent evaluation (Ollama/Gemini/OpenAI/Anthropic)
  on a configurable slice of recent rebalance dates with SHA-256 caching and full
  JSONL reasoning traces.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.agents.orchestrator import (
    MultiAgentOrchestrator,
    allocate_weights_with_hysteresis,
    save_snapshots_jsonl,
)
from src.agents.schemas import MultiAgentSnapshot
from src.backtest.engine import BacktestConfig, run_backtest
from src.llm.client import LLMClient, LLMQuotaExhaustedError, get_llm_client_from_config
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, LOGS_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("multi_agent_ablation")


def _evaluate_orchestrator_on_dates(
    orchestrator: MultiAgentOrchestrator,
    panel_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    fundamental_df: Optional[pd.DataFrame] = None,
    news_df: Optional[pd.DataFrame] = None,
    ml_prior_col: Optional[str] = None,
    checkpoint_jsonl: Optional[Path] = None,
) -> Tuple[pd.DataFrame, List[MultiAgentSnapshot]]:
    """Run Multi-Agent evaluation on every rebalance date with optional JSONL checkpointing."""
    all_snapshots: List[MultiAgentSnapshot] = []
    score_rows: List[Dict[str, Any]] = []

    if checkpoint_jsonl is not None:
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_jsonl.write_text("", encoding="utf-8")

    for idx, d in enumerate(rebalance_dates, start=1):
        day_panel = panel_df[panel_df["date"] == d]
        snaps = orchestrator.evaluate_day(
            day_panel=day_panel,
            fundamental_df=fundamental_df,
            news_df=news_df,
            ml_prior_col=ml_prior_col,
        )
        all_snapshots.extend(snaps)
        if orchestrator.mode == "llm" and (idx == 1 or idx % 5 == 0 or idx == len(rebalance_dates)):
            logger.info(f"[{idx}/{len(rebalance_dates)}] Completed LLM rebalance date {d.strftime('%Y-%m-%d')}")
        if checkpoint_jsonl is not None and snaps:
            with checkpoint_jsonl.open("a", encoding="utf-8") as ck_f:
                for snap in snaps:
                    ck_f.write(snap.model_dump_json() + "\n")
        for snap in snaps:
            score_rows.append({
                "date": pd.to_datetime(snap.as_of),
                "ticker": snap.ticker,
                "judge_score": snap.judge.target_score,
                "judge_action": snap.judge.action,
                "judge_conviction": snap.judge.conviction,
                "max_equity_exposure": snap.regime.max_equity_exposure,
                "market_regime": snap.regime.regime,
                "tech_score": snap.technical.score,
                "news_score": snap.news.score,
                "fund_pit_status": snap.fundamental.pit_status,
            })

    return pd.DataFrame(score_rows), all_snapshots


def _save_ablation_plot(
    nav_curves: Dict[str, pd.DataFrame],
    figures_dir: Path,
    filename: str = "multi_agent_ablation_curves.png",
    title: str = "Ablation Study: Benchmarks vs ML vs Regime-Gated Multi-Agent (HOSE OOS)",
) -> None:
    try:
        import matplotlib.pyplot as plt

        figures_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(12, 6))
        for label, df_nav in nav_curves.items():
            if df_nav.empty:
                continue
            norm = df_nav["nav"] / df_nav["nav"].iloc[0]
            plt.plot(df_nav["date"], norm, label=label, linewidth=1.7)
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Normalized NAV (Start = 1.0)")
        plt.legend(loc="best", fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(figures_dir / filename, dpi=180)
        plt.close()
    except Exception as exc:
        logger.warning(f"Could not save ablation plot: {exc}")


def run_multi_agent_ablation(
    mode: str = "rule",
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    use_news: bool = True,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    judge_model_name: Optional[str] = None,
    max_rebalance_dates: Optional[int] = None,
    decision_every_n_days: Optional[int] = None,
    top_k: Optional[int] = None,
    anonymize_tickers: bool = False,
    output_suffix: str = "",
    pit_fundamentals: str = "none",
) -> Tuple[pd.DataFrame, pd.DataFrame, List[MultiAgentSnapshot]]:
    """Run end-to-end M1..M5 ablation over the Walk-Forward OOS period."""
    cfg = load_config()
    rebal_n = int(decision_every_n_days or cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(top_k or cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_logs = Path(logs_dir) if logs_dir else LOGS_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    oos_preds = pd.read_parquet(src_oos)
    oos_preds["date"] = pd.to_datetime(oos_preds["date"]).dt.normalize()

    # Merge OOS ML predictions onto full technical features strictly within OOS window
    pred_cols = [c for c in oos_preds.columns if c.startswith("pred_")]
    merged = tech_df.merge(
        oos_preds[["date", "ticker"] + pred_cols],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )
    merged = detect_market_regimes(merged)
    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)

    news_df: Optional[pd.DataFrame] = None
    if use_news:
        struct_news = RESEARCH_DATA_DIR / "news_structured_pit.parquet"
        raw_clean_news = RESEARCH_DATA_DIR / "news_clean.parquet"
        resolved_news = Path(news_path) if news_path else (struct_news if struct_news.is_file() else raw_clean_news)
        if resolved_news.is_file():
            news_df = pd.read_parquet(resolved_news)
            logger.info(f"Loaded PIT news dataset: {resolved_news} ({len(news_df)} rows)")

    fund_df: Optional[pd.DataFrame] = None
    if pit_fundamentals != "none":
        from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables

        calendar = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
        strict_df, sens_df = build_track_b_pit_fundamental_tables(market_calendar=calendar)
        fund_df = strict_df if pit_fundamentals == "strict31" else sens_df
        logger.info(
            f"Loaded PIT fundamentals ({pit_fundamentals}): "
            f"{int(fund_df['pit_eligible'].sum())} eligible bank-quarters"
        )

    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    rebalance_dates = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    if max_rebalance_dates is not None and max_rebalance_dates > 0:
        rebalance_dates = rebalance_dates[-max_rebalance_dates:]
        min_d = rebalance_dates[0]
        merged = merged[merged["date"] >= min_d].copy()

    oos_market = merged[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
    all_tickers = sorted(oos_market["ticker"].unique().tolist())

    llm_client: Optional[LLMClient] = None
    judge_llm_client: Optional[LLMClient] = None
    if mode == "llm":
        eff_provider = provider or cfg.get("llm", {}).get("provider", "ollama")
        roles_cfg = cfg.get("llm", {}).get("roles", {})
        if provider or model_name:
            llm_client = LLMClient(
                provider=eff_provider,
                model_name=model_name or roles_cfg.get("agent", "qwen2.5:3b"),
                temperature=0.0,
                seed=42,
                num_ctx=6144,
                num_predict=None,
            )
        else:
            llm_client = get_llm_client_from_config("agent")
            if llm_client.num_ctx is None:
                llm_client.num_ctx = 6144

        if provider or judge_model_name or model_name:
            judge_llm_client = LLMClient(
                provider=eff_provider,
                model_name=judge_model_name or model_name or roles_cfg.get("judge", "qwen2.5:3b"),
                temperature=0.0,
                seed=42,
                num_ctx=6144,
                num_predict=None,
            )
        else:
            judge_llm_client = get_llm_client_from_config("judge")
            if judge_llm_client.num_ctx is None:
                judge_llm_client.num_ctx = 6144

    metrics_rows: List[Dict[str, Any]] = []
    nav_curves: Dict[str, pd.DataFrame] = {}

    # M1: Buy & Hold 7 Banks
    ew_w = 1.0 / len(all_tickers)
    sig_m1 = pd.DataFrame([
        {"date": rebalance_dates[0], "ticker": t, "target_weight": ew_w}
        for t in all_tickers
    ])
    res_m1 = run_backtest(oos_market, sig_m1, bt_cfg)
    nav_curves["M1_BuyHold_7Banks"] = res_m1.daily_nav
    metrics_rows.append({"strategy": "M1_BuyHold_7Banks", **res_m1.metrics})

    # M2 & M3: ML Logistic Baseline (raw vs Regime + Hysteresis)
    if "pred_ML_Logistic" in merged.columns:
        sig_m2 = allocate_weights_with_hysteresis(
            merged.assign(_no_cap=1.0),
            rebalance_dates=rebalance_dates,
            score_col="pred_ML_Logistic",
            exposure_col="_no_cap",
            top_k=eff_top_k,
            entry_threshold=0.0,
            hold_threshold=0.0,
            switch_margin=0.0,
        )
        res_m2 = run_backtest(oos_market, sig_m2, bt_cfg)
        nav_curves["M2_ML_Logistic_PosFilter"] = res_m2.daily_nav
        metrics_rows.append({"strategy": "M2_ML_Logistic_PosFilter", **res_m2.metrics})

        sig_m3 = allocate_weights_with_hysteresis(
            merged,
            rebalance_dates=rebalance_dates,
            score_col="pred_ML_Logistic",
            exposure_col="max_equity_exposure",
            top_k=eff_top_k,
            entry_threshold=0.01,
            hold_threshold=-0.015,
            switch_margin=0.04,
        )
        res_m3 = run_backtest(oos_market, sig_m3, bt_cfg)
        nav_curves["M3_ML_Regime_Hysteresis"] = res_m3.daily_nav
        metrics_rows.append({"strategy": "M3_ML_Regime_Hysteresis", **res_m3.metrics})

    ml_prior_name = "pred_ML_Logistic" if "pred_ML_Logistic" in merged.columns else None

    # When running Live LLM mode, also include deterministic Rule M4 & M5 on the exact same OOS window
    if mode == "llm":
        for r_label, r_prior in [("M4_MultiAgent_rule", None), ("M5_Hybrid_ML_MultiAgent_rule", ml_prior_name)]:
            orch_r = MultiAgentOrchestrator(mode="rule")
            df_r, _ = _evaluate_orchestrator_on_dates(
                orchestrator=orch_r,
                panel_df=merged,
                rebalance_dates=rebalance_dates,
                fundamental_df=fund_df,
                news_df=news_df,
                ml_prior_col=r_prior,
            )
            sig_r = allocate_weights_with_hysteresis(
                df_r,
                rebalance_dates=rebalance_dates,
                score_col="judge_score",
                exposure_col="max_equity_exposure",
                top_k=eff_top_k,
                entry_threshold=0.06,
                hold_threshold=-0.10,
                switch_margin=0.22,
            )
            res_r = run_backtest(oos_market, sig_r, bt_cfg)
            nav_curves[r_label] = res_r.daily_nav
            metrics_rows.append({"strategy": r_label, **res_r.metrics})

    workers = 1
    use_batch_day = mode == "llm"

    # M4: Multi-Agent (without ML prior)
    orch_m4 = MultiAgentOrchestrator(
        mode=mode,
        llm_client=llm_client,
        judge_llm_client=llm_client,
        max_workers=workers,
        batch_day_llm=use_batch_day,
        anonymize_tickers=anonymize_tickers,
    )  # type: ignore[arg-type]
    df_m4, snaps_m4 = _evaluate_orchestrator_on_dates(
        orchestrator=orch_m4,
        panel_df=merged,
        rebalance_dates=rebalance_dates,
        fundamental_df=fund_df,
        news_df=news_df,
        ml_prior_col=None,
    )
    sig_m4 = allocate_weights_with_hysteresis(
        df_m4,
        rebalance_dates=rebalance_dates,
        score_col="judge_score",
        exposure_col="max_equity_exposure",
        top_k=eff_top_k,
        entry_threshold=0.06,
        hold_threshold=-0.10,
        switch_margin=0.22,
    )
    res_m4 = run_backtest(oos_market, sig_m4, bt_cfg)
    nav_curves[f"M4_MultiAgent_{mode}"] = res_m4.daily_nav
    metrics_rows.append({"strategy": f"M4_MultiAgent_{mode}", **res_m4.metrics})

    # M5: Hybrid ML + Multi-Agent
    orch_m5 = MultiAgentOrchestrator(
        mode=mode,
        llm_client=llm_client,
        judge_llm_client=judge_llm_client,
        max_workers=workers,
        batch_day_llm=use_batch_day,
        anonymize_tickers=anonymize_tickers,
    )  # type: ignore[arg-type]
    suffix_tag = f"_{output_suffix.strip()}" if output_suffix.strip() else ""
    ckpt_path = out_logs / f"multi_agent_traces_m5_{mode}{suffix_tag}.jsonl" if mode == "llm" else None
    df_m5, snaps_m5 = _evaluate_orchestrator_on_dates(
        orchestrator=orch_m5,
        panel_df=merged,
        rebalance_dates=rebalance_dates,
        fundamental_df=fund_df,
        news_df=news_df,
        ml_prior_col=ml_prior_name,
        checkpoint_jsonl=ckpt_path,
    )
    sig_m5 = allocate_weights_with_hysteresis(
        df_m5,
        rebalance_dates=rebalance_dates,
        score_col="judge_score",
        exposure_col="max_equity_exposure",
        top_k=eff_top_k,
        entry_threshold=0.06,
        hold_threshold=-0.10,
        switch_margin=0.22,
    )
    res_m5 = run_backtest(oos_market, sig_m5, bt_cfg)
    nav_curves[f"M5_Hybrid_ML_MultiAgent_{mode}"] = res_m5.daily_nav
    metrics_rows.append({"strategy": f"M5_Hybrid_ML_MultiAgent_{mode}", **res_m5.metrics})

    metrics_df = pd.DataFrame(metrics_rows)
    if mode == "llm" or (max_rebalance_dates is not None and max_rebalance_dates > 0):
        metrics_csv = out_tables / f"multi_agent_live_{mode}{suffix_tag}_benchmark.csv"
        decisions_csv = out_tables / f"multi_agent_decisions_m5_{mode}{suffix_tag}.csv"
        fig_name = f"multi_agent_live_{mode}{suffix_tag}_curves.png"
        fig_title = f"Head-to-Head OOS Benchmark: Rule vs Live LLM Multi-Agent ({len(rebalance_dates)} Rebalance Periods)"
    else:
        metrics_csv = out_tables / f"multi_agent_ablation_metrics{suffix_tag}.csv"
        decisions_csv = out_tables / f"multi_agent_decisions_m5{suffix_tag}.csv"
        fig_name = f"multi_agent_ablation_curves{suffix_tag}.png"
        fig_title = "Ablation Study: Benchmarks vs ML vs Regime-Gated Multi-Agent (HOSE OOS)"

    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    df_m5.to_csv(decisions_csv, index=False, encoding="utf-8-sig")
    save_snapshots_jsonl(snaps_m5, out_logs / f"multi_agent_traces_m5_{mode}{suffix_tag}.jsonl")
    _save_ablation_plot(nav_curves, out_figs, filename=fig_name, title=fig_title)

    logger.info(
        f"Multi-Agent ablation ({mode}) completed on {len(rebalance_dates)} rebalance dates; "
        f"traces={len(snaps_m5)}"
    )
    return metrics_df, df_m5, snaps_m5


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Agent & Hybrid Ablation.")
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--max-dates", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None, help="Max positions held simultaneously")
    parser.add_argument("--news-path", type=Path, default=None)
    parser.add_argument("--no-news", action="store_true", help="Disable news input for clean ablation")
    parser.add_argument("--anonymize", action="store_true", help="Anonymize ticker symbols in LLM prompts")
    parser.add_argument("--output-suffix", default="", help="Optional suffix for benchmark output files (e.g. v2)")
    parser.add_argument(
        "--pit-fundamentals",
        choices=["none", "strict31", "statutory56"],
        default="none",
        help="Optional PIT fundamental schedule for Multi-Agent evaluation",
    )
    args = parser.parse_args()

    try:
        metrics_df, _, snaps = run_multi_agent_ablation(
            mode=args.mode,
            provider=args.provider,
            model_name=args.model,
            judge_model_name=args.judge_model,
            max_rebalance_dates=args.max_dates,
            top_k=args.top_k,
            news_path=args.news_path,
            use_news=not args.no_news,
            anonymize_tickers=args.anonymize,
            output_suffix=args.output_suffix,
            pit_fundamentals=args.pit_fundamentals,
        )
    except LLMQuotaExhaustedError as exc:
        logger.error(
            "Dừng thực nghiệm do hết quota LLM. Chạy lại cùng lệnh sau khi quota reset "
            "(các kỳ đã hoàn thành sẽ đọc từ cache) hoặc đổi --judge-model. Chi tiết: "
            f"{exc}"
        )
        raise SystemExit(2)
    cols = [
        "strategy", "total_return", "cagr", "sharpe_ratio", "sortino_ratio",
        "max_drawdown", "excess_return", "n_executed_trades", "total_costs_pct",
    ]
    show = [c for c in cols if c in metrics_df.columns]
    print("\n=== MULTI-AGENT ABLATION METRICS ===")
    print(metrics_df[show].to_string(index=False))
    if snaps:
        print("\n=== SAMPLE MULTI-AGENT TRACE (LAST SNAPSHOT) ===")
        print(snaps[-1].model_dump_json(indent=2))


if __name__ == "__main__":
    main()
