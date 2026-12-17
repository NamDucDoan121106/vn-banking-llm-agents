"""Empirical Benchmark: Single-Pass Council (M5/M6) vs Adversarial Debate + Risk Veto (M7).

Evaluates:
- Part A (Full OOS, 1,172 sessions, 0 LLM tokens):
  `M5_SinglePass_rule` vs `M7_Debate_R1_NoVeto_rule` vs `M7_Debate_R1_Veto_rule` vs `M7_Debate_R2_Veto_rule`.
- Part B (60-Date Live OOS Window, 297 sessions, `top_k=3`, 50 bps):
  Compares Single-Pass baselines (`M5_rule`, `M5_llm_v2_pit31`, `M5_OnlineHedge_0Tok`, `M6_SelfLearning_LLM_Compact`)
  against Adversarial Multi-Round Debate + Risk/Compliance Veto (`M7_Debate_*_rule` and `M7_Debate_*_LLM`)
  across return, Sharpe, drawdown, RankIC, veto intervention rate, leakage audit, and LLM token cost.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.agents.debate_veto import DebateVetoOrchestrator, save_debate_traces_jsonl
from src.agents.orchestrator import MultiAgentOrchestrator, allocate_weights_with_hysteresis
from src.agents.schemas import DebateVetoTrace
from src.agents.self_learning_bot import REAL_TICKER_RE
from src.backtest.engine import BacktestConfig, run_backtest
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.regime.detector import detect_market_regimes
from src.reporting.llm_audit import (
    BM02_BUDGET_VND,
    REF_INPUT_USD_PER_1M,
    REF_OUTPUT_USD_PER_1M,
    VND_PER_USD,
)
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, LOGS_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("debate_veto_benchmark")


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


def _evaluate_debate_on_dates(
    orchestrator: DebateVetoOrchestrator,
    panel_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    fundamental_df: Optional[pd.DataFrame],
    news_df: Optional[pd.DataFrame],
    base_exposure_by_date: Dict[pd.Timestamp, float],
    checkpoint_jsonl: Optional[Path] = None,
    log_prefix: str = "DebateVeto",
) -> Tuple[pd.DataFrame, pd.DataFrame, List[DebateVetoTrace]]:
    """Run DebateVetoOrchestrator across rebalance dates, returning both post-veto and pre-veto decision tables."""
    all_traces: List[DebateVetoTrace] = []
    veto_rows: List[Dict[str, Any]] = []
    noveto_rows: List[Dict[str, Any]] = []

    if checkpoint_jsonl is not None:
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_jsonl.write_text("", encoding="utf-8")

    for idx, d in enumerate(rebalance_dates, start=1):
        day_panel = panel_df[panel_df["date"] == d]
        snaps, traces = orchestrator.evaluate_day(
            day_panel=day_panel,
            fundamental_df=fundamental_df,
            news_df=news_df,
            ml_prior_col="pred_ML_Logistic",
        )
        all_traces.extend(traces)
        if orchestrator.mode == "llm" and (idx == 1 or idx % 5 == 0 or idx == len(rebalance_dates)):
            logger.info(f"[{idx}/{len(rebalance_dates)}] Completed {log_prefix} date {d.strftime('%Y-%m-%d')}")
        if checkpoint_jsonl is not None and traces:
            with checkpoint_jsonl.open("a", encoding="utf-8") as fh:
                for tr in traces:
                    fh.write(tr.model_dump_json() + "\n")

        base_exp = float(base_exposure_by_date.get(d, 1.0))
        for snap, tr in zip(snaps, traces):
            dt = pd.to_datetime(tr.as_of).normalize()
            b_last = tr.bull_arguments[-1]
            s_last = tr.bear_arguments[-1]
            veto_rows.append({
                "date": dt,
                "ticker": tr.ticker,
                "judge_score": float(snap.judge.target_score),
                "judge_action": snap.judge.action,
                "judge_conviction": float(snap.judge.conviction),
                "max_equity_exposure": float(snap.regime.max_equity_exposure),
                "market_regime": snap.regime.regime,
                "bull_conviction": float(b_last.conviction),
                "bear_conviction": float(s_last.conviction),
                "debate_spread": float(tr.debate_spread),
                "veto_triggered": bool(tr.risk_veto.veto_triggered),
                "veto_severity": tr.risk_veto.severity,
                "exposure_multiplier": float(tr.risk_veto.exposure_multiplier),
            })
            noveto_rows.append({
                "date": dt,
                "ticker": tr.ticker,
                "judge_score": float(tr.preliminary_judge.target_score),
                "judge_action": tr.preliminary_judge.action,
                "judge_conviction": float(tr.preliminary_judge.conviction),
                "max_equity_exposure": base_exp,
                "market_regime": snap.regime.regime,
                "bull_conviction": float(b_last.conviction),
                "bear_conviction": float(s_last.conviction),
                "debate_spread": float(tr.debate_spread),
                "veto_triggered": False,
                "veto_severity": "NONE",
                "exposure_multiplier": 1.0,
            })

    return pd.DataFrame(veto_rows), pd.DataFrame(noveto_rows), all_traces


def _evaluate_single_pass_rule_on_dates(
    panel_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    fundamental_df: Optional[pd.DataFrame],
    news_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    orch = MultiAgentOrchestrator(mode="rule", anonymize_tickers=False)
    rows: List[Dict[str, Any]] = []
    for d in rebalance_dates:
        day_panel = panel_df[panel_df["date"] == d]
        for snap in orch.evaluate_day(
            day_panel=day_panel,
            fundamental_df=fundamental_df,
            news_df=news_df,
            ml_prior_col="pred_ML_Logistic",
        ):
            rows.append({
                "date": pd.to_datetime(snap.as_of).normalize(),
                "ticker": snap.ticker,
                "judge_score": float(snap.judge.target_score),
                "judge_action": snap.judge.action,
                "max_equity_exposure": float(snap.regime.max_equity_exposure),
                "market_regime": snap.regime.regime,
            })
    return pd.DataFrame(rows)


def _count_trace_ticker_leaks(traces: List[DebateVetoTrace]) -> int:
    leaks = 0
    for tr in traces:
        texts = (
            [b.thesis for b in tr.bull_arguments]
            + [s.thesis for s in tr.bear_arguments]
            + [str(tr.preliminary_judge.rationale or ""), str(tr.risk_veto.rationale or ""), str(tr.final_snapshot.judge.rationale or "")]
        )
        if any(REAL_TICKER_RE.search(str(txt or "")) for txt in texts):
            leaks += 1
    return leaks


def _veto_rates(dec_df: pd.DataFrame) -> Tuple[float, float]:
    if dec_df.empty or "veto_triggered" not in dec_df.columns:
        return 0.0, 0.0
    v_rate = float(dec_df["veto_triggered"].astype(bool).mean() * 100.0)
    h_rate = float((dec_df["veto_severity"] == "HARD_VETO").mean() * 100.0) if "veto_severity" in dec_df.columns else 0.0
    return round(v_rate, 2), round(h_rate, 2)


def _save_debate_veto_figure(
    bench_df: pd.DataFrame,
    nav_full: Dict[str, pd.DataFrame],
    nav_live: Dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))

        # Panel 1: Token Cost vs Sharpe Frontier (60-date OOS)
        for _, r in bench_df.iterrows():
            toks = float(r["tokens_per_date"])
            sh = float(r["sharpe_ratio"])
            arch = str(r["architecture"])
            if "Debate" in arch and "LLM" in str(r["variant"]):
                col = "#9b59b6"
            elif "Debate" in arch:
                col = "#2ecc71"
            elif toks == 0:
                col = "#1f77b4"
            else:
                col = "#e67e22"
            axes[0].scatter(toks, sh, s=90, color=col, zorder=4)
            short_lbl = (
                str(r["variant"])
                .replace("_SelfLearning", "")
                .replace("_SinglePass", "")
                .replace("_Debate", "")
                .replace("_0Tok", "")
            )
            axes[0].annotate(short_lbl, (toks, sh), textcoords="offset points", xytext=(4, 4), fontsize=7.0)
        axes[0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        axes[0].set_title("Single-Pass vs Debate+Veto Frontier (60 Dates)")
        axes[0].set_xlabel("Tokens / Rebalance Date (0 = Rule/Hedge)")
        axes[0].set_ylabel("Net Portfolio Sharpe Ratio")
        axes[0].grid(alpha=0.25)

        # Panel 2: Full-OOS Normalized NAV Curves (Rule Mode, 0 Tokens)
        for lbl, ndf in nav_full.items():
            if ndf.empty:
                continue
            norm = ndf["nav"] / ndf["nav"].iloc[0]
            lw = 2.1 if "Veto" in lbl and "NoVeto" not in lbl else 1.5
            axes[1].plot(ndf["date"], norm, linewidth=lw, label=lbl)
        axes[1].set_title("Full OOS (1,172 Sessions, 0 Tokens)")
        axes[1].set_xlabel("Date")
        axes[1].set_ylabel("Normalized NAV (Start = 1.0)")
        axes[1].legend(loc="best", fontsize=7.5)
        axes[1].grid(alpha=0.25)

        # Panel 3: 60-Date Live OOS NAV Curves
        for lbl, ndf in nav_live.items():
            if ndf.empty:
                continue
            norm = ndf["nav"] / ndf["nav"].iloc[0]
            lw = 2.1 if "M7" in lbl else 1.5
            axes[2].plot(ndf["date"], norm, linewidth=lw, label=lbl)
        axes[2].set_title("60-Date Live OOS: Single-Pass vs Debate+Veto")
        axes[2].set_xlabel("Date")
        axes[2].set_ylabel("Normalized NAV (Start = 1.0)")
        axes[2].legend(loc="best", fontsize=7.0)
        axes[2].grid(alpha=0.25)

        fig.suptitle("Single-Pass Council vs Multi-Round Adversarial Debate + Risk/Compliance Veto", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save debate-veto figure: {exc}")


def run_debate_veto_benchmark(
    run_live_llm: bool = True,
    run_r2: bool = True,
    provider: str = "gemini",
    model_name: str = "gemini-3.1-flash-lite",
    max_dates: int = 60,
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Full-OOS rule ablation + 60-date Single-Pass vs Adversarial Debate+Veto benchmark."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    src_news = Path(news_path) if news_path else RESEARCH_DATA_DIR / "news_structured_pit.parquet"

    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_logs = Path(logs_dir) if logs_dir else LOGS_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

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

    base_exposure_by_date: Dict[pd.Timestamp, float] = {
        pd.to_datetime(d).normalize(): float(grp["max_equity_exposure"].iloc[0])
        for d, grp in merged.groupby("date")
    }

    news_df = pd.read_parquet(src_news) if src_news.is_file() else None
    calendar = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
    strict_fund, _ = build_track_b_pit_fundamental_tables(market_calendar=calendar)

    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    full_rebal = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    mkt_full = merged[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()

    def _run_bt(dec_df: pd.DataFrame, mkt: pd.DataFrame, dates: List[pd.Timestamp]):
        sig = allocate_weights_with_hysteresis(
            dec_df,
            dates,
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=eff_top_k,
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.22,
        )
        return run_backtest(mkt, sig, bt_cfg)

    # =========================================================================
    # Part A: Full OOS 0-Token Architecture Ablation (1,172 sessions)
    # =========================================================================
    dec_m5_full = _evaluate_single_pass_rule_on_dates(merged, full_rebal, strict_fund, news_df)
    dec_r1_veto_full, dec_r1_noveto_full, _ = _evaluate_debate_on_dates(
        DebateVetoOrchestrator(mode="rule", n_rounds=1, enable_veto=True, anonymize_tickers=True),
        merged, full_rebal, strict_fund, news_df, base_exposure_by_date,
    )
    dec_r2_veto_full, _, _ = _evaluate_debate_on_dates(
        DebateVetoOrchestrator(mode="rule", n_rounds=2, enable_veto=True, anonymize_tickers=True),
        merged, full_rebal, strict_fund, news_df, base_exposure_by_date,
    )

    full_specs = [
        ("M5_SinglePass_rule", "Single-Pass Council", 0, False, dec_m5_full),
        ("M7_Debate_R1_NoVeto_rule", "Multi-Agent Debate (No Veto)", 1, False, dec_r1_noveto_full),
        ("M7_Debate_R1_Veto_rule", "Debate + Risk Veto", 1, True, dec_r1_veto_full),
        ("M7_Debate_R2_Veto_rule", "Debate R2 + Risk Veto", 2, True, dec_r2_veto_full),
    ]
    full_rows: List[Dict[str, Any]] = []
    nav_full: Dict[str, pd.DataFrame] = {}
    for label, arch, nr, veto_on, d_df in full_specs:
        res = _run_bt(d_df, mkt_full, full_rebal)
        nav_full[label] = res.daily_nav
        ic, _, _ = _rank_ic_stats(d_df, fwd_df)
        vr, hvr = _veto_rates(d_df)
        m = res.metrics
        full_rows.append({
            "variant": label,
            "architecture": arch,
            "n_rounds": nr,
            "veto_enabled": veto_on,
            "veto_rate_pct": vr,
            "hard_veto_rate_pct": hvr,
            "mean_rank_ic": round(ic, 4),
            "total_return": m["total_return"],
            "cagr": m["cagr"],
            "sharpe_ratio": m["sharpe_ratio"],
            "sortino_ratio": m["sortino_ratio"],
            "max_drawdown": m["max_drawdown"],
            "n_executed_trades": m["n_executed_trades"],
            "total_costs_pct": m["total_costs_pct"],
        })
        logger.info(
            f"[Full OOS] {label}: Return={m['total_return']:+.2%}, "
            f"Sharpe={m['sharpe_ratio']:+.3f}, MaxDD={m['max_drawdown']:+.2%}, Veto={vr:.1f}%"
        )

    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(out_tables / "debate_veto_full_oos_ablation.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # Part B: 60-Date Live OOS Head-to-Head (Single-Pass vs Debate+Veto)
    # =========================================================================
    live_rebal = full_rebal[-max_dates:]
    mkt_live = merged[merged["date"] >= live_rebal[0]][
        ["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]
    ].copy()

    bench_rows: List[Dict[str, Any]] = []
    nav_live: Dict[str, pd.DataFrame] = {}

    # Load prior Single-Pass token stats from self_learning benchmark or llm_limitations_audit
    sl_csv = out_tables / "self_learning_token_efficiency_benchmark.csv"
    sl_by_var: Dict[str, Dict[str, Any]] = {}
    if sl_csv.is_file():
        sl_by_var = pd.read_csv(sl_csv).set_index("variant").to_dict(orient="index")

    def _append_bench_row(
        variant: str,
        architecture: str,
        n_rounds: int,
        veto_enabled: bool,
        dec_df: pd.DataFrame,
        api_calls: int,
        total_tokens: int,
        est_cost_vnd: float,
        leaks: int,
        keep_nav: bool = True,
    ) -> None:
        res = _run_bt(dec_df, mkt_live, live_rebal)
        if keep_nav:
            nav_live[variant] = res.daily_nav
        ic, hit, t2 = _rank_ic_stats(dec_df, fwd_df)
        vr, hvr = _veto_rates(dec_df)
        m = res.metrics
        bench_rows.append({
            "variant": variant,
            "architecture": architecture,
            "n_rounds": n_rounds,
            "veto_enabled": veto_enabled,
            "veto_rate_pct": vr,
            "hard_veto_rate_pct": hvr,
            "api_calls": int(api_calls),
            "total_tokens": int(total_tokens),
            "tokens_per_date": round(total_tokens / len(live_rebal), 1) if total_tokens > 0 else 0.0,
            "est_cost_vnd": round(float(est_cost_vnd), 0),
            "pct_of_bm02_budget": round(100.0 * float(est_cost_vnd) / BM02_BUDGET_VND, 4),
            "n_real_ticker_leaks": int(leaks),
            "mean_rank_ic": round(ic, 4),
            "rank_ic_hit_rate": round(hit, 4),
            "top2_excess_fwd5": round(t2, 4),
            "total_return": m["total_return"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "n_executed_trades": m["n_executed_trades"],
        })

    # 1. Single-Pass Baselines on exact live_rebal window
    _append_bench_row(
        "M5_SinglePass_rule",
        "Single-Pass Council (Rule)",
        0,
        False,
        dec_m5_full[dec_m5_full["date"].isin(live_rebal)].copy(),
        api_calls=0,
        total_tokens=0,
        est_cost_vnd=0.0,
        leaks=0,
    )
    for sp_label, sp_csv, sp_key, sp_arch in [
        ("M5_SinglePass_LLM_v2_pit31", out_tables / "multi_agent_decisions_m5_llm_v2_pit31.csv", "M5_llm_v2_pit31", "Single-Pass Council (LLM Batched)"),
        ("M6_SelfLearning_LLM_Compact", out_tables / "multi_agent_decisions_m6_self_learning.csv", "M6_SelfLearning_LLM_Compact", "Single-Pass Self-Learning (Compact LLM)"),
    ]:
        if sp_csv.is_file():
            df_sp = pd.read_csv(sp_csv, parse_dates=["date"])
            df_sp["date"] = pd.to_datetime(df_sp["date"]).dt.normalize()
            df_sp = df_sp[df_sp["date"].isin(live_rebal)].copy()
            if not df_sp.empty:
                info = sl_by_var.get(sp_key, {})
                _append_bench_row(
                    sp_label,
                    sp_arch,
                    0,
                    False,
                    df_sp,
                    api_calls=int(info.get("api_calls", 0) or 0),
                    total_tokens=int(info.get("total_tokens", 0) or 0),
                    est_cost_vnd=float(info.get("est_cost_vnd", 0.0) or 0.0),
                    leaks=int(info.get("n_real_ticker_leaks", 0) or 0),
                )

    if "M5_SelfLearning_OnlineHedge_0Tok" in sl_by_var:
        from src.agents.self_learning_bot import SelfLearningHOSEBot
        from src.experiments.self_learning import _build_realized_fwd_lookup, _evaluate_bot_on_dates

        r_lookup, s_by_date = _build_realized_fwd_lookup(oos_preds)
        dec_hedge, _ = _evaluate_bot_on_dates(
            SelfLearningHOSEBot(mode="online_hedge", anonymize_tickers=True),
            merged,
            live_rebal,
            strict_fund,
            news_df,
            r_lookup,
            s_by_date,
        )
        _append_bench_row(
            "M5_SelfLearning_OnlineHedge_0Tok",
            "Single-Pass OnlineHedge (0-Tok)",
            0,
            False,
            dec_hedge,
            api_calls=0,
            total_tokens=0,
            est_cost_vnd=0.0,
            leaks=0,
            keep_nav=False,
        )

    # 2. M7 Adversarial Debate + Veto (0-Token Rule Variants on 60 dates)
    _append_bench_row(
        "M7_Debate_R1_NoVeto_rule",
        "Debate R1 (Rule, No Veto)",
        1,
        False,
        dec_r1_noveto_full[dec_r1_noveto_full["date"].isin(live_rebal)].copy(),
        0, 0, 0.0, 0, keep_nav=False,
    )
    _append_bench_row(
        "M7_Debate_R1_Veto_rule",
        "Debate R1 + Risk Veto (Rule)",
        1,
        True,
        dec_r1_veto_full[dec_r1_veto_full["date"].isin(live_rebal)].copy(),
        0, 0, 0.0, 0,
    )
    _append_bench_row(
        "M7_Debate_R2_Veto_rule",
        "Debate R2 + Risk Veto (Rule)",
        2,
        True,
        dec_r2_veto_full[dec_r2_veto_full["date"].isin(live_rebal)].copy(),
        0, 0, 0.0, 0, keep_nav=False,
    )

    # 3. Live LLM Debate + Risk Veto
    if run_live_llm:
        client = LLMClient(
            provider=provider,
            model_name=model_name,
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            num_predict=None,
        )

        # Round 1 Debate + Deterministic Risk Veto (3 LLM calls/date)
        client.reset_usage_stats()
        r1_ckpt = out_logs / "debate_veto_r1_llm_traces.jsonl"
        orch_r1 = DebateVetoOrchestrator(
            mode="llm", n_rounds=1, enable_veto=True, llm_risk_officer=False, llm_client=client, anonymize_tickers=True,
        )
        dec_r1_veto_llm, dec_r1_noveto_llm, traces_r1 = _evaluate_debate_on_dates(
            orch_r1, merged, live_rebal, strict_fund, news_df, base_exposure_by_date,
            checkpoint_jsonl=r1_ckpt, log_prefix="M7_Debate_R1_LLM",
        )
        dec_r1_veto_llm.to_csv(out_tables / "multi_agent_decisions_m7_debate_r1_llm.csv", index=False, encoding="utf-8-sig")
        save_debate_traces_jsonl(traces_r1, r1_ckpt)

        u1 = client.get_usage_summary()
        tok1 = int(u1["est_total_tokens"])
        cost1 = (int(u1["est_input_tokens"]) / 1e6 * REF_INPUT_USD_PER_1M + int(u1["est_output_tokens"]) / 1e6 * REF_OUTPUT_USD_PER_1M) * VND_PER_USD
        leaks1 = _count_trace_ticker_leaks(traces_r1)
        _append_bench_row(
            "M7_Debate_R1_NoVeto_LLM",
            "Debate R1 (LLM, No Veto)",
            1,
            False,
            dec_r1_noveto_llm,
            api_calls=int(u1["total_calls"]),
            total_tokens=tok1,
            est_cost_vnd=cost1,
            leaks=leaks1,
            keep_nav=False,
        )
        _append_bench_row(
            "M7_Debate_R1_Veto_LLM",
            "Debate R1 + Risk Veto (LLM)",
            1,
            True,
            dec_r1_veto_llm,
            api_calls=int(u1["total_calls"]),
            total_tokens=tok1,
            est_cost_vnd=cost1,
            leaks=leaks1,
        )

        # Round 2 Adversarial Rebuttal + LLM Risk Officer (reuses cached R1 calls -> 4 new calls/date)
        if run_r2:
            try:
                client.reset_usage_stats()
                r2_ckpt = out_logs / "debate_veto_r2_llm_traces.jsonl"
                orch_r2 = DebateVetoOrchestrator(
                    mode="llm", n_rounds=2, enable_veto=True, llm_risk_officer=True, llm_client=client, anonymize_tickers=True,
                )
                dec_r2_veto_llm, dec_r2_noveto_llm, traces_r2 = _evaluate_debate_on_dates(
                    orch_r2, merged, live_rebal, strict_fund, news_df, base_exposure_by_date,
                    checkpoint_jsonl=r2_ckpt, log_prefix="M7_Debate_R2_LLM",
                )
                dec_r2_veto_llm.to_csv(out_tables / "multi_agent_decisions_m7_debate_r2_llm.csv", index=False, encoding="utf-8-sig")
                save_debate_traces_jsonl(traces_r2, r2_ckpt)

                u2 = client.get_usage_summary()
                tok2 = int(u2["est_total_tokens"])
                cost2 = (int(u2["est_input_tokens"]) / 1e6 * REF_INPUT_USD_PER_1M + int(u2["est_output_tokens"]) / 1e6 * REF_OUTPUT_USD_PER_1M) * VND_PER_USD
                leaks2 = _count_trace_ticker_leaks(traces_r2)

                # For NoVeto LLM R2, subtract R2 LLM Risk Officer share (~1/6 calls) or report Debate R2 Judge calls (~5/6)
                _append_bench_row(
                    "M7_Debate_R2_NoVeto_LLM",
                    "Debate R2 Rebuttal (LLM, No Veto)",
                    2,
                    False,
                    dec_r2_noveto_llm,
                    api_calls=max(0, int(u2["total_calls"]) - len(live_rebal)),
                    total_tokens=round(tok2 * 5.0 / 6.0),
                    est_cost_vnd=cost2 * 5.0 / 6.0,
                    leaks=leaks2,
                    keep_nav=False,
                )
                _append_bench_row(
                    "M7_Debate_R2_Veto_LLM",
                    "Debate R2 + LLM Risk Officer Veto",
                    2,
                    True,
                    dec_r2_veto_llm,
                    api_calls=int(u2["total_calls"]),
                    total_tokens=tok2,
                    est_cost_vnd=cost2,
                    leaks=leaks2,
                )
            except LLMQuotaExhaustedError as exc:
                logger.warning(f"Gemini quota exhausted during M7_Debate_R2_LLM (R1 results preserved): {exc}")

    bench_df = pd.DataFrame(bench_rows)
    out_bench = out_tables / "debate_veto_architecture_benchmark.csv"
    bench_df.to_csv(out_bench, index=False, encoding="utf-8-sig")
    _save_debate_veto_figure(bench_df, nav_full, nav_live, out_figs / "debate_veto_comparison.png")
    logger.info(f"Saved Single-Pass vs Debate+Veto Benchmark -> {out_bench}")
    return full_df, bench_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Single-Pass vs Multi-Round Debate + Risk Veto.")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--max-dates", type=int, default=60)
    parser.add_argument("--offline-only", action="store_true", help="Run only 0-token rule variants without LLM API calls")
    parser.add_argument("--run-r2", action=argparse.BooleanOptionalAction, default=True, help="Also run 2-round Debate + LLM Risk Officer")
    args = parser.parse_args()

    try:
        full_df, bench_df = run_debate_veto_benchmark(
            run_live_llm=not args.offline_only,
            run_r2=bool(args.run_r2),
            provider=args.provider,
            model_name=args.model,
            max_dates=args.max_dates,
        )
        print("=== FULL OOS RULE ABLATION ===")
        print(full_df.to_string(index=False))
        print("\n=== 60-DATE ARCHITECTURE BENCHMARK ===")
        print(bench_df.to_string(index=False))
    except LLMQuotaExhaustedError as exc:
        logger.error(f"Stopped due to LLM quota exhaustion: {exc}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
