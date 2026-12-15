"""Leave-One-Agent-Out Component Ablation Study (BM02 Section 5).

Quantifies the marginal contribution of each component inside the M5 Hybrid
Multi-Agent architecture by removing one component at a time without retuning
any threshold:
  1. Full OOS window (1,172 sessions):
     - `Full_M5_Hybrid`
     - `No_TechnicalAgent`
     - `No_NewsSentimentAgent`
     - `No_RegimeExposureCap`
     - `No_HysteresisTurnoverControl`
     - `No_MLPrior`
  2. Track B Strict Official PIT Fundamental sub-window (414 sessions, `2025-02..2026-09`):
     - `TrackB_Full_5Agent_Strict31`
     - `TrackB_No_FundamentalAgent`
     - `TrackB_No_NewsSentimentAgent`
     - `TrackB_No_RegimeExposureCap`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import MultiAgentOrchestrator, allocate_weights_with_hysteresis
from src.agents.schemas import FundamentalSignal, NewsSentimentSignal, RegimeSignal, TechnicalSignal
from src.agents.specialists import JudgeAgent
from src.backtest.engine import BacktestConfig, run_backtest
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("agent_component_ablation")


def compute_ablated_judge_score(
    technical: TechnicalSignal,
    fundamental: FundamentalSignal,
    news: NewsSentimentSignal,
    ml_prior_score: Optional[float],
    disabled_components: Optional[Iterable[str]] = None,
) -> float:
    """Recompute deterministic Judge target score while cleanly zeroing disabled agents.

    Mirrors the exact confidence-weighted rules in `JudgeAgent.evaluate(..., mode='rule')`,
    omitting any component in `disabled_components` (`technical`, `fundamental`, `news`,
    `ml_prior`) from both numerator and denominator.
    """
    disabled: Set[str] = {str(c).strip().lower() for c in (disabled_components or [])}
    has_ml = (
        "ml_prior" not in disabled
        and ml_prior_score is not None
        and bool(np.isfinite(ml_prior_score))
    )

    weighted_sum = 0.0
    total_w = 0.0

    if "technical" not in disabled:
        w_tech = (0.14 if has_ml else 0.55) * max(float(technical.confidence), 0.30)
        weighted_sum += w_tech * float(technical.score)
        total_w += w_tech

    if "fundamental" not in disabled and fundamental.pit_status == "VERIFIED_PIT" and fundamental.confidence > 0:
        w_fund = 0.22 * float(fundamental.confidence)
        weighted_sum += w_fund * float(fundamental.score)
        total_w += w_fund

    if "news" not in disabled and news.sentiment != "NO_NEWS" and news.confidence > 0 and abs(news.score) >= 0.30:
        w_news = 0.10 * float(news.confidence)
        weighted_sum += w_news * float(news.score)
        total_w += w_news

    if has_ml and ml_prior_score is not None:
        scaled_ml = float(np.tanh(float(ml_prior_score) / 0.12))
        w_ml = 0.82
        weighted_sum += w_ml * scaled_ml
        total_w += w_ml

    if total_w <= 0.0:
        return 0.0
    return float(np.clip(weighted_sum / total_w, -1.0, 1.0))


def _evaluate_base_snapshots(
    panel_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    fundamental_df: Optional[pd.DataFrame],
    news_df: Optional[pd.DataFrame],
    ml_prior_col: Optional[str],
) -> List[Dict[str, Any]]:
    """Run all 4 specialist agents + Judge baseline once per `(date, ticker)` for fast ablation."""
    orch = MultiAgentOrchestrator(mode="rule")
    records: List[Dict[str, Any]] = []
    for d in rebalance_dates:
        day_panel = panel_df[panel_df["date"] == d]
        if day_panel.empty:
            continue

        # Build fast row lookup for ml_prior_score
        prior_by_t: Dict[str, Optional[float]] = {}
        for _, r in day_panel.iterrows():
            t = str(r["ticker"])
            val = float(r[ml_prior_col]) if (ml_prior_col and ml_prior_col in r.index and pd.notna(r[ml_prior_col])) else None
            prior_by_t[t] = val

        snaps = orch.evaluate_day(
            day_panel=day_panel,
            fundamental_df=fundamental_df,
            news_df=news_df,
            ml_prior_col=ml_prior_col,
        )
        for snap in snaps:
            records.append({
                "date": pd.to_datetime(snap.as_of).normalize(),
                "ticker": snap.ticker,
                "technical": snap.technical,
                "fundamental": snap.fundamental,
                "news": snap.news,
                "regime": snap.regime,
                "ml_prior": prior_by_t.get(snap.ticker),
                "max_equity_exposure": float(snap.regime.max_equity_exposure),
            })
    return records


def _run_ablation_variant(
    base_records: List[Dict[str, Any]],
    market_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    bt_cfg: BacktestConfig,
    top_k: int,
    window_name: str,
    variant_name: str,
    ablated_component: str,
    disabled_components: Set[str],
    use_regime_cap: bool = True,
    use_hysteresis: bool = True,
) -> Dict[str, Any]:
    rows = []
    for rec in base_records:
        sc = compute_ablated_judge_score(
            technical=rec["technical"],
            fundamental=rec["fundamental"],
            news=rec["news"],
            ml_prior_score=rec["ml_prior"],
            disabled_components=disabled_components,
        )
        rows.append({
            "date": rec["date"],
            "ticker": rec["ticker"],
            "judge_score": sc,
            "max_equity_exposure": rec["max_equity_exposure"] if use_regime_cap else 1.0,
        })

    dec_df = pd.DataFrame(rows)
    entry_thr = 0.06
    hold_thr = -0.10 if use_hysteresis else entry_thr
    switch_m = 0.22 if use_hysteresis else 0.0

    sig_df = allocate_weights_with_hysteresis(
        dec_df,
        rebalance_dates=rebalance_dates,
        score_col="judge_score",
        exposure_col="max_equity_exposure",
        top_k=top_k,
        entry_threshold=entry_thr,
        hold_threshold=hold_thr,
        switch_margin=switch_m,
    )
    res = run_backtest(market_df, sig_df, bt_cfg)
    avg_exp = float(sig_df.groupby("date")["target_weight"].sum().mean()) if not sig_df.empty else 0.0
    return {
        "window": window_name,
        "variant": variant_name,
        "ablated_component": ablated_component,
        "avg_target_exposure": avg_exp,
        **res.metrics,
    }


def _save_component_ablation_plot(df: pd.DataFrame, out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sub = df[(df["window"] == "full_oos_1172") & (df["variant"] != "Full_M5_Hybrid")].copy()
        if sub.empty:
            return
        sub = sub.sort_values("delta_sharpe_vs_full", ascending=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        labels = sub["variant"].tolist()

        colors_sh = ["#c0392b" if v < 0 else "#27ae60" for v in sub["delta_sharpe_vs_full"]]
        axes[0].barh(labels, sub["delta_sharpe_vs_full"], color=colors_sh, alpha=0.88)
        axes[0].axvline(0.0, color="black", linewidth=0.9)
        axes[0].set_title("Impact on Sharpe Ratio vs Full M5 (Full OOS, 1,172 sessions)")
        axes[0].set_xlabel("Delta Sharpe (Ablated - Full)")
        axes[0].grid(axis="x", alpha=0.3)

        colors_dd = ["#27ae60" if v > 0 else "#c0392b" for v in sub["delta_maxdd_vs_full"] * 100.0]
        axes[1].barh(labels, sub["delta_maxdd_vs_full"] * 100.0, color=colors_dd, alpha=0.88)
        axes[1].axvline(0.0, color="black", linewidth=0.9)
        axes[1].set_title("Impact on Max Drawdown vs Full M5 (pct pts)")
        axes[1].set_xlabel("Delta MaxDD (% pts; negative = worse crash)")
        axes[1].grid(axis="x", alpha=0.3)

        fig.suptitle("Leave-One-Agent-Out Component Ablation (M5 Hybrid Rule)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save component ablation figure: {exc}")


def run_component_ablation(
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    v12_path: Optional[Path] = None,
    stage3_register_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    top_k: Optional[int] = None,
    track_b_start_date: str = "2025-02-03",
) -> pd.DataFrame:
    """Run unified Leave-One-Agent-Out ablation on Full OOS and Track B Strict-31Q."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(top_k or cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    struct_news = RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    raw_news = RESEARCH_DATA_DIR / "news_clean.parquet"
    src_news = Path(news_path) if news_path else (struct_news if struct_news.is_file() else raw_news)
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    oos_df = pd.read_parquet(src_oos)
    oos_df["date"] = pd.to_datetime(oos_df["date"]).dt.normalize()

    pred_cols = [c for c in oos_df.columns if c.startswith("pred_")]
    merged = tech_df.merge(
        oos_df[["date", "ticker"] + pred_cols],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )
    merged = detect_market_regimes(merged)
    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)
    news_df = pd.read_parquet(src_news) if src_news.is_file() else None
    ml_prior_col = "pred_ML_Logistic" if "pred_ML_Logistic" in merged.columns else None
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)

    # Window 1: Full OOS (1,172 sessions)
    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    rebal_full = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    mkt_full = merged[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    base_full = _evaluate_base_snapshots(
        panel_df=merged,
        rebalance_dates=rebal_full,
        fundamental_df=None,
        news_df=news_df,
        ml_prior_col=ml_prior_col,
    )

    full_specs: List[Tuple[str, str, Set[str], bool, bool]] = [
        ("Full_M5_Hybrid", "None (Full Baseline)", set(), True, True),
        ("No_TechnicalAgent", "TechnicalAgent", {"technical"}, True, True),
        ("No_NewsSentimentAgent", "NewsSentimentAgent", {"news"}, True, True),
        ("No_RegimeExposureCap", "RegimeAgent (Exposure Cap)", set(), False, True),
        ("No_HysteresisTurnoverControl", "Hysteresis Allocator", set(), True, False),
        ("No_MLPrior", "ML Logistic Prior", {"ml_prior"}, True, True),
    ]

    all_rows: List[Dict[str, Any]] = []
    full_window_rows = [
        _run_ablation_variant(
            base_records=base_full,
            market_df=mkt_full,
            rebalance_dates=rebal_full,
            bt_cfg=bt_cfg,
            top_k=eff_top_k,
            window_name="full_oos_1172",
            variant_name=vname,
            ablated_component=acomp,
            disabled_components=dis,
            use_regime_cap=rcap,
            use_hysteresis=hyst,
        )
        for vname, acomp, dis, rcap, hyst in full_specs
    ]
    ref_full = full_window_rows[0]
    for r in full_window_rows:
        r["delta_sharpe_vs_full"] = r["sharpe_ratio"] - ref_full["sharpe_ratio"]
        r["delta_return_vs_full"] = r["total_return"] - ref_full["total_return"]
        r["delta_maxdd_vs_full"] = r["max_drawdown"] - ref_full["max_drawdown"]
        all_rows.append(r)

    # Window 2: Track B Strict-31Q PIT sub-window (414 sessions)
    v12_file = Path(v12_path) if v12_path else RESEARCH_DATA_DIR / "banking_features_pit_final_v12.parquet"
    if v12_file.is_file():
        cal = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
        strict_fund, _ = build_track_b_pit_fundamental_tables(
            v12_path=v12_file,
            stage3_register_path=stage3_register_path,
            market_calendar=cal,
        )
        tb_panel = merged[merged["date"] >= pd.to_datetime(track_b_start_date).normalize()].copy()
        tb_dates = pd.DatetimeIndex(sorted(tb_panel["date"].unique()))
        rebal_tb = [tb_dates[i] for i in range(0, len(tb_dates), rebal_n)]
        mkt_tb = tb_panel[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
        base_tb = _evaluate_base_snapshots(
            panel_df=tb_panel,
            rebalance_dates=rebal_tb,
            fundamental_df=strict_fund,
            news_df=news_df,
            ml_prior_col=ml_prior_col,
        )
        tb_specs: List[Tuple[str, str, Set[str], bool, bool]] = [
            ("TrackB_Full_5Agent_Strict31", "None (Full 5-Agent Strict31)", set(), True, True),
            ("TrackB_No_FundamentalAgent", "FundamentalAgent (31Q PIT)", {"fundamental"}, True, True),
            ("TrackB_No_NewsSentimentAgent", "NewsSentimentAgent", {"news"}, True, True),
            ("TrackB_No_TechnicalAgent", "TechnicalAgent", {"technical"}, True, True),
            ("TrackB_No_RegimeExposureCap", "RegimeAgent (Exposure Cap)", set(), False, True),
        ]
        tb_window_rows = [
            _run_ablation_variant(
                base_records=base_tb,
                market_df=mkt_tb,
                rebalance_dates=rebal_tb,
                bt_cfg=bt_cfg,
                top_k=eff_top_k,
                window_name="track_b_pit31_414",
                variant_name=vname,
                ablated_component=acomp,
                disabled_components=dis,
                use_regime_cap=rcap,
                use_hysteresis=hyst,
            )
            for vname, acomp, dis, rcap, hyst in tb_specs
        ]
        ref_tb = tb_window_rows[0]
        for r in tb_window_rows:
            r["delta_sharpe_vs_full"] = r["sharpe_ratio"] - ref_tb["sharpe_ratio"]
            r["delta_return_vs_full"] = r["total_return"] - ref_tb["total_return"]
            r["delta_maxdd_vs_full"] = r["max_drawdown"] - ref_tb["max_drawdown"]
            all_rows.append(r)

    out_df = pd.DataFrame(all_rows)
    out_csv = out_tables / "agent_component_ablation.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    _save_component_ablation_plot(out_df, out_figs / "agent_component_ablation.png")
    logger.info(f"Saved Leave-One-Agent-Out component ablation -> {out_csv} ({len(out_df)} variants)")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Leave-One-Agent-Out Component Ablation.")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    df = run_component_ablation(top_k=args.top_k)
    cols = [
        "window", "variant", "ablated_component", "total_return",
        "sharpe_ratio", "max_drawdown", "n_executed_trades",
        "delta_sharpe_vs_full", "delta_return_vs_full", "delta_maxdd_vs_full",
    ]
    print("\n=== LEAVE-ONE-AGENT-OUT COMPONENT ABLATION ===")
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
