"""Strict Anti-P-Hacking P0 Optimization Study: Volatility Targeting & Turnover Control.

Addresses the two highest-impact P0 bottlenecks identified in the BM02 audit:
1. `BULL_VOLATILE` & `SIDEWAYS` drawdown/bleed under fixed baseline regime caps.
2. Excess turnover & brokerage fee drag on live LLM signals (`M5_llm_v2_pit31`, `M6`).

Discipline (Zero Look-Ahead / Zero Test-2026 Peeking):
- All 6 P0 candidate profiles are calibrated strictly on `Pre2026_Calib` (`<= 2025-12-31`).
- The single winning non-baseline profile on `Pre2026_Calib` Sharpe is then locked and
  evaluated once out-of-sample across `Full_OOS_1172`, unseen `Test_2026`, the 60-date
  Live LLM variants, Regime Attribution, and the 500M VND HOSE LOB Paper Account.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.agents.self_learning_bot import SelfLearningHOSEBot
from src.backtest.engine import BacktestConfig, run_backtest
from src.exchange.paper_account import PaperAccountConfig, run_paper_account_simulation
from src.experiments.self_learning import _build_realized_fwd_lookup, _evaluate_bot_on_dates
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.regime.detector import compute_volatility_targeted_exposure, detect_market_regimes
from src.reporting.significance import compute_regime_attribution
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import FIGURES_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("p0_optimization")


@dataclass(frozen=True)
class P0Profile:
    """Parameterized P0 risk & turnover control configuration."""

    name: str
    use_p0_caps: bool
    bull_volatile_cap: float
    sideways_cap: float
    target_vol_ann: Optional[float]
    switch_margin: float
    no_trade_band: float
    rebalance_stride: int


P0_CANDIDATE_PROFILES: Tuple[P0Profile, ...] = (
    P0Profile("Baseline_BM02", False, 0.70, 0.50, None, 0.22, 0.00, 1),
    P0Profile("P0_LowBV40_Cap", True, 0.40, 0.45, None, 0.22, 0.00, 1),
    P0Profile("P0_VolTarget16", True, 0.40, 0.45, 0.16, 0.22, 0.00, 1),
    P0Profile("P0_Turnover_SM32_NTB05", False, 0.70, 0.50, None, 0.32, 0.05, 1),
    P0Profile("P0_Stride2_RegimeAware", False, 0.70, 0.50, None, 0.30, 0.05, 2),
    P0Profile("P0_Combined_VolTarget_Turnover", True, 0.40, 0.45, 0.16, 0.32, 0.05, 2),
)


def apply_p0_exposure(
    dec_df: pd.DataFrame,
    regime_panel: pd.DataFrame,
    profile: P0Profile,
) -> pd.DataFrame:
    """Attach profile-appropriate backward-looking `eff_exposure` without look-ahead."""
    out = dec_df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if not profile.use_p0_caps:
        out["eff_exposure"] = out["max_equity_exposure"].astype(float)
        return out

    reg_daily = regime_panel[["date", "market_regime", "vni_volatility_20d_ann"]].drop_duplicates("date").copy()
    reg_daily["date"] = pd.to_datetime(reg_daily["date"]).dt.normalize()
    reg_daily["eff_exposure"] = compute_volatility_targeted_exposure(
        reg_daily,
        bull_volatile_cap=profile.bull_volatile_cap,
        sideways_cap=profile.sideways_cap,
        bear_stress_cap=0.25,
        target_vol_ann=profile.target_vol_ann,
    )
    out = out.merge(reg_daily[["date", "eff_exposure"]], on="date", how="left")
    out["eff_exposure"] = out["eff_exposure"].fillna(out["max_equity_exposure"]).astype(float)
    return out


def build_signals_for_profile(
    dec_df: pd.DataFrame,
    regime_panel: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    profile: P0Profile,
    top_k: int = 3,
) -> pd.DataFrame:
    """Generate target weights from decision scores under a `P0Profile`."""
    dec_p = apply_p0_exposure(dec_df, regime_panel, profile)
    return allocate_weights_with_hysteresis(
        dec_p,
        rebalance_dates=rebalance_dates,
        score_col="judge_score",
        exposure_col="eff_exposure",
        top_k=top_k,
        entry_threshold=0.06,
        hold_threshold=-0.10,
        switch_margin=profile.switch_margin,
        no_trade_band=profile.no_trade_band,
        rebalance_stride=profile.rebalance_stride,
        regime_override_delta=0.15,
    )


def _eval_window_metrics(
    mkt_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    bt_cfg: BacktestConfig,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    m_sub = mkt_df.copy()
    s_sub = sig_df.copy()
    if start_date:
        sd = pd.Timestamp(start_date)
        m_sub = m_sub[m_sub["date"] >= sd]
        s_sub = s_sub[s_sub["date"] >= sd]
    if end_date:
        ed = pd.Timestamp(end_date)
        m_sub = m_sub[m_sub["date"] <= ed]
        s_sub = s_sub[s_sub["date"] <= ed]
    res = run_backtest(m_sub, s_sub, bt_cfg)
    return res.metrics, res.daily_nav


def _save_p0_figure(
    nav_base_full: pd.DataFrame,
    nav_best_full: pd.DataFrame,
    best_name: str,
    reg_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    out_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

        # 1. Full OOS Equity Curve Before vs After
        if not nav_base_full.empty and not nav_best_full.empty:
            axes[0, 0].plot(
                nav_base_full["date"],
                nav_base_full["nav"] / nav_base_full["nav"].iloc[0],
                linewidth=1.7,
                color="#7f8c8d",
                label="Baseline BM02",
            )
            axes[0, 0].plot(
                nav_best_full["date"],
                nav_best_full["nav"] / nav_best_full["nav"].iloc[0],
                linewidth=2.2,
                color="#0b8457",
                label=best_name,
            )
            axes[0, 0].axvline(pd.Timestamp("2026-01-01"), color="#c0392b", linestyle="--", linewidth=1.0, label="Test_2026 Start")
            axes[0, 0].set_title("M5_rule Full OOS Equity: Baseline BM02 vs Selected P0")
            axes[0, 0].set_ylabel("Normalized NAV")
            axes[0, 0].legend(loc="best", fontsize=8)
            axes[0, 0].grid(alpha=0.25)

        # 2. Regime Annualized Return Before vs After
        if not reg_df.empty:
            regimes = ["BULL_CALM", "BULL_VOLATILE", "SIDEWAYS", "BEAR_STRESS"]
            x = np.arange(len(regimes))
            w = 0.36
            b_vals = [
                float(reg_df[(reg_df["market_regime"] == r) & (reg_df["variant"] == "Baseline_BM02")]["ann_return"].iloc[0]) * 100.0
                if not reg_df[(reg_df["market_regime"] == r) & (reg_df["variant"] == "Baseline_BM02")].empty
                else 0.0
                for r in regimes
            ]
            p_vals = [
                float(reg_df[(reg_df["market_regime"] == r) & (reg_df["variant"] == best_name)]["ann_return"].iloc[0]) * 100.0
                if not reg_df[(reg_df["market_regime"] == r) & (reg_df["variant"] == best_name)].empty
                else 0.0
                for r in regimes
            ]
            axes[0, 1].bar(x - w / 2, b_vals, width=w, color="#7f8c8d", label="Baseline BM02")
            axes[0, 1].bar(x + w / 2, p_vals, width=w, color="#0b8457", label=best_name)
            axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
            axes[0, 1].set_xticks(x)
            axes[0, 1].set_xticklabels(regimes, fontsize=8.5)
            axes[0, 1].set_ylabel("Annualized Return (%)")
            axes[0, 1].set_title("Regime Annualized Return (Full OOS Before vs After)")
            axes[0, 1].legend(loc="best", fontsize=8)
            axes[0, 1].grid(axis="y", alpha=0.25)

        # 3 & 4. 500M VND Paper Trading Trades/Fees & Ending NAV Before vs After
        if not paper_df.empty:
            labels = [f"{r['signal_source']}\n({r['profile']})" for _, r in paper_df.iterrows()]
            y_pos = np.arange(len(labels))
            cols = ["#0b8457" if "P0" in str(r["profile"]) else "#7f8c8d" for _, r in paper_df.iterrows()]

            axes[1, 0].barh(y_pos, paper_df["n_trades"], color=cols, alpha=0.9)
            for idx_y, tr in enumerate(paper_df["n_trades"]):
                fee_m = float(paper_df.iloc[idx_y]["total_fees_vnd"]) / 1e6
                axes[1, 0].text(float(tr) + 2.0, idx_y, f"{int(tr)} ({fee_m:.1f}M VND)", va="center", fontsize=8)
            axes[1, 0].set_yticks(y_pos)
            axes[1, 0].set_yticklabels(labels, fontsize=8)
            axes[1, 0].set_xlabel("Executed Trades (500M VND Account)")
            axes[1, 0].set_title("HOSE LOB Paper Trading: Trade & Fee Drag Reduction")
            axes[1, 0].grid(axis="x", alpha=0.25)

            navs_m = paper_df["ending_nav_vnd"] / 1e6
            axes[1, 1].barh(y_pos, navs_m, color=cols, alpha=0.9)
            axes[1, 1].axvline(500.0, color="black", linestyle="--", linewidth=0.9, label="500M Start")
            for idx_y, nv in enumerate(navs_m):
                axes[1, 1].text(float(nv) + 1.5, idx_y, f"{nv:.1f}M", va="center", fontsize=8)
            axes[1, 1].set_yticks(y_pos)
            axes[1, 1].set_yticklabels(labels, fontsize=8)
            axes[1, 1].set_xlabel("Ending NAV (Million VND)")
            axes[1, 1].set_title("HOSE LOB 500M VND Ending NAV: Baseline vs P0")
            axes[1, 1].grid(axis="x", alpha=0.25)

        fig.suptitle(f"P0 Risk & Turnover Optimization Before vs After ({best_name})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save P0 optimization figure: {exc}")


def run_p0_optimization_study(
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run strict pre-2026 P0 calibration and locked OOS validation across Rule, LLM & 500M Paper Account."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    src_news = Path(news_path) if news_path else RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    src_tables = TABLES_DIR
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    tech_df = detect_market_regimes(tech_df).sort_values(["date", "ticker"]).reset_index(drop=True)

    oos_preds = pd.read_parquet(src_oos)
    oos_preds["date"] = pd.to_datetime(oos_preds["date"]).dt.normalize()
    pred_cols = [c for c in oos_preds.columns if c.startswith("pred_")]
    merged = tech_df.merge(oos_preds[["date", "ticker"] + pred_cols], on=["date", "ticker"], how="inner", validate="one_to_one")
    merged = detect_market_regimes(merged).sort_values(["date", "ticker"]).reset_index(drop=True)

    m5_dec = pd.read_csv(src_tables / "multi_agent_decisions_m5.csv", parse_dates=["date"])
    m5_dec["date"] = pd.to_datetime(m5_dec["date"]).dt.normalize()

    full_rebal = sorted(m5_dec["date"].unique().tolist())
    pre26_rebal = [d for d in full_rebal if d <= pd.Timestamp("2025-12-31")]
    mkt_full = tech_df[tech_df["date"] >= full_rebal[0]].copy()
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)

    # 1. Strict Pre-2026 Calibration (`<= 2025-12-31`) on M5_rule
    calib_rows: List[Dict[str, Any]] = []
    for prof in P0_CANDIDATE_PROFILES:
        sig_pre = build_signals_for_profile(
            m5_dec[m5_dec["date"] <= pd.Timestamp("2025-12-31")],
            tech_df,
            pre26_rebal,
            prof,
            top_k=eff_top_k,
        )
        m, _ = _eval_window_metrics(mkt_full, sig_pre, bt_cfg, end_date="2025-12-31")
        calib_rows.append({
            "profile": prof.name,
            "use_p0_caps": prof.use_p0_caps,
            "bull_volatile_cap": prof.bull_volatile_cap,
            "sideways_cap": prof.sideways_cap,
            "target_vol_ann": prof.target_vol_ann if prof.target_vol_ann is not None else np.nan,
            "switch_margin": prof.switch_margin,
            "no_trade_band": prof.no_trade_band,
            "rebalance_stride": prof.rebalance_stride,
            "total_return": m["total_return"],
            "cagr": m["cagr"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "calmar_ratio": m["calmar_ratio"],
            "n_executed_trades": m["n_executed_trades"],
            "total_costs_pct": m["total_costs_pct"],
        })

    calib_df = pd.DataFrame(calib_rows)
    non_base = calib_df[calib_df["profile"] != "Baseline_BM02"]
    best_name = str(non_base.sort_values(["sharpe_ratio", "calmar_ratio"], ascending=False).iloc[0]["profile"])
    calib_df["selected_for_oos"] = calib_df["profile"] == best_name
    calib_df.to_csv(out_tables / "p0_calibration_pre2026.csv", index=False, encoding="utf-8-sig")

    base_prof = P0_CANDIDATE_PROFILES[0]
    best_prof = next(p for p in P0_CANDIDATE_PROFILES if p.name == best_name)
    turn_prof = next(p for p in P0_CANDIDATE_PROFILES if p.name == "P0_Turnover_SM32_NTB05")

    # Reconstruct M5_OnlineHedge_0Tok on the 60-date live window
    pit31_csv = src_tables / "multi_agent_decisions_m5_llm_v2_pit31.csv"
    m6_csv = src_tables / "multi_agent_decisions_m6_self_learning.csv"
    pit31_dec = pd.read_csv(pit31_csv, parse_dates=["date"])
    m6_dec = pd.read_csv(m6_csv, parse_dates=["date"])
    pit31_dec["date"] = pd.to_datetime(pit31_dec["date"]).dt.normalize()
    m6_dec["date"] = pd.to_datetime(m6_dec["date"]).dt.normalize()
    live_rebal = sorted(m6_dec["date"].unique().tolist())

    news_df = pd.read_parquet(src_news) if src_news.is_file() else None
    calendar = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
    strict_fund, _ = build_track_b_pit_fundamental_tables(market_calendar=calendar)
    realized_lookup, settle_by_date = _build_realized_fwd_lookup(oos_preds)
    bot_hedge = SelfLearningHOSEBot(mode="online_hedge", anonymize_tickers=True)
    hedge_dec, _ = _evaluate_bot_on_dates(
        bot=bot_hedge,
        panel_df=merged,
        rebalance_dates=live_rebal,
        fundamental_df=strict_fund,
        news_df=news_df,
        realized_lookup=realized_lookup,
        settle_by_date=settle_by_date,
    )

    # 2. Locked Out-of-Sample Comparison Across Models & Windows
    val_rows: List[Dict[str, Any]] = []
    nav_base_full = pd.DataFrame()
    nav_best_full = pd.DataFrame()
    reg_attr_frames: List[pd.DataFrame] = []

    for prof in (base_prof, best_prof):
        sig_m5_full = build_signals_for_profile(m5_dec, tech_df, full_rebal, prof, top_k=eff_top_k)
        for win_name, sd, ed in (
            ("Full_OOS_1172", None, None),
            ("Pre2026_Calib", None, "2025-12-31"),
            ("Test_2026_Unseen", "2026-01-01", None),
        ):
            m, nav = _eval_window_metrics(mkt_full, sig_m5_full, bt_cfg, start_date=sd, end_date=ed)
            val_rows.append({"model": "M5_rule", "window": win_name, "profile": prof.name, **m})
            if win_name == "Full_OOS_1172":
                if prof.name == base_prof.name:
                    nav_base_full = nav
                else:
                    nav_best_full = nav
                ra = compute_regime_attribution(nav, tech_df, strategy_name=f"M5_rule_{prof.name}")
                ra["variant"] = prof.name
                reg_attr_frames.append(ra)

        mkt_live = tech_df[tech_df["date"] >= live_rebal[0]].copy()
        for m_name, dec_df in (
            ("M5_llm_v2_pit31", pit31_dec),
            ("M5_OnlineHedge_0Tok", hedge_dec),
            ("M6_SelfLearning_LLM_Compact", m6_dec),
        ):
            sig_l = build_signals_for_profile(dec_df, tech_df, live_rebal, prof, top_k=eff_top_k)
            for win_name, sd in (("Live_60Dates", None), ("Test_2026_Unseen", "2026-01-01")):
                m, _ = _eval_window_metrics(mkt_live, sig_l, bt_cfg, start_date=sd)
                val_rows.append({"model": m_name, "window": win_name, "profile": prof.name, **m})

    val_df = pd.DataFrame(val_rows)
    keep_cols = [
        "model", "window", "profile", "n_sessions", "total_return", "cagr",
        "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
        "excess_return", "n_executed_trades", "total_costs_pct",
    ]
    val_df[[c for c in keep_cols if c in val_df.columns]].to_csv(
        out_tables / "p0_oos_validation_comparison.csv", index=False, encoding="utf-8-sig"
    )

    reg_all = pd.concat(reg_attr_frames, ignore_index=True) if reg_attr_frames else pd.DataFrame()
    reg_all.to_csv(out_tables / "p0_regime_attribution_before_after.csv", index=False, encoding="utf-8-sig")

    # 3. 500M VND HOSE LOB Paper Account Before vs After (Turnover + Combined)
    mkt_live_full = tech_df[tech_df["date"] >= live_rebal[0]].copy()
    paper_rows: List[Dict[str, Any]] = []
    for sig_src, dec_df in (
        ("M5_llm_v2_pit31", pit31_dec),
        ("M5_OnlineHedge_0Tok", hedge_dec),
        ("M6_SelfLearning_LLM_Compact", m6_dec),
    ):
        seen_profs = [base_prof, turn_prof] if best_prof.name != turn_prof.name else [base_prof]
        if best_prof not in seen_profs:
            seen_profs.append(best_prof)
        for prof in seen_profs:
            sig_p = build_signals_for_profile(dec_df, tech_df, live_rebal, prof, top_k=eff_top_k)
            pres = run_paper_account_simulation(
                market_df=mkt_live_full,
                signals_df=sig_p,
                config=PaperAccountConfig(account_name=f"{sig_src}_{prof.name}", initial_capital_vnd=500_000_000.0),
                decisions_df=dec_df,
            )
            st = pres.account_state
            paper_rows.append({
                "signal_source": sig_src,
                "profile": prof.name,
                "ending_nav_vnd": st["ending_nav_vnd"],
                "net_profit_vnd": st["net_profit_vnd"],
                "total_return_pct": st["total_return_pct"],
                "sharpe_ratio": st["sharpe_ratio"],
                "max_drawdown_pct": st["max_drawdown_pct"],
                "n_trades": st["n_orders_executed"],
                "total_fees_vnd": st["total_fees_vnd"],
                "closed_sell_win_rate_pct": st["closed_sell_win_rate_pct"],
                "profit_factor": st["profit_factor"],
            })

    paper_df = pd.DataFrame(paper_rows)
    paper_df.to_csv(out_tables / "p0_paper_trading_500m_before_after.csv", index=False, encoding="utf-8-sig")

    _save_p0_figure(
        nav_base_full=nav_base_full,
        nav_best_full=nav_best_full,
        best_name=best_name,
        reg_df=reg_all,
        paper_df=paper_df[paper_df["profile"].isin([base_prof.name, best_prof.name])].copy(),
        out_path=out_figs / "p0_optimization_before_after.png",
    )
    logger.info(f"Completed P0 optimization study. Selected on Pre2026_Calib -> {best_name}")
    return {
        "selected_profile": best_name,
        "calibration": calib_df,
        "validation": val_df,
        "regime_attribution": reg_all,
        "paper_500m": paper_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict Pre-2026 P0 Optimization Study.")
    parser.parse_args()
    out = run_p0_optimization_study()
    print(f"\n=== P0 STRICT PRE-2026 CALIBRATION (Selected: {out['selected_profile']}) ===")
    print(out["calibration"][["profile", "total_return", "sharpe_ratio", "max_drawdown", "calmar_ratio", "n_executed_trades", "selected_for_oos"]].to_string(index=False))
    print("\n=== P0 LOCKED OOS VALIDATION ===")
    print(out["validation"][["model", "window", "profile", "total_return", "sharpe_ratio", "max_drawdown", "n_executed_trades"]].to_string(index=False))
    print("\n=== P0 500M VND HOSE LOB PAPER ACCOUNT BEFORE VS AFTER ===")
    print(out["paper_500m"][["signal_source", "profile", "ending_nav_vnd", "total_return_pct", "sharpe_ratio", "n_trades", "total_fees_vnd", "closed_sell_win_rate_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
