"""Track B Sub-Period Multi-Modal PIT Fundamental Ablation (2025-Q1 .. 2026-Q3).

Resolves the architectural gap between `banking_features_pit_final_v12.parquet`
and `Stage 3..5` PIT disclosure audits without mutating immutable raw/Stage files:

- **B0_No_Fundamental**: Technical + Market Regime + PIT News + ML Logistic Prior
  (`fundamental_df=None`) on the 2025-02 .. 2026-09 sub-window.
- **B1_Strict_Official_PIT_31Q**: Enables `FundamentalAgent` ONLY on the 31
  bank-quarters whose official primary bank-IR/HOSE publication dates are recorded
  in `NCKH_DISCLOSURE_VERIFICATION_STAGE3/financial_disclosure_evidence_register_stage3.csv`,
  setting conservative `available_date = first_market_session_strictly_after(publication_date)`.
  All 25 undated quarters remain strictly `pit_eligible=False` (invisible to agent).
- **B2_Statutory_Lag_Sensitivity_56Q**: Sensitivity comparison adding conservative
  statutory deadline lag (+45d quarterly / +90d Q4) for the remaining 25 quarters.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import MultiAgentOrchestrator, allocate_weights_with_hysteresis
from src.backtest.engine import BacktestConfig, run_backtest
from src.features.fundamental_pit import build_track_b_pit_fundamental_tables
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR, ROOT_DIR, TABLES_DIR

logger = setup_logger("track_b_fundamental")


def run_track_b_ablation(
    start_date: str = "2025-02-03",
    tech_path: Optional[Path] = None,
    oos_pred_path: Optional[Path] = None,
    news_path: Optional[Path] = None,
    v12_path: Optional[Path] = None,
    stage3_register_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    quality_dir: Optional[Path] = None,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """Run Track B Multi-Modal PIT Fundamental Ablation on 2025-02..2026-09 OOS."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(top_k or cfg.get("trading", {}).get("top_k", 2))

    src_tech = Path(tech_path) if tech_path else RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    src_oos = Path(oos_pred_path) if oos_pred_path else TABLES_DIR / "track_a_oos_predictions.parquet"
    struct_news = RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    raw_news = RESEARCH_DATA_DIR / "news_clean.parquet"
    src_news = Path(news_path) if news_path else (struct_news if struct_news.is_file() else raw_news)
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_qual = Path(quality_dir) if quality_dir else QUALITY_DIR
    out_tables.mkdir(parents=True, exist_ok=True)
    out_qual.mkdir(parents=True, exist_ok=True)

    tech_df = pd.read_parquet(src_tech)
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    oos_df = pd.read_parquet(src_oos)
    oos_df["date"] = pd.to_datetime(oos_df["date"]).dt.normalize()

    pred_cols = [c for c in oos_df.columns if c.startswith("pred_")]
    panel = tech_df.merge(
        oos_df[["date", "ticker"] + pred_cols],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )
    panel = detect_market_regimes(panel)
    panel = panel[panel["date"] >= pd.to_datetime(start_date).normalize()].sort_values(["date", "ticker"]).reset_index(drop=True)

    calendar = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
    strict_fund, sens_fund = build_track_b_pit_fundamental_tables(
        v12_path=v12_path,
        stage3_register_path=stage3_register_path,
        market_calendar=calendar,
    )

    news_df = pd.read_parquet(src_news) if src_news.is_file() else None
    sub_dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    rebalance_dates = [sub_dates[i] for i in range(0, len(sub_dates), rebal_n)]
    market_sub = panel[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)

    all_tickers = sorted(market_sub["ticker"].unique().tolist())
    ew_w = 1.0 / len(all_tickers)
    sig_bh = pd.DataFrame([{"date": rebalance_dates[0], "ticker": t, "target_weight": ew_w} for t in all_tickers])
    res_bh = run_backtest(market_sub, sig_bh, bt_cfg)

    rows: List[Dict[str, Any]] = [
        {"strategy": "TrackB_BuyHold_7Banks", "pit_coverage_pct": 0.0, **res_bh.metrics}
    ]

    ml_prior_col = "pred_ML_Logistic" if "pred_ML_Logistic" in panel.columns else None

    variants = [
        ("B0_Hybrid_NoFundamental", None),
        ("B1_Hybrid_StrictOfficialPIT_31Q", strict_fund),
        ("B2_Hybrid_StatutorySensitivity_56Q", sens_fund),
    ]

    for label, f_df in variants:
        orch = MultiAgentOrchestrator(mode="rule")
        score_rows = []
        verified_hits = 0
        total_evals = 0

        for d in rebalance_dates:
            day_panel = panel[panel["date"] == d]
            snaps = orch.evaluate_day(
                day_panel=day_panel,
                fundamental_df=f_df,
                news_df=news_df,
                ml_prior_col=ml_prior_col,
            )
            for s in snaps:
                total_evals += 1
                if s.fundamental.pit_status == "VERIFIED_PIT":
                    verified_hits += 1
                score_rows.append({
                    "date": pd.to_datetime(s.as_of),
                    "ticker": s.ticker,
                    "judge_score": s.judge.target_score,
                    "max_equity_exposure": s.regime.max_equity_exposure,
                })

        dec_df = pd.DataFrame(score_rows)
        sig_df = allocate_weights_with_hysteresis(
            dec_df,
            rebalance_dates=rebalance_dates,
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=eff_top_k,
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.22,
        )
        res = run_backtest(market_sub, sig_df, bt_cfg)
        cov_pct = (verified_hits / total_evals * 100.0) if total_evals > 0 else 0.0
        rows.append({
            "strategy": label,
            "pit_coverage_pct": round(cov_pct, 2),
            **res.metrics,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_tables / "track_b_fundamental_ablation.csv", index=False, encoding="utf-8-sig")
    strict_fund[[
        "ticker", "fiscal_period", "publication_date_evidence",
        "available_date", "pit_eligible", "pit_mode", "roe_ttm", "nim_ttm",
    ]].to_csv(out_qual / "track_b_strict_pit_schedule_31q.csv", index=False, encoding="utf-8-sig")

    logger.info(f"Track B ablation finished on {len(sub_dates)} sessions ({start_date}..)")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track B Multi-Modal PIT Fundamental Ablation.")
    parser.add_argument("--start-date", default="2025-02-03")
    parser.add_argument("--top-k", type=int, default=None, help="Max simultaneous positions")
    args = parser.parse_args()
    df = run_track_b_ablation(start_date=args.start_date, top_k=args.top_k)
    cols = [
        "strategy", "pit_coverage_pct", "total_return", "cagr",
        "sharpe_ratio", "max_drawdown", "excess_return", "n_executed_trades",
    ]
    print("\n=== TRACK B SUB-PERIOD FUNDAMENTAL PIT ABLATION (2025-2026) ===")
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
