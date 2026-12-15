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
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR, ROOT_DIR, TABLES_DIR

logger = setup_logger("track_b_fundamental")


def build_track_b_pit_fundamental_tables(
    v12_path: Optional[Path] = None,
    stage3_register_path: Optional[Path] = None,
    market_calendar: Optional[pd.DatetimeIndex] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construct `(strict_31q_df, statutory_sensitivity_56q_df)` aligned to market sessions.

    Conservative PIT rule:
    If official publication date is `D_pub`, `available_date` is mapped to the
    **first trading session strictly greater than `D_pub`** (`session > D_pub`),
    eliminating intraday publication-hour ambiguity (e.g. post-close 17:00/18:30 filings).
    """
    src_v12 = Path(v12_path) if v12_path else RESEARCH_DATA_DIR / "banking_features_pit_final_v12.parquet"
    src_reg = (
        Path(stage3_register_path)
        if stage3_register_path
        else ROOT_DIR / "NCKH_DISCLOSURE_VERIFICATION_STAGE3" / "financial_disclosure_evidence_register_stage3.csv"
    )

    v12 = pd.read_parquet(src_v12).copy()
    reg = pd.read_csv(src_reg).copy()

    v12["fiscal_period"] = v12["fiscal_period"].astype(str).str.strip()
    reg["fiscal_period"] = reg["fiscal_period"].astype(str).str.strip()

    if market_calendar is None:
        mkt = pd.read_parquet(RESEARCH_DATA_DIR / "market_merged.parquet")
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(mkt["date"]).dt.normalize().unique()))
    else:
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(market_calendar).normalize().unique()))

    def _next_strict_session(dt_val: Any) -> pd.Timestamp:
        if pd.isna(dt_val) or str(dt_val).strip() == "":
            return pd.NaT
        ts = pd.to_datetime(dt_val, errors="coerce")
        if pd.isna(ts):
            return pd.NaT
        ts = ts.normalize()
        idx = int(np.searchsorted(cal, ts, side="right"))
        return cal[idx] if idx < len(cal) else (ts + pd.Timedelta(days=1))

    reg_sub = reg[[
        "ticker",
        "fiscal_period",
        "publication_date_evidence",
        "date_evidence_level",
        "official_date_recorded",
    ]].copy()

    merged = v12.merge(reg_sub, on=["ticker", "fiscal_period"], how="left", validate="one_to_one")
    has_official = (
        merged["official_date_recorded"].astype(str).str.lower().eq("true")
        & merged["publication_date_evidence"].notna()
        & (merged["publication_date_evidence"].astype(str).str.strip() != "")
    )

    # 1. Strict Official Disclosure PIT Table (31 dated quarters only)
    strict_df = merged.copy()
    strict_df["available_date"] = np.where(
        has_official,
        strict_df["publication_date_evidence"].apply(_next_strict_session),
        pd.NaT,
    )
    strict_df["available_date"] = pd.to_datetime(strict_df["available_date"])
    strict_df["pit_eligible"] = has_official & strict_df["available_date"].notna()
    strict_df["pit_mode"] = np.where(strict_df["pit_eligible"], "OFFICIAL_PRIMARY_DISCLOSURE_NEXT_SESSION", "BLOCKED_UNDATED")

    # 2. Statutory Lag Sensitivity Table (31 official + 25 conservative +45/+90d statutory)
    sens_df = merged.copy()
    statutory_avail = pd.to_datetime(sens_df["available_date"]).apply(
        lambda ts: cal[int(np.searchsorted(cal, ts.normalize(), side="left"))]
        if (pd.notna(ts) and int(np.searchsorted(cal, ts.normalize(), side="left")) < len(cal))
        else ts
    )
    sens_df["available_date"] = np.where(
        has_official,
        strict_df["available_date"],
        statutory_avail,
    )
    sens_df["available_date"] = pd.to_datetime(sens_df["available_date"])
    sens_df["pit_eligible"] = sens_df["available_date"].notna()
    sens_df["pit_mode"] = np.where(
        has_official,
        "OFFICIAL_PRIMARY_DISCLOSURE_NEXT_SESSION",
        "STATUTORY_DEADLINE_SENSITIVITY_ONLY",
    )

    return strict_df, sens_df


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
