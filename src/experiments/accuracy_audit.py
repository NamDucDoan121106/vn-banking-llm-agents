"""Post-Fix Out-of-Sample Accuracy, Class Balance & Quality Audit (`Val_2025` & `Test_2026`).

Compares:
- ML_Logistic & ML_MLP baselines (from frozen `track_a_oos_predictions.parquet`)
- M5_PostFix_Rule (8-ratio FundamentalAgent + RULE_VN_LEXICON/EventStudy bridge + Consistency Guard)
- M7_DebateR2_Veto_PostFix (2-round Bull/Bear debate + RiskComplianceVetoAgent + Consistency Guard)

Measures BM02 3-class metrics (`UP / SIDEWAYS / DOWN`, ±1% band on 5-session execution return),
directional hit rates, class distribution (checking for SIDEWAYS collapse), RankIC,
EventStudy prior activation rate, dissent summary coverage, and HARD_VETO invariants.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.agents.debate_veto import DebateVetoOrchestrator
from src.agents.orchestrator import MultiAgentOrchestrator
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.live.realtime_bot import _load_frozen_event_priors
from src.regime.detector import detect_market_regimes
from src.reporting.bm02_alignment import (
    _label_pred_action_3class,
    _label_pred_numeric_3class,
    _label_true_3class,
    _score_3class,
)
from src.utils.logger import setup_logger
from src.utils.paths import RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("accuracy_audit")


def _compute_hit_rates(y_true_ret: pd.Series, y_pred_3c: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    ret = pd.to_numeric(y_true_ret, errors="coerce")
    up_mask = (y_pred_3c == "UP") & ret.notna()
    dn_mask = (y_pred_3c == "DOWN") & ret.notna()
    buy_hit = round(float((ret[up_mask] > 0).mean()), 4) if up_mask.any() else None
    sell_hit = round(float((ret[dn_mask] < 0).mean()), 4) if dn_mask.any() else None
    return buy_hit, sell_hit


def _compute_mean_rank_ic(df: pd.DataFrame, score_col: str, target_col: str = "fwd_ret_exec_5d") -> Optional[float]:
    ics: List[float] = []
    for _, grp in df.groupby("date"):
        s = pd.to_numeric(grp[score_col], errors="coerce")
        y = pd.to_numeric(grp[target_col], errors="coerce")
        ok = s.notna() & y.notna()
        if ok.sum() >= 5 and s[ok].nunique() > 1 and y[ok].nunique() > 1:
            rho, _ = spearmanr(s[ok], y[ok])
            if np.isfinite(rho):
                ics.append(float(rho))
    return round(float(np.mean(ics)), 4) if ics else None


def _summarize_model(
    window: str,
    model_name: str,
    df: pd.DataFrame,
    score_col: str,
    pred_col: str,
    event_prior_hits: int = 0,
    dissent_populated: int = 0,
    hard_veto_violations: int = 0,
    consistency_warnings_count: int = 0,
) -> Dict[str, Any]:
    sc = _score_3class(df["y_true_3c"], df[pred_col])
    buy_hit, sell_hit = _compute_hit_rates(df["fwd_ret_exec_5d"], df[pred_col])
    n = max(1, int(sc["n_samples"]))
    p_up = round(float((df[pred_col] == "UP").mean()), 4)
    p_sw = round(float((df[pred_col] == "SIDEWAYS").mean()), 4)
    p_dn = round(float((df[pred_col] == "DOWN").mean()), 4)
    mean_ic = _compute_mean_rank_ic(df, score_col)
    return {
        "window": window,
        "model": model_name,
        "n_samples": int(sc["n_samples"]),
        "accuracy_3class": sc["accuracy_3class"],
        "macro_f1": sc["macro_f1"],
        "f1_down": sc["f1_down"],
        "f1_sideways": sc["f1_sideways"],
        "f1_up": sc["f1_up"],
        "binary_up_accuracy": sc["binary_up_accuracy"],
        "buy_hit_rate": buy_hit,
        "sell_hit_rate": sell_hit,
        "pct_pred_up": p_up,
        "pct_pred_sideways": p_sw,
        "pct_pred_down": p_dn,
        "mean_rank_ic": mean_ic,
        "event_prior_hits": int(event_prior_hits),
        "dissent_populated_pct": round(dissent_populated / n, 4),
        "hard_veto_violations": int(hard_veto_violations),
        "consistency_warnings": int(consistency_warnings_count),
    }


def run_post_fix_accuracy_audit(
    save_csv: bool = True,
    tables_dir: Optional[Path] = None,
    research_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Evaluate post-fix rule & debate-veto multi-agent accuracy on Val_2025 and Test_2026."""
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR
    r_dir = Path(research_dir) if research_dir else RESEARCH_DATA_DIR

    tech_df = pd.read_parquet(r_dir / "technical_features_v1_1.parquet")
    oos_df = pd.read_parquet(t_dir / "track_a_oos_predictions.parquet")
    news_df = pd.read_parquet(r_dir / "news_structured_pit.parquet")

    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    oos_df["date"] = pd.to_datetime(oos_df["date"]).dt.normalize()

    overlap_cols = [c for c in ("Open", "Close", "Volume", "VNI_Close") if c in oos_df.columns and c in tech_df.columns]
    merged = tech_df.merge(
        oos_df.drop(columns=overlap_cols, errors="ignore"),
        on=["date", "ticker"],
        how="inner",
    )
    reg_df = detect_market_regimes(merged)
    reg_col = "market_regime" if "market_regime" in reg_df.columns else "regime"
    reg_keep = [c for c in ("date", reg_col, "max_equity_exposure") if c in reg_df.columns]
    reg_sub = reg_df[reg_keep].drop_duplicates(subset=["date"])
    if reg_col != "market_regime":
        reg_sub = reg_sub.rename(columns={reg_col: "market_regime"})
    drop_existing = [c for c in ("market_regime", "max_equity_exposure") if c in merged.columns]
    if drop_existing:
        merged = merged.drop(columns=drop_existing)
    merged = merged.merge(reg_sub, on="date", how="left")
    merged["y_true_3c"] = _label_true_3class(merged["fwd_ret_exec_5d"], band=0.01)

    mkt_cal = pd.DatetimeIndex(sorted(tech_df["date"].unique()))
    fund_df, _ = build_track_b_pit_fundamental_tables(market_calendar=mkt_cal)

    ev_priors = _load_frozen_event_priors(t_dir / "bm02_event_study_integration_ablation.csv")
    m5_orch = MultiAgentOrchestrator(
        mode="rule",
        anonymize_tickers=True,
        event_study_priors=ev_priors or None,
    )
    m7_orch = DebateVetoOrchestrator(
        mode="rule",
        n_rounds=2,
        enable_veto=True,
        anonymize_tickers=True,
        event_study_priors=ev_priors or None,
    )

    windows = [
        ("Val_2025", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
        ("Test_2026", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")),
    ]

    summary_rows: List[Dict[str, Any]] = []
    for w_name, start_dt, end_dt in windows:
        w_df = merged[
            (merged["date"] >= start_dt)
            & (merged["date"] <= end_dt)
            & (merged["fwd_ret_exec_5d"].notna())
        ].copy()
        w_dates = sorted(w_df["date"].unique())
        rebal_dates = w_dates[::5]
        grid_df = w_df[w_df["date"].isin(rebal_dates)].copy()

        # 1. ML Baselines on exact same 5-session rebalance grid
        for m_name, pcol, thr in (
            ("ML_Logistic", "pred_ML_Logistic", 0.03),
            ("ML_MLP", "pred_ML_MLP", 0.03),
        ):
            tmp = grid_df.copy()
            tmp["y_pred_3c"] = _label_pred_numeric_3class(tmp[pcol], thr=thr)
            summary_rows.append(_summarize_model(w_name, m_name, tmp, pcol, "y_pred_3c"))

        # 2. M5 Post-Fix Rule + M7 Debate R2 + Risk Veto Post-Fix
        m5_records: List[Dict[str, Any]] = []
        m7_records: List[Dict[str, Any]] = []
        m5_ev_hits = 0
        m5_dissent = 0
        m5_warns = 0
        m7_ev_hits = 0
        m7_dissent = 0
        m7_veto_viol = 0
        m7_warns = 0

        for d in rebal_dates:
            day_panel = grid_df[grid_df["date"] == d].copy()
            tgt_map = dict(zip(day_panel["ticker"], day_panel["fwd_ret_exec_5d"]))
            true_map = dict(zip(day_panel["ticker"], day_panel["y_true_3c"]))

            snaps_m5 = m5_orch.evaluate_day(
                day_panel=day_panel,
                fundamental_df=fund_df,
                news_df=news_df,
                ml_prior_col="pred_ML_Logistic",
            )
            for s in snaps_m5:
                if "(EventStudy prior active)" in s.news.rationale:
                    m5_ev_hits += 1
                if s.dissent_summary.strip():
                    m5_dissent += 1
                m5_warns += len(s.consistency_warnings)
                m5_records.append({
                    "date": d,
                    "ticker": s.ticker,
                    "score": s.judge.target_score,
                    "action": s.judge.action,
                    "fwd_ret_exec_5d": tgt_map.get(s.ticker),
                    "y_true_3c": true_map.get(s.ticker),
                })

            _, traces_m7 = m7_orch.evaluate_day(
                day_panel=day_panel,
                fundamental_df=fund_df,
                news_df=news_df,
                ml_prior_col="pred_ML_Logistic",
            )
            for tr in traces_m7:
                fs = tr.final_snapshot
                if "(EventStudy prior active)" in fs.news.rationale:
                    m7_ev_hits += 1
                if tr.dissent_summary.strip() or fs.dissent_summary.strip():
                    m7_dissent += 1
                if (
                    tr.risk_veto.veto_triggered
                    and tr.risk_veto.severity == "HARD_VETO"
                    and tr.risk_veto.final_action == "BUY"
                ):
                    m7_veto_viol += 1
                m7_warns += len(tr.consistency_warnings) + len(fs.consistency_warnings)
                m7_records.append({
                    "date": d,
                    "ticker": tr.ticker,
                    "score": fs.judge.target_score,
                    "action": tr.risk_veto.final_action,
                    "fwd_ret_exec_5d": tgt_map.get(tr.ticker),
                    "y_true_3c": true_map.get(tr.ticker),
                })

        df_m5 = pd.DataFrame(m5_records)
        df_m5["y_pred_3c"] = _label_pred_action_3class(df_m5["action"])
        summary_rows.append(
            _summarize_model(
                w_name,
                "M5_PostFix_Rule",
                df_m5,
                "score",
                "y_pred_3c",
                event_prior_hits=m5_ev_hits,
                dissent_populated=m5_dissent,
                consistency_warnings_count=m5_warns,
            )
        )

        df_m7 = pd.DataFrame(m7_records)
        df_m7["y_pred_3c"] = _label_pred_action_3class(df_m7["action"])
        summary_rows.append(
            _summarize_model(
                w_name,
                "M7_DebateR2_Veto_PostFix",
                df_m7,
                "score",
                "y_pred_3c",
                event_prior_hits=m7_ev_hits,
                dissent_populated=m7_dissent,
                hard_veto_violations=m7_veto_viol,
                consistency_warnings_count=m7_warns,
            )
        )

    out_df = pd.DataFrame(summary_rows)
    if save_csv:
        t_dir.mkdir(parents=True, exist_ok=True)
        out_path = t_dir / "accuracy_post_fix_audit.csv"
        out_df.to_csv(out_path, index=False, encoding="utf-8")
        logger.info(f"Saved post-fix accuracy audit to {out_path}")
    return out_df


def main() -> None:
    df = run_post_fix_accuracy_audit(save_csv=True)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)
    print("=== POST-FIX OUT-OF-SAMPLE ACCURACY AUDIT (Val_2025 & Test_2026) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
