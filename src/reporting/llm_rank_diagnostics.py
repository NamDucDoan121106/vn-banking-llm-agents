"""Diagnostic (not tuning): compare ranking & allocation quality across Rule and LLM variants."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from scipy.stats import spearmanr

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.backtest.engine import BacktestConfig, run_backtest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _summarize_variant(
    df: pd.DataFrame,
    fwd: pd.DataFrame,
    tech_feats: pd.DataFrame,
    oos_preds: pd.DataFrame,
    label: str,
) -> Dict[str, Any]:
    d = df.merge(fwd, on=["date", "ticker"], how="left")
    if "momentum_5d" in tech_feats.columns:
        d = d.merge(tech_feats[["date", "ticker", "momentum_5d"]], on=["date", "ticker"], how="left")
    if "pred_ML_Logistic" in oos_preds.columns:
        d = d.merge(oos_preds[["date", "ticker", "pred_ML_Logistic"]], on=["date", "ticker"], how="left")

    d_eval = d.dropna(subset=["fwd5"]).copy()
    ics: List[float] = []
    top2: List[float] = []
    tech_ic: List[float] = []
    for _, x in d_eval.groupby("date"):
        if x["judge_score"].nunique() > 1:
            ics.append(float(spearmanr(x["judge_score"], x["fwd5"]).correlation))
        top = x.nlargest(2, "judge_score")["fwd5"].mean()
        top2.append(float(top - x["fwd5"].mean()))
        if x["tech_score"].nunique() > 1:
            tech_ic.append(float(spearmanr(x["tech_score"], x["fwd5"]).correlation))

    ics_s = pd.Series(ics).dropna()
    tech_ic_s = pd.Series(tech_ic).dropna()
    disp = float(d_eval.groupby("date")["judge_score"].std().mean()) if not d_eval.empty else 0.0

    mean_ic = float(ics_s.mean()) if not ics_s.empty else 0.0
    ic_std = float(ics_s.std(ddof=1)) if len(ics_s) > 1 else 0.0
    ic_tstat = float(mean_ic / (ic_std / (len(ics_s) ** 0.5))) if ic_std > 0 else 0.0
    hit_rate = float((ics_s > 0).mean()) if not ics_s.empty else 0.0
    top2_excess = float(pd.Series(top2).mean()) if top2 else 0.0
    tech_mean_ic = float(tech_ic_s.mean()) if not tech_ic_s.empty else 0.0

    corr_tech_mom5 = (
        float(d["tech_score"].corr(d["momentum_5d"], method="spearman"))
        if "momentum_5d" in d.columns and d["tech_score"].nunique() > 1
        else 0.0
    )
    corr_judge_ml = (
        float(d["judge_score"].corr(d["pred_ML_Logistic"], method="spearman"))
        if "pred_ML_Logistic" in d.columns and d["judge_score"].nunique() > 1
        else 0.0
    )
    judge_mean = float(d["judge_score"].mean()) if not d.empty else 0.0
    nz_news = int((d["news_score"] != 0).sum()) if "news_score" in d.columns else 0
    verified_fund = (
        int((d["fund_pit_status"] == "VERIFIED_PIT").sum())
        if "fund_pit_status" in d.columns
        else 0
    )

    print(
        f"{label}: dates={d_eval['date'].nunique()} meanRankIC={mean_ic:+.4f} "
        f"IC_t={ic_tstat:+.2f} hit={hit_rate:.2%} "
        f"top2_excess_5d={top2_excess:+.4%} score_disp={disp:.3f} "
        f"techRankIC={tech_mean_ic:+.4f} corr(tech,m5)={corr_tech_mom5:+.3f} "
        f"corr(judge,ML)={corr_judge_ml:+.3f} judge_mean={judge_mean:+.3f} "
        f"nz_news={nz_news} pit_fund={verified_fund}"
    )
    return {
        "variant": label,
        "n_dates": int(d_eval["date"].nunique()),
        "mean_rank_ic": mean_ic,
        "rank_ic_tstat": ic_tstat,
        "rank_ic_hit_rate": hit_rate,
        "top2_excess_fwd5": top2_excess,
        "judge_score_xs_dispersion": disp,
        "tech_score_rank_ic": tech_mean_ic,
        "corr_tech_mom5": corr_tech_mom5,
        "corr_judge_ml": corr_judge_ml,
        "judge_score_mean": judge_mean,
        "nonzero_news_count": nz_news,
        "verified_fund_count": verified_fund,
    }


def run_llm_rank_diagnostics(root: Optional[Path] = None) -> pd.DataFrame:
    """Compare ranking quality & top_k=2/3 backtests across Rule and Live LLM variants."""
    base = Path(root) if root is not None else PROJECT_ROOT

    tech = pd.read_parquet(base / "data/research/technical_features_v1_1.parquet")
    tech["date"] = pd.to_datetime(tech["date"]).dt.normalize()
    tech = tech.sort_values(["ticker", "date"])
    g = tech.groupby("ticker")["Open"]
    tech["fwd5"] = g.shift(-6) / g.shift(-1) - 1.0
    fwd = tech[["date", "ticker", "fwd5"]]

    oos_path = base / "outputs/tables/track_a_oos_predictions.parquet"
    oos_preds = pd.read_parquet(oos_path) if oos_path.is_file() else pd.DataFrame(columns=["date", "ticker"])
    if not oos_preds.empty:
        oos_preds["date"] = pd.to_datetime(oos_preds["date"]).dt.normalize()

    candidates: List[Tuple[str, Path]] = [
        ("M5_llm_v1", base / "outputs/tables/multi_agent_decisions_m5_llm.csv"),
        ("M5_llm_v2", base / "outputs/tables/multi_agent_decisions_m5_llm_v2.csv"),
        ("M5_llm_v2_pit31", base / "outputs/tables/multi_agent_decisions_m5_llm_v2_pit31.csv"),
    ]
    loaded_variants: List[Tuple[str, pd.DataFrame]] = []
    ref_dates: Optional[pd.DatetimeIndex] = None
    for label, p in candidates:
        if p.is_file():
            df_v = pd.read_csv(p, parse_dates=["date"])
            df_v["date"] = pd.to_datetime(df_v["date"]).dt.normalize()
            loaded_variants.append((label, df_v))
            if ref_dates is None:
                ref_dates = pd.DatetimeIndex(sorted(df_v["date"].unique()))

    rule_path = base / "outputs/tables/multi_agent_decisions_m5.csv"
    if rule_path.is_file():
        rule_df = pd.read_csv(rule_path, parse_dates=["date"])
        rule_df["date"] = pd.to_datetime(rule_df["date"]).dt.normalize()
        if ref_dates is not None:
            rule_df = rule_df[rule_df["date"].isin(ref_dates)].copy()
        loaded_variants.insert(0, ("M5_rule", rule_df))

    rows = [_summarize_variant(df_v, fwd, tech, oos_preds, label) for label, df_v in loaded_variants]
    out_df = pd.DataFrame(rows)
    out_path = base / "outputs/tables/live_llm_vs_rule_rank_diagnostics.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    if ref_dates is not None and len(ref_dates) > 0:
        reb_dates = list(ref_dates)
        oos_mkt = tech[tech["date"] >= reb_dates[0]][
            ["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]
        ].copy()
        bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
        topk_rows: List[Dict[str, Any]] = []
        for k in (2, 3):
            for label, df_v in loaded_variants:
                sig = allocate_weights_with_hysteresis(
                    df_v,
                    rebalance_dates=reb_dates,
                    score_col="judge_score",
                    exposure_col="max_equity_exposure",
                    top_k=k,
                    entry_threshold=0.06,
                    hold_threshold=-0.10,
                    switch_margin=0.22,
                )
                res = run_backtest(oos_mkt, sig, bt_cfg)
                m = res.metrics
                avg_exp = float(sig.groupby("date")["target_weight"].sum().mean()) if not sig.empty else 0.0
                topk_rows.append({
                    "top_k": k,
                    "variant": label,
                    "n_sessions": m["n_sessions"],
                    "total_return": m["total_return"],
                    "cagr": m["cagr"],
                    "sharpe_ratio": m["sharpe_ratio"],
                    "sortino_ratio": m["sortino_ratio"],
                    "max_drawdown": m["max_drawdown"],
                    "excess_return": m["excess_return"],
                    "n_executed_trades": m["n_executed_trades"],
                    "total_costs_pct": m["total_costs_pct"],
                    "avg_target_exposure": avg_exp,
                })
        topk_df = pd.DataFrame(topk_rows)
        topk_path = base / "outputs/tables/live_llm_topk_apples_to_apples.csv"
        topk_df.to_csv(topk_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved apples-to-apples top_k=2/3 comparison -> {topk_path}")

    return out_df


if __name__ == "__main__":
    run_llm_rank_diagnostics()
