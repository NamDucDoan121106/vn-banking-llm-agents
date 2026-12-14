"""Diagnostic (not tuning): compare ranking quality of LLM vs Rule judge scores on the same 60 OOS rebalance dates."""
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _summarize_variant(df: pd.DataFrame, fwd: pd.DataFrame, label: str) -> Dict[str, object]:
    d = df.merge(fwd, on=["date", "ticker"], how="left").dropna(subset=["fwd5"])
    ics: List[float] = []
    top2: List[float] = []
    for _, x in d.groupby("date"):
        if x["judge_score"].nunique() > 1:
            ics.append(float(spearmanr(x["judge_score"], x["fwd5"]).correlation))
        top = x.nlargest(2, "judge_score")["fwd5"].mean()
        top2.append(float(top - x["fwd5"].mean()))

    ics_s = pd.Series(ics).dropna()
    disp = float(d.groupby("date")["judge_score"].std().mean())
    tech_ic: List[float] = []
    for _, x in d.groupby("date"):
        if x["tech_score"].nunique() > 1:
            tech_ic.append(float(spearmanr(x["tech_score"], x["fwd5"]).correlation))
    tech_ic_s = pd.Series(tech_ic).dropna()

    mean_ic = float(ics_s.mean())
    ic_tstat = float(mean_ic / (ics_s.std(ddof=1) / (len(ics_s) ** 0.5)))
    hit_rate = float((ics_s > 0).mean())
    top2_excess = float(pd.Series(top2).mean())
    tech_mean_ic = float(tech_ic_s.mean())

    print(
        f"{label}: dates={d['date'].nunique()} meanRankIC={mean_ic:+.4f} "
        f"IC_t={ic_tstat:+.2f} hit={hit_rate:.2%} "
        f"top2_excess_5d={top2_excess:+.4%} score_dispersion={disp:.3f} "
        f"techRankIC={tech_mean_ic:+.4f}"
    )
    return {
        "variant": label,
        "n_dates": int(d["date"].nunique()),
        "mean_rank_ic": mean_ic,
        "rank_ic_tstat": ic_tstat,
        "rank_ic_hit_rate": hit_rate,
        "top2_excess_fwd5": top2_excess,
        "judge_score_xs_dispersion": disp,
        "tech_score_rank_ic": tech_mean_ic,
    }


def run_llm_rank_diagnostics(root: Optional[Path] = None) -> pd.DataFrame:
    """Compare ranking quality of LLM vs Rule judge scores on the same OOS rebalance dates."""
    base = Path(root) if root is not None else PROJECT_ROOT

    tech = pd.read_parquet(base / "data/research/technical_features_v1_1.parquet")
    tech["date"] = pd.to_datetime(tech["date"]).dt.normalize()
    tech = tech.sort_values(["ticker", "date"])
    g = tech.groupby("ticker")["Open"]
    # Execution-aligned forward return: enter Open[t+1], exit Open[t+6] (5-session holding)
    tech["fwd5"] = g.shift(-6) / g.shift(-1) - 1.0
    fwd = tech[["date", "ticker", "fwd5"]]

    llm = pd.read_csv(base / "outputs/tables/multi_agent_decisions_m5_llm.csv", parse_dates=["date"])
    rule = pd.read_csv(base / "outputs/tables/multi_agent_decisions_m5.csv", parse_dates=["date"])
    rule = rule[rule["date"].isin(llm["date"].unique())]

    rows = [_summarize_variant(rule, fwd, "M5_rule"), _summarize_variant(llm, fwd, "M5_llm")]
    out_df = pd.DataFrame(rows)
    out_path = base / "outputs/tables/live_llm_vs_rule_rank_diagnostics.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"M5_llm actions: {llm['judge_action'].value_counts().to_dict()}")
    print(f"M5_rule actions: {rule['judge_action'].value_counts().to_dict()}")
    return out_df


if __name__ == "__main__":
    run_llm_rank_diagnostics()
