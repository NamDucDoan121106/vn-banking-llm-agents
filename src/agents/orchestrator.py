"""Multi-Agent Orchestrator & Regime-Gated Turnover-Controlled Portfolio Allocator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.agents.schemas import MultiAgentSnapshot
from src.agents.specialists import (
    AgentMode,
    FundamentalAgent,
    JudgeAgent,
    NewsSentimentAgent,
    RegimeAgent,
    TechnicalAgent,
)
from src.llm.client import LLMClient


class MultiAgentOrchestrator:
    """Coordinates Technical, Fundamental (PIT), News, Regime, and Judge agents."""

    def __init__(
        self,
        mode: AgentMode = "rule",
        llm_client: Optional[LLMClient] = None,
        judge_llm_client: Optional[LLMClient] = None,
    ):
        self.mode = mode
        self.technical_agent = TechnicalAgent(mode=mode, llm_client=llm_client)
        self.fundamental_agent = FundamentalAgent(mode=mode, llm_client=llm_client)
        self.news_agent = NewsSentimentAgent(mode=mode, llm_client=llm_client)
        self.regime_agent = RegimeAgent()
        self.judge_agent = JudgeAgent(
            mode=mode,
            llm_client=judge_llm_client if judge_llm_client is not None else llm_client,
        )

    def evaluate_day(
        self,
        day_panel: pd.DataFrame,
        fundamental_df: Optional[pd.DataFrame] = None,
        news_df: Optional[pd.DataFrame] = None,
        ml_prior_col: Optional[str] = None,
    ) -> List[MultiAgentSnapshot]:
        """Run all specialist agents and the Judge for every ticker on one trading date."""
        if day_panel.empty:
            return []

        enriched = day_panel.copy()
        for col in ("ret_1d", "momentum_5d", "momentum_20d", "close_to_sma_20d", "close_to_sma_50d"):
            if col in enriched.columns and len(enriched) >= 2:
                vals = pd.to_numeric(enriched[col], errors="coerce")
                std_val = float(vals.std(ddof=0))
                enriched[f"_cs_{col}"] = (
                    ((vals - float(vals.mean())) / std_val).clip(-2.5, 2.5).fillna(0.0)
                    if std_val > 1e-12
                    else 0.0
                )

        regime_sig = self.regime_agent.evaluate(enriched.iloc[0])
        enriched["_market_regime"] = regime_sig.regime
        snapshots: List[MultiAgentSnapshot] = []

        for _, row in enriched.sort_values("ticker").iterrows():
            ticker = str(row["ticker"])
            as_of = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")

            tech_sig = self.technical_agent.evaluate(row)
            fund_sig = self.fundamental_agent.evaluate(ticker, as_of, fundamental_df=fundamental_df)
            news_sig = self.news_agent.evaluate(ticker, as_of, news_df=news_df)

            ml_prior: Optional[float] = None
            if ml_prior_col and ml_prior_col in row.index and pd.notna(row[ml_prior_col]):
                ml_prior = float(row[ml_prior_col])

            judge_dec = self.judge_agent.evaluate(
                technical=tech_sig,
                fundamental=fund_sig,
                news=news_sig,
                regime=regime_sig,
                ml_prior_score=ml_prior,
            )

            snapshots.append(
                MultiAgentSnapshot(
                    ticker=ticker,
                    as_of=as_of,
                    pit_checked=True,
                    technical=tech_sig,
                    fundamental=fund_sig,
                    news=news_sig,
                    regime=regime_sig,
                    judge=judge_dec,
                )
            )
        return snapshots


def save_snapshots_jsonl(snapshots: List[MultiAgentSnapshot], output_path: Path) -> Path:
    """Persist auditable Multi-Agent decision traces as JSON Lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for snap in snapshots:
            f.write(snap.model_dump_json() + "\n")
    return output_path


def allocate_weights_with_hysteresis(
    decisions_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    score_col: str = "score",
    exposure_col: str = "max_equity_exposure",
    top_k: int = 2,
    entry_threshold: float = 0.0,
    hold_threshold: float = -0.02,
    switch_margin: float = 0.05,
) -> pd.DataFrame:
    """Convert scores + regime exposure caps into low-turnover target weights.

    Hysteresis rule:
    - Currently held tickers stay eligible if their score remains > `hold_threshold`.
    - A new challenger replaces a held ticker only if its score exceeds the held
      ticker's score by at least `switch_margin` (avoids churning on tiny noise).
    - Total equity allocation on each rebalance date is capped by `max_equity_exposure`.
    """
    all_tickers = sorted(decisions_df["ticker"].unique().tolist())
    prev_held: List[str] = []
    rows = []

    for d in rebalance_dates:
        day_df = decisions_df[decisions_df["date"] == d].dropna(subset=[score_col]).copy()
        if day_df.empty:
            for t in all_tickers:
                rows.append({"date": d, "ticker": t, "target_weight": 0.0})
            prev_held = []
            continue

        scores = dict(zip(day_df["ticker"], day_df[score_col].astype(float)))
        budget = float(day_df[exposure_col].iloc[0]) if exposure_col in day_df.columns else 1.0
        budget = float(np.clip(budget, 0.0, 1.0))

        if budget <= 1e-6:
            chosen: List[str] = []
        else:
            # Keep previously held stocks that still pass the hold floor
            retained = [t for t in prev_held if t in scores and scores[t] > hold_threshold]
            retained.sort(key=lambda t: scores[t], reverse=True)
            chosen = retained[:top_k]

            challengers = [
                t for t, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
                if t not in chosen and sc > entry_threshold
            ]

            # Fill empty slots first
            while len(chosen) < top_k and challengers:
                chosen.append(challengers.pop(0))

            # Replace weakest held stock only if challenger exceeds by `switch_margin`
            while challengers and chosen:
                weakest = min(chosen, key=lambda t: scores[t])
                best_chal = challengers[0]
                if scores[best_chal] >= scores[weakest] + switch_margin:
                    chosen.remove(weakest)
                    chosen.append(best_chal)
                    challengers.pop(0)
                else:
                    break

        w = (budget / len(chosen)) if chosen else 0.0
        for t in all_tickers:
            rows.append({"date": d, "ticker": t, "target_weight": w if t in chosen else 0.0})
        prev_held = list(chosen)

    return pd.DataFrame(rows)
