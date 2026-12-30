"""Unit tests for JudgeAgent 3-class probability fusion and unmuted news gate."""

from __future__ import annotations

import pandas as pd

from src.agents.debate_veto import DebateVetoOrchestrator
from src.agents.orchestrator import MultiAgentOrchestrator
from src.agents.schemas import (
    FundamentalSignal,
    NewsSentimentSignal,
    RegimeSignal,
    TechnicalSignal,
)
from src.agents.specialists import JudgeAgent


def _neutral_signals(news_score: float = 0.0, news_sent: str = "NO_NEWS") -> tuple:
    tech = TechnicalSignal(
        ticker="VCB",
        as_of="2025-06-10",
        signal="NEUTRAL",
        score=0.0,
        confidence=0.5,
        key_indicators=[],
        rationale="Neutral tech",
    )
    fund = FundamentalSignal(
        ticker="VCB",
        as_of="2025-06-10",
        pit_status="NO_VERIFIED_FUNDAMENTAL",
        signal="NEUTRAL",
        score=0.0,
        confidence=0.0,
        rationale="No PIT fund",
    )
    news = NewsSentimentSignal(
        ticker="VCB",
        as_of="2025-06-10",
        sentiment=news_sent,  # type: ignore[arg-type]
        score=news_score,
        confidence=0.7 if news_sent != "NO_NEWS" else 0.0,
        n_articles=2 if news_sent != "NO_NEWS" else 0,
        key_events=[],
        rationale="News test",
    )
    regime = RegimeSignal(
        as_of="2025-06-10",
        regime="SIDEWAYS",
        score=0.0,
        max_equity_exposure=0.75,
        vni_momentum_20d=0.01,
        vni_volatility_20d_ann=0.18,
        rationale="Sideways regime",
    )
    return tech, fund, news, regime


def test_judge_unmuted_news_gate_shifts_score() -> None:
    judge = JudgeAgent(mode="rule")
    tech, fund, news_zero, regime = _neutral_signals(news_score=0.0, news_sent="NO_NEWS")
    _, _, news_pos, _ = _neutral_signals(news_score=0.15, news_sent="POSITIVE")

    dec_zero = judge.evaluate(tech, fund, news_zero, regime, ml_prior_score=0.0)
    dec_pos = judge.evaluate(tech, fund, news_pos, regime, ml_prior_score=0.0)
    assert dec_pos.target_score > dec_zero.target_score


def test_judge_3class_fusion_high_buy_and_cautious_sideways() -> None:
    judge = JudgeAgent(mode="rule")
    tech, fund, news, regime = _neutral_signals()

    dec_buy = judge.evaluate(
        tech,
        fund,
        news,
        regime,
        ml_3c_probs={"DOWN": 0.15, "SIDEWAYS": 0.25, "UP": 0.60},
    )
    assert dec_buy.action == "BUY"
    assert dec_buy.prob_up == 0.60
    assert dec_buy.prob_sideways == 0.25
    assert dec_buy.prob_down == 0.15
    assert dec_buy.conviction_tier == "HIGH"

    dec_sw = judge.evaluate(
        tech,
        fund,
        news,
        regime,
        ml_3c_probs={"DOWN": 0.20, "SIDEWAYS": 0.55, "UP": 0.25},
    )
    assert dec_sw.action == "HOLD"
    assert dec_sw.conviction_tier == "CAUTIOUS"


def test_judge_legacy_backwards_compat_without_3c_probs() -> None:
    judge = JudgeAgent(mode="rule")
    tech, fund, news, regime = _neutral_signals()
    dec = judge.evaluate(tech, fund, news, regime, ml_prior_score=0.08)
    assert dec.prob_up is None
    assert dec.prob_sideways is None
    assert dec.prob_down is None
    assert dec.conviction_tier == "MEDIUM"
    assert dec.action == "BUY"


def test_orchestrator_and_debate_veto_forward_3c_probs_and_veto_tier() -> None:
    row = pd.DataFrame([
        {
            "date": pd.Timestamp("2025-06-10"),
            "ticker": "VCB",
            "Close": 90.0,
            "Open": 89.0,
            "High": 91.0,
            "Low": 88.5,
            "Volume": 3_000_000.0,
            "ret_1d": 0.02,
            "momentum_5d": 0.05,
            "momentum_20d": 0.08,
            "close_to_sma_20d": 0.04,
            "close_to_sma_50d": 0.06,
            "rsi_14": 82.0,  # Overheated chase triggers Veto
            "volatility_20d_ann": 0.24,
            "vni_momentum_20d": -0.10,
            "vni_volatility_20d_ann": 0.35,
            "market_regime": "BEAR_STRESS",
            "max_equity_exposure": 0.30,
            "pred_ML_Ensemble3C": 0.45,
            "prob_down": 0.15,
            "prob_sideways": 0.25,
            "prob_up": 0.60,
        }
    ])

    orch = MultiAgentOrchestrator(mode="rule", anonymize_tickers=True)
    snaps = orch.evaluate_day(row, ml_prior_col="pred_ML_Ensemble3C")
    assert snaps[0].judge.prob_up == 0.60
    assert snaps[0].judge.prob_down == 0.15

    d_orch = DebateVetoOrchestrator(mode="rule", n_rounds=2, enable_veto=True, anonymize_tickers=True)
    d_snaps, d_traces = d_orch.evaluate_day(row, ml_prior_col="pred_ML_Ensemble3C")
    dj = d_snaps[0].judge
    assert dj.prob_up is not None and dj.prob_sideways is not None and dj.prob_down is not None
    assert 0.0 < dj.prob_up < 0.60
    assert dj.prob_down > 0.15
    assert dj.prob_up + dj.prob_sideways + dj.prob_down == 1.0 or abs((dj.prob_up + dj.prob_sideways + dj.prob_down) - 1.0) <= 1e-3
    assert d_traces[0].risk_veto.veto_triggered
    if d_traces[0].risk_veto.severity == "HARD_VETO":
        assert dj.conviction_tier == "CAUTIOUS"
        assert dj.action != "BUY"
    assert d_snaps[0].consistency_warnings == []
    assert d_traces[0].consistency_warnings == []
