"""Offline unit tests for Regime Detector, Multi-Agent LLM system, and Orchestrator."""

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agents import (
    FundamentalAgent,
    JudgeDecision,
    MultiAgentOrchestrator,
    NewsSentimentAgent,
    NewsSentimentSignal,
    TechnicalSignal,
    allocate_weights_with_hysteresis,
)
from src.llm.client import LLMClient
from src.regime.detector import classify_regime_row, detect_market_regimes


def test_regime_classification_states():
    reg, _, cap, _ = classify_regime_row(0.01, 0.04, 0.16)
    assert reg == "BULL_CALM" and cap == 1.0

    reg, _, cap, _ = classify_regime_row(0.01, 0.03, 0.24)
    assert reg == "BULL_VOLATILE" and cap == 0.70

    reg, _, cap, _ = classify_regime_row(0.002, 0.005, 0.18)
    assert reg == "SIDEWAYS" and cap == 0.50

    reg, _, cap, _ = classify_regime_row(-0.02, -0.05, 0.30)
    assert reg == "BEAR_STRESS" and cap == 0.25


def test_fundamental_agent_strict_pit_guard():
    agent = FundamentalAgent(mode="rule")

    # Unverified rows must be rejected even if available_date <= as_of
    unverified_df = pd.DataFrame([{
        "ticker": "VCB",
        "fiscal_period": "2025-Q3",
        "available_date": "2025-10-31",
        "pit_eligible": False,
        "roe_ttm": 0.21,
    }])
    res_blocked = agent.evaluate("VCB", "2025-11-15", fundamental_df=unverified_df)
    assert res_blocked.pit_status == "NO_VERIFIED_FUNDAMENTAL"
    assert res_blocked.score == 0.0
    assert res_blocked.confidence == 0.0

    # Future PIT-eligible row must not leak into earlier date
    verified_df = pd.DataFrame([{
        "ticker": "VCB",
        "fiscal_period": "2025-Q3",
        "available_date": "2025-10-31",
        "pit_eligible": True,
        "roe_ttm": 0.21,
        "nim_ttm": 0.035,
        "profit_growth_yoy": 0.18,
    }])
    res_before = agent.evaluate("VCB", "2025-10-30", fundamental_df=verified_df)
    assert res_before.pit_status == "NO_VERIFIED_FUNDAMENTAL"

    res_after = agent.evaluate("VCB", "2025-10-31", fundamental_df=verified_df)
    assert res_after.pit_status == "VERIFIED_PIT"
    assert res_after.score > 0.0


def test_news_agent_prevents_intraday_and_future_leakage():
    agent = NewsSentimentAgent(mode="rule", lookback_days=7)
    news_df = pd.DataFrame([
        {
            "ticker_candidates": ["VCB"],
            "title": "Vietcombank báo lãi kỷ lục tăng trưởng mạnh",
            "lead": "Lành mạnh và tích cực",
            "published_at": pd.Timestamp("2025-05-10 14:00:00", tz="Asia/Ho_Chi_Minh"),
        },
        {
            # Published AFTER 16:00 market close on 2025-05-10 -> must NOT leak at 2025-05-10
            "ticker_candidates": ["VCB"],
            "title": "Rủi ro nợ xấu sụt giảm áp lực lớn",
            "lead": "Thua lỗ nặng",
            "published_at": pd.Timestamp("2025-05-10 18:30:00", tz="Asia/Ho_Chi_Minh"),
        },
        {
            # Published next day -> must NOT leak
            "ticker_candidates": ["VCB"],
            "title": "Tin tương lai thua lỗ",
            "lead": "Sụt giảm",
            "published_at": pd.Timestamp("2025-05-11 09:00:00", tz="Asia/Ho_Chi_Minh"),
        },
    ])

    sig = agent.evaluate("VCB", "2025-05-10", news_df=news_df)
    assert sig.n_articles == 1
    assert sig.sentiment == "POSITIVE"
    assert sig.score > 0.0


def test_llm_structured_output_extracts_fenced_json_and_retries(tmp_path):
    client = LLMClient(provider="ollama", model_name="qwen2.5:3b", cache_dir=tmp_path)
    bad_then_good = [
        "not json at all",
        "```json\n"
        + json.dumps({
            "ticker": "VCB",
            "as_of": "2025-05-10",
            "signal": "BULLISH",
            "score": 0.65,
            "confidence": 0.8,
            "key_drivers": ["Momentum"],
            "rationale": "Đà tăng tốt.",
        })
        + "\n```",
    ]
    with patch.object(client, "generate", side_effect=bad_then_good) as mock_gen:
        parsed = client.generate_structured("test", TechnicalSignal, max_retries=1)
        assert parsed.ticker == "VCB"
        assert parsed.signal == "BULLISH"
        assert parsed.score == pytest.approx(0.65)
        assert mock_gen.call_count == 2


def test_orchestrator_rule_and_mocked_llm_modes(tmp_path):
    day_panel = pd.DataFrame([
        {
            "date": pd.Timestamp("2025-05-10"),
            "ticker": "VCB",
            "ret_1d": 0.015,
            "momentum_5d": 0.03,
            "momentum_20d": 0.06,
            "momentum_60d": 0.10,
            "close_to_sma_20d": 0.02,
            "close_to_sma_50d": 0.04,
            "rsi_14": 60.0,
            "relative_strength_20d": 0.03,
            "volatility_20d_ann": 0.17,
            "volume_zscore_20d": 1.2,
            "vni_momentum_5d": 0.01,
            "vni_momentum_20d": 0.03,
            "vni_volatility_20d_ann": 0.16,
            "pred_ML_Logistic": 0.08,
        },
        {
            "date": pd.Timestamp("2025-05-10"),
            "ticker": "ACB",
            "ret_1d": -0.01,
            "momentum_5d": -0.02,
            "momentum_20d": -0.04,
            "momentum_60d": -0.05,
            "close_to_sma_20d": -0.02,
            "close_to_sma_50d": -0.03,
            "rsi_14": 42.0,
            "relative_strength_20d": -0.04,
            "volatility_20d_ann": 0.20,
            "volume_zscore_20d": -0.5,
            "vni_momentum_5d": 0.01,
            "vni_momentum_20d": 0.03,
            "vni_volatility_20d_ann": 0.16,
            "pred_ML_Logistic": -0.05,
        },
    ])

    orch_rule = MultiAgentOrchestrator(mode="rule")
    snaps = orch_rule.evaluate_day(day_panel, ml_prior_col="pred_ML_Logistic")
    assert len(snaps) == 2
    by_t = {s.ticker: s for s in snaps}
    assert by_t["VCB"].judge.target_score > by_t["ACB"].judge.target_score
    assert by_t["VCB"].fundamental.pit_status == "NO_VERIFIED_FUNDAMENTAL"

    # Mocked LLM mode
    fake_client = MagicMock(spec=LLMClient)
    fake_client.generate_structured.side_effect = [
        TechnicalSignal(ticker="ACB", as_of="2025-05-10", signal="NEUTRAL", score=0.0, confidence=0.5, rationale="OK"),
        JudgeDecision(ticker="ACB", as_of="2025-05-10", action="HOLD", conviction=0.4, target_score=0.0, rationale="OK"),
        TechnicalSignal(ticker="VCB", as_of="2025-05-10", signal="BULLISH", score=0.7, confidence=0.8, rationale="OK"),
        JudgeDecision(ticker="VCB", as_of="2025-05-10", action="BUY", conviction=0.8, target_score=0.6, ml_prior_score=0.08, rationale="OK"),
    ]
    orch_llm = MultiAgentOrchestrator(mode="llm", llm_client=fake_client)
    snaps_llm = orch_llm.evaluate_day(day_panel, ml_prior_col="pred_ML_Logistic")
    assert len(snaps_llm) == 2
    assert {s.ticker: s.judge.action for s in snaps_llm} == {"ACB": "HOLD", "VCB": "BUY"}


def test_hysteresis_allocator_reduces_churn_and_respects_regime_cap():
    d1, d2 = pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-09")
    decisions = pd.DataFrame([
        {"date": d1, "ticker": "VCB", "score": 0.30, "max_equity_exposure": 0.50},
        {"date": d1, "ticker": "MBB", "score": 0.20, "max_equity_exposure": 0.50},
        {"date": d1, "ticker": "TCB", "score": 0.10, "max_equity_exposure": 0.50},
        # On d2, TCB is slightly higher than MBB (0.22 vs 0.20), below switch_margin=0.05 -> keep MBB!
        {"date": d2, "ticker": "VCB", "score": 0.28, "max_equity_exposure": 0.50},
        {"date": d2, "ticker": "MBB", "score": 0.20, "max_equity_exposure": 0.50},
        {"date": d2, "ticker": "TCB", "score": 0.22, "max_equity_exposure": 0.50},
    ])
    weights = allocate_weights_with_hysteresis(
        decisions,
        rebalance_dates=[d1, d2],
        top_k=2,
        switch_margin=0.05,
    )
    w_d2 = weights[weights["date"] == d2].set_index("ticker")["target_weight"]
    assert w_d2.sum() == pytest.approx(0.50)
    assert w_d2["VCB"] == pytest.approx(0.25)
    assert w_d2["MBB"] == pytest.approx(0.25)
    assert w_d2["TCB"] == pytest.approx(0.0)


def test_news_agent_does_not_misclassify_interest_rate_cuts_as_negative():
    agent = NewsSentimentAgent(mode="rule", lookback_days=7)
    news_df = pd.DataFrame([
        {
            "ticker_candidates": ["BID"],
            "title": "BIDV tiên phong giảm lãi suất cho vay hỗ trợ doanh nghiệp",
            "lead": "Ngân hàng hạ lãi suất huy động và cho vay đầu năm.",
            "published_at": pd.Timestamp("2025-05-10 10:00:00", tz="Asia/Ho_Chi_Minh"),
        },
    ])
    sig = agent.evaluate("BID", "2025-05-10", news_df=news_df)
    assert sig.n_articles == 1
    assert sig.sentiment != "NEGATIVE"
    assert sig.score >= 0.0


def test_news_agent_reads_structured_pit_and_filters_admin():
    agent = NewsSentimentAgent(mode="rule", lookback_days=7)
    struct_df = pd.DataFrame([
        {
            "article_id": "adm1",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-10"),
            "doc_category": "DISCLOSURE_ADMIN",
            "extraction_status": "RULE_ROUTINE_ADMIN",
            "event_type": "routine_admin",
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "materiality": "low",
            "summary_en": "Branch address change.",
        },
        {
            "article_id": "mat1",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-09"),
            "doc_category": "DISCLOSURE_MATERIAL",
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "earnings",
            "sentiment": "positive",
            "sentiment_score": 0.8,
            "materiality": "high",
            "summary_en": "VCB reported strong Q1 profit growth.",
        },
        {
            "article_id": "fut1",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-12"),
            "doc_category": "MARKET_NEWS",
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "risk_legal",
            "sentiment": "negative",
            "sentiment_score": -0.9,
            "materiality": "high",
            "summary_en": "Future negative headline.",
        },
    ])

    sig = agent.evaluate("VCB", "2025-05-10", news_df=struct_df)
    assert sig.n_articles == 1
    assert sig.sentiment == "POSITIVE"
    assert sig.score == pytest.approx(0.8)
    assert "earnings" in sig.key_events[0]


def test_batched_llm_orchestrator_anonymizes_tickers_and_restores_output():
    from src.agents.schemas import DayJudgeBatch, DaySpecialistBatch

    day_panel = pd.DataFrame([
        {
            "date": pd.Timestamp("2025-05-10"),
            "ticker": "VCB",
            "ret_1d": -0.01,
            "momentum_5d": -0.02,
            "momentum_20d": 0.03,
            "momentum_60d": 0.05,
            "close_to_sma_20d": -0.01,
            "close_to_sma_50d": 0.02,
            "rsi_14": 46.0,
            "relative_strength_20d": 0.02,
            "volatility_20d_ann": 0.17,
            "volume_zscore_20d": 0.3,
            "vni_momentum_5d": 0.005,
            "vni_momentum_20d": 0.02,
            "vni_volatility_20d_ann": 0.16,
            "pred_ML_Logistic": 0.06,
        },
        {
            "date": pd.Timestamp("2025-05-10"),
            "ticker": "BID",
            "ret_1d": 0.03,
            "momentum_5d": 0.05,
            "momentum_20d": 0.06,
            "momentum_60d": 0.08,
            "close_to_sma_20d": 0.04,
            "close_to_sma_50d": 0.05,
            "rsi_14": 71.0,
            "relative_strength_20d": 0.04,
            "volatility_20d_ann": 0.22,
            "volume_zscore_20d": 1.8,
            "vni_momentum_5d": 0.005,
            "vni_momentum_20d": 0.02,
            "vni_volatility_20d_ann": 0.16,
            "pred_ML_Logistic": -0.04,
        },
    ])
    struct_news = pd.DataFrame([
        {
            "article_id": "n1",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-09"),
            "doc_category": "DISCLOSURE_MATERIAL",
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "earnings",
            "sentiment": "positive",
            "sentiment_score": 0.7,
            "materiality": "high",
            "summary_en": "VCB announced strong quarterly dividend.",
        }
    ])

    captured_prompts = []

    def _fake_generate(prompt, response_model, system_prompt="", **kwargs):
        captured_prompts.append(prompt)
        if response_model is DaySpecialistBatch:
            return DaySpecialistBatch(
                as_of="2025-05-10",
                technical_signals=[
                    TechnicalSignal(ticker="BANK_2", as_of="2025-05-10", signal="BEARISH", score=-0.3, confidence=0.7, rationale="Overbought"),
                    TechnicalSignal(ticker="BANK_6", as_of="2025-05-10", signal="BULLISH", score=0.4, confidence=0.8, rationale="Pullback"),
                ],
                news_signals=[
                    NewsSentimentSignal(ticker="BANK_2", as_of="2025-05-10", n_articles=0, sentiment="NO_NEWS", score=0.0, confidence=0.0, rationale="None"),
                    NewsSentimentSignal(ticker="BANK_6", as_of="2025-05-10", n_articles=1, sentiment="POSITIVE", score=0.7, confidence=0.85, rationale="Dividend"),
                ],
            )
        return DayJudgeBatch(
            as_of="2025-05-10",
            decisions=[
                JudgeDecision(ticker="BANK_2", as_of="2025-05-10", action="REDUCE", conviction=0.6, target_score=-0.3, ml_prior_score=-0.04, rationale="Weak"),
                JudgeDecision(ticker="BANK_6", as_of="2025-05-10", action="BUY", conviction=0.75, target_score=0.4, ml_prior_score=0.06, rationale="Strong"),
            ],
        )

    fake_client = MagicMock(spec=LLMClient)
    fake_client.generate_structured.side_effect = _fake_generate

    orch = MultiAgentOrchestrator(
        mode="llm",
        llm_client=fake_client,
        batch_day_llm=True,
        anonymize_tickers=True,
    )
    snaps = orch.evaluate_day(day_panel, news_df=struct_news, ml_prior_col="pred_ML_Logistic")

    assert len(captured_prompts) == 2
    for p in captured_prompts:
        assert "VCB" not in p
        assert "BID" not in p
        assert "BANK_6" in p
        assert "BANK_2" in p

    by_t = {s.ticker: s for s in snaps}
    assert set(by_t.keys()) == {"BID", "VCB"}
    assert by_t["VCB"].judge.action == "BUY"
    assert by_t["VCB"].judge.target_score == pytest.approx(0.4)
    assert by_t["BID"].judge.action == "REDUCE"


def test_fundamental_agent_llm_quarterly_cache_and_anonymization():
    verified_df = pd.DataFrame([{
        "ticker": "VCB",
        "fiscal_period": "2025-Q3",
        "available_date": "2025-10-31",
        "pit_eligible": True,
        "roe_ttm": 0.21,
        "nim_ttm": 0.035,
        "cir_proxy": 0.32,
        "profit_growth_yoy": 0.18,
    }])

    captured_prompts = []

    def _fake_fund_gen(prompt, response_model, system_prompt=""):
        captured_prompts.append(prompt)
        return response_model(
            ticker="BANK_6",
            as_of="2025-10-31",
            pit_status="VERIFIED_PIT",
            signal="BULLISH",
            score=0.55,
            confidence=0.8,
            key_metrics=["ROE=21.0%", "NIM=3.5%"],
            rationale="Strong profitability.",
        )

    fake_client = MagicMock(spec=LLMClient)
    fake_client.generate_structured.side_effect = _fake_fund_gen

    agent = FundamentalAgent(mode="llm", llm_client=fake_client)
    res1 = agent.evaluate("VCB", "2025-11-05", fundamental_df=verified_df, ticker_alias="BANK_6")
    res2 = agent.evaluate("VCB", "2025-11-12", fundamental_df=verified_df, ticker_alias="BANK_6")

    assert len(captured_prompts) == 2
    assert captured_prompts[0] == captured_prompts[1]
    assert "VCB" not in captured_prompts[0]
    assert "BANK_6" in captured_prompts[0]
    assert "2025-10-31" in captured_prompts[0]
    assert res1.ticker == "VCB" and res1.as_of == "2025-11-05" and res1.pit_status == "VERIFIED_PIT"
    assert res2.ticker == "VCB" and res2.as_of == "2025-11-12" and res2.pit_status == "VERIFIED_PIT"
