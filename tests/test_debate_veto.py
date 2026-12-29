"""Offline unit & integration tests for Adversarial Debate (Bull vs Bear) + Risk Veto (M7)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.agents.debate_veto import (
    BearAgent,
    BullAgent,
    CompactDebateSideBatch,
    CompactDebateSideItem,
    CompactRiskOfficerBatch,
    CompactRiskOfficerItem,
    DebateVetoOrchestrator,
    RiskComplianceVetoAgent,
)
from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.agents.schemas import (
    DebateArgument,
    DebateVetoTrace,
    FundamentalSignal,
    JudgeDecision,
    NewsSentimentSignal,
    RegimeSignal,
    RiskVetoDecision,
    TechnicalSignal,
)
from src.agents.self_learning_bot import CompactBankDecision, CompactCouncilBatch, REAL_TICKER_RE
from src.backtest.engine import BacktestConfig, run_backtest
from src.web.advisor_engine import InvestmentAdvisorService


def _make_sample_panel(n_days: int = 8) -> pd.DataFrame:
    dates = pd.bdate_range("2026-07-01", periods=n_days)
    tickers = ["ACB", "BID", "CTG", "MBB", "TCB", "VCB", "VPB"]
    rows = []
    for d_i, d in enumerate(dates):
        for t_i, t in enumerate(tickers):
            base = 25.0 + t_i * 3.0 + 0.1 * d_i
            rows.append({
                "date": d,
                "ticker": t,
                "Open": base,
                "High": base * 1.015,
                "Low": base * 0.99,
                "Close": base * 1.005,
                "Volume": 2_000_000 + t_i * 100_000,
                "VNI_Close": 1320.0 + d_i,
                "ret_1d": 0.01 - t_i * 0.003,
                "momentum_5d": -0.03 + t_i * 0.012,
                "momentum_20d": 0.04 - t_i * 0.01,
                "close_to_sma_20d": -0.02 + t_i * 0.008,
                "close_to_sma_50d": 0.02 - t_i * 0.005,
                "rsi_14": 42.0 + t_i * 4.5,
                "relative_strength_20d": 0.01,
                "volatility_20d_ann": 0.20 + t_i * 0.02,
                "vni_momentum_20d": 0.02,
                "vni_volatility_20d_ann": 0.14,
                "market_regime": "BULL_CALM",
                "max_equity_exposure": 1.0,
                "pred_ML_Logistic": 0.06 - t_i * 0.018,
            })
    return pd.DataFrame(rows)


def test_debate_veto_schema_clamping() -> None:
    arg = DebateArgument(side="BULL", round_num=1, ticker="ACB", conviction=1.7, thesis="Bullish thesis")
    assert arg.conviction == pytest.approx(1.0)

    arg_neg = DebateArgument(side="BEAR", round_num=2, ticker="BID", conviction=-0.3, thesis="Bearish thesis")
    assert arg_neg.conviction == pytest.approx(0.0)

    veto = RiskVetoDecision(
        ticker="VCB",
        as_of="2026-07-01",
        approved=False,
        veto_triggered=True,
        severity="HARD_VETO",
        original_action="BUY",
        final_action="HOLD",
        original_score=2.5,
        final_score=-1.8,
        exposure_multiplier=1.4,
        triggered_rules=["VETO_BEAR_STRESS_LOW_CONV"],
        rationale="Blocked",
    )
    assert veto.original_score == pytest.approx(1.0)
    assert veto.final_score == pytest.approx(-1.0)
    assert veto.exposure_multiplier == pytest.approx(1.0)


def test_bull_and_bear_two_round_rebuttal_rule() -> None:
    panel = _make_sample_panel(1)
    row = panel.iloc[0].copy()
    row["_cs_momentum_5d"] = -1.2
    tech = TechnicalSignal(ticker="ACB", as_of="2026-07-01", signal="BULLISH", score=0.45, confidence=0.7, rationale="ok")
    fund = FundamentalSignal(ticker="ACB", as_of="2026-07-01", pit_status="VERIFIED_PIT", signal="BULLISH", score=0.40, confidence=0.7, rationale="ok")
    news = NewsSentimentSignal(ticker="ACB", as_of="2026-07-01", n_articles=1, sentiment="POSITIVE", score=0.35, confidence=0.6, rationale="ok")
    regime = RegimeSignal(as_of="2026-07-01", regime="BULL_CALM", score=0.5, max_equity_exposure=1.0, vni_momentum_20d=0.02, vni_volatility_20d_ann=0.14, rationale="calm")

    bull_agent = BullAgent()
    bear_agent = BearAgent()

    b1 = bull_agent.evaluate_rule(row, tech, fund, news, regime, 0.05, "BANK_1", round_num=1)
    s1 = bear_agent.evaluate_rule(row, tech, fund, news, regime, 0.05, "BANK_1", round_num=1)
    assert b1.conviction > s1.conviction

    b2 = bull_agent.evaluate_rule(row, tech, fund, news, regime, 0.05, "BANK_1", round_num=2, opponent_arg=s1)
    s2 = bear_agent.evaluate_rule(row, tech, fund, news, regime, 0.05, "BANK_1", round_num=2, opponent_arg=b1)
    assert "Phản biện V2" in b2.thesis
    assert "Phản biện V2" in s2.thesis


def test_risk_veto_triggers_on_stress_chase_and_negative_news() -> None:
    veto_agent = RiskComplianceVetoAgent()
    tech = TechnicalSignal(ticker="VCB", as_of="2026-07-01", signal="BULLISH", score=0.30, confidence=0.6, rationale="t")
    fund_no = FundamentalSignal(ticker="VCB", as_of="2026-07-01", pit_status="NO_VERIFIED_FUNDAMENTAL", signal="NEUTRAL", score=0.0, confidence=0.0, rationale="none")
    news_neg = NewsSentimentSignal(ticker="VCB", as_of="2026-07-01", n_articles=1, sentiment="NEGATIVE", score=-0.50, confidence=0.8, rationale="bad")
    news_ok = NewsSentimentSignal(ticker="VCB", as_of="2026-07-01", n_articles=0, sentiment="NO_NEWS", score=0.0, confidence=0.0, rationale="none")
    bull = DebateArgument(side="BULL", round_num=1, ticker="VCB", conviction=0.68, thesis="bull")
    bear_hi = DebateArgument(side="BEAR", round_num=1, ticker="VCB", conviction=0.72, thesis="bear")
    prelim = JudgeDecision(ticker="VCB", as_of="2026-07-01", action="BUY", conviction=0.65, target_score=0.18, rationale="prelim")

    # Case 1: BEAR_STRESS low conviction + no PIT fund + deadlock conflict
    reg_stress = RegimeSignal(as_of="2026-07-01", regime="BEAR_STRESS", score=-0.5, max_equity_exposure=0.25, vni_momentum_20d=-0.07, vni_volatility_20d_ann=0.28, rationale="stress")
    row_norm = pd.Series({"rsi_14": 55.0, "_cs_momentum_5d": 0.2, "volatility_20d_ann": 0.45})
    v_stress = veto_agent.evaluate_rule(prelim, row_norm, tech, fund_no, news_ok, reg_stress, bull, bear_hi)
    assert v_stress.veto_triggered is True
    assert v_stress.severity == "HARD_VETO"
    assert v_stress.final_action == "HOLD"
    assert v_stress.final_score <= 0.0
    assert "VETO_BEAR_STRESS_LOW_CONV" in v_stress.triggered_rules
    assert "VETO_EXTREME_STOCK_VOL" in v_stress.triggered_rules
    assert "VETO_NO_PIT_FUND_CAP" in v_stress.triggered_rules

    # Case 2: Overheated chase + negative news in BULL_CALM
    reg_calm = RegimeSignal(as_of="2026-07-01", regime="BULL_CALM", score=0.4, max_equity_exposure=1.0, vni_momentum_20d=0.03, vni_volatility_20d_ann=0.13, rationale="calm")
    row_chase = pd.Series({"rsi_14": 76.0, "_cs_momentum_5d": 1.6, "volatility_20d_ann": 0.22})
    v_chase = veto_agent.evaluate_rule(prelim, row_chase, tech, fund_no, news_neg, reg_calm, bull, bear_hi)
    assert v_chase.severity == "HARD_VETO"
    assert "VETO_CHASE_OVERHEATED" in v_chase.triggered_rules
    assert "VETO_NEGATIVE_NEWS_BUY" in v_chase.triggered_rules
    assert v_chase.final_action == "HOLD"


def test_debate_veto_orchestrator_rule_and_backtest() -> None:
    panel = _make_sample_panel(8)
    dates = sorted(panel["date"].unique())
    rebal = [dates[0], dates[5]]

    orch_veto = DebateVetoOrchestrator(mode="rule", n_rounds=2, enable_veto=True, anonymize_tickers=True)
    orch_noveto = DebateVetoOrchestrator(mode="rule", n_rounds=1, enable_veto=False, anonymize_tickers=True)

    dec_rows = []
    for d in rebal:
        snaps, traces = orch_veto.evaluate_day(panel[panel["date"] == d])
        snaps_nv, traces_nv = orch_noveto.evaluate_day(panel[panel["date"] == d])
        assert len(snaps) == 7
        assert len(traces) == 7
        assert all(len(tr.bull_arguments) == 2 and len(tr.bear_arguments) == 2 for tr in traces)
        assert all(not tr.risk_veto.veto_triggered for tr in traces_nv)
        assert len(snaps_nv) == 7
        for s in snaps:
            dec_rows.append({
                "date": pd.to_datetime(s.as_of).normalize(),
                "ticker": s.ticker,
                "judge_score": s.judge.target_score,
                "max_equity_exposure": s.regime.max_equity_exposure,
            })

    dec_df = pd.DataFrame(dec_rows)
    sig = allocate_weights_with_hysteresis(dec_df, rebal, score_col="judge_score", top_k=3)
    mkt = panel[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    bt_res = run_backtest(mkt, sig, BacktestConfig(allow_unverified_fundamentals=False))
    assert "sharpe_ratio" in bt_res.metrics
    assert bt_res.daily_nav["nav"].iloc[-1] > 0


def test_debate_veto_llm_anonymization_and_hard_veto_enforcement() -> None:
    panel = _make_sample_panel(1).copy()
    # Trigger chase risk + BEAR_STRESS on BANK_1 (ACB)
    panel.loc[panel["ticker"] == "ACB", "rsi_14"] = 78.0
    panel.loc[panel["ticker"] == "ACB", "momentum_5d"] = 0.14
    panel["market_regime"] = "BEAR_STRESS"
    panel["max_equity_exposure"] = 0.25

    aliases = [f"BANK_{i}" for i in range(1, 8)]
    captured_prompts = []

    def _mock_generate_structured(prompt, response_model, system_prompt="", max_retries=2):
        captured_prompts.append(prompt)
        # Ensure ZERO real tickers leak into any LLM prompt
        assert not REAL_TICKER_RE.search(prompt)
        if response_model is CompactDebateSideBatch:
            return CompactDebateSideBatch(
                d=[CompactDebateSideItem(t=a, c=0.72 if a == "BANK_1" else 0.45, th=f"Luận điểm {a} tích cực", pts=["ý 1"]) for a in aliases]
            )
        if response_model is CompactCouncilBatch:
            return CompactCouncilBatch(
                d=[CompactBankDecision(t=a, js=0.19 if a == "BANK_1" else -0.05, a="B" if a == "BANK_1" else "H", c=0.7, r=f"Judge {a} sơ bộ") for a in aliases]
            )
        if response_model is CompactRiskOfficerBatch:
            # Even if LLM Risk Officer says OK, deterministic HARD_VETO must NOT be bypassed
            return CompactRiskOfficerBatch(
                d=[CompactRiskOfficerItem(t=a, v="OK", m=1.0, r=f"Officer {a} OK") for a in aliases]
            )
        raise AssertionError(f"Unexpected model: {response_model}")

    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = _mock_generate_structured

    orch = DebateVetoOrchestrator(
        mode="llm",
        n_rounds=2,
        enable_veto=True,
        llm_risk_officer=True,
        llm_client=mock_client,
        anonymize_tickers=True,
    )
    snaps, traces = orch.evaluate_day(panel)
    # 6 LLM calls: Bull R1, Bear R1, Bull R2, Bear R2, Judge, Risk Officer
    assert mock_client.generate_structured.call_count == 6
    assert len(captured_prompts) == 6
    assert len(snaps) == 7

    acb_trace = next(tr for tr in traces if tr.ticker == "ACB")
    assert acb_trace.preliminary_judge.action == "BUY"
    assert acb_trace.risk_veto.severity == "HARD_VETO"
    assert acb_trace.risk_veto.final_action == "HOLD"
    assert acb_trace.final_snapshot.judge.action == "HOLD"

    # Zero real ticker leaks across traces
    for tr in traces:
        assert not REAL_TICKER_RE.search(tr.preliminary_judge.rationale)
        for arg in tr.bull_arguments + tr.bear_arguments:
            assert not REAL_TICKER_RE.search(arg.thesis)


def test_web_advisor_attaches_debate_veto() -> None:
    svc = InvestmentAdvisorService()
    state = svc.get_dashboard_state(capital_vnd=500_000_000, risk_profile="balanced")
    assert len(state["banks"]) == 7
    for b in state["banks"]:
        dv = b.get("debate_veto")
        assert isinstance(dv, dict)
        assert dv["n_rounds"] == 2
        assert 0.0 <= dv["bull_conviction"] <= 1.0
        assert 0.0 <= dv["bear_conviction"] <= 1.0
        assert dv["veto_severity"] in {"NONE", "SOFT_HAIRCUT", "HARD_VETO"}
        assert isinstance(dv["bull_thesis"], str) and len(dv["bull_thesis"]) > 5
        assert isinstance(dv["bear_thesis"], str) and len(dv["bear_thesis"]) > 5
        assert "raw_action" in b
        if dv["veto_triggered"] and dv["veto_severity"] == "HARD_VETO":
            assert b["action"] != "BUY"
            assert b["actual_weight_pct"] == pytest.approx(0.0)


def test_confidence_percentage_scaling_and_consistency_guard() -> None:
    from src.agents.schemas import MultiAgentSnapshot
    from src.agents.specialists import FundamentalAgent, NewsSentimentAgent

    # Percentage-scale confidence rescaling
    arg_pct = DebateArgument(side="BULL", round_num=1, ticker="VCB", conviction=78.0, thesis="ok")
    assert arg_pct.conviction == pytest.approx(0.78)
    arg_over = DebateArgument(side="BEAR", round_num=1, ticker="VCB", conviction=120.0, thesis="over")
    assert arg_over.conviction == pytest.approx(1.0)
    tech_pct = TechnicalSignal(ticker="VCB", as_of="2026-07-01", signal="BULLISH", score=0.4, confidence=82.0, rationale="ok")
    assert tech_pct.confidence == pytest.approx(0.82)

    # MultiAgentSnapshot consistency guard: auto dissent_summary + warning on contradictory "đồng thuận"
    fund_bear = FundamentalSignal(ticker="VCB", as_of="2026-07-01", pit_status="VERIFIED_PIT", signal="BEARISH", score=-0.4, confidence=0.7, rationale="bad")
    news_neu = NewsSentimentSignal(ticker="VCB", as_of="2026-07-01", n_articles=1, sentiment="NEUTRAL", score=0.0, confidence=0.5, rationale="neu")
    reg = RegimeSignal(as_of="2026-07-01", regime="SIDEWAYS", score=0.0, max_equity_exposure=0.6, vni_momentum_20d=0.0, vni_volatility_20d_ann=0.16, rationale="sw")
    judge_bad = JudgeDecision(ticker="VCB", as_of="2026-07-01", action="BUY", conviction=0.6, target_score=-0.12, rationale="Các chuyên gia đồng thuận mua mạnh.")
    snap = MultiAgentSnapshot(
        ticker="VCB",
        as_of="2026-07-01",
        technical=tech_pct,
        fundamental=fund_bear,
        news=news_neu,
        regime=reg,
        judge=judge_bad,
        dissent_summary="Đồng thuận tích cực",
    )
    assert "Bất đồng chuyên gia:" in snap.dissent_summary
    assert any("consensus" in w.lower() for w in snap.consistency_warnings)
    assert any("sign mismatch" in w.lower() for w in snap.consistency_warnings)

    # DebateVetoTrace rejects HARD_VETO leaving final_action as BUY
    invalid_veto = RiskVetoDecision(
        ticker="VCB",
        as_of="2026-07-01",
        approved=False,
        veto_triggered=True,
        severity="HARD_VETO",
        original_action="BUY",
        final_action="BUY",
        original_score=0.2,
        final_score=0.0,
        exposure_multiplier=0.0,
        triggered_rules=["RULE_TEST"],
        rationale="test",
    )
    with pytest.raises(ValueError, match="HARD_VETO cannot leave final_action as BUY"):
        DebateVetoTrace(
            ticker="VCB",
            as_of="2026-07-01",
            n_rounds=1,
            bull_arguments=[arg_pct],
            bear_arguments=[arg_over],
            debate_spread=-0.22,
            debate_disagreement=0.55,
            preliminary_judge=judge_bad,
            risk_veto=invalid_veto,
            final_snapshot=snap,
        )

    # FundamentalAgent uses full banking ratios (ROA, CIR, CreditYoY)
    f_df = pd.DataFrame([{
        "ticker": "VCB",
        "fiscal_period": "2026-Q2",
        "available_date": "2026-07-25",
        "pit_eligible": True,
        "roe_ttm": 0.19,
        "roa_ttm": 0.021,
        "nim_ttm": 0.036,
        "cir_proxy": 0.31,
        "ldr_proxy": 0.79,
        "provision_to_loans": 0.008,
        "profit_growth_yoy": 0.18,
        "credit_growth_yoy": 0.16,
    }])
    f_sig = FundamentalAgent(mode="rule").evaluate("VCB", "2026-07-30", f_df)
    assert any(m.startswith("ROA=") for m in f_sig.key_metrics)
    assert any(m.startswith("CIR=") for m in f_sig.key_metrics)
    assert any(m.startswith("CreditYoY=") for m in f_sig.key_metrics)
    assert f_sig.score > 0.3

    # NewsSentimentAgent bridges RULE_VN_LEXICON + normalized corporate event_type into event_study_priors
    n_df = pd.DataFrame([{
        "ticker": "MBB",
        "effective_date": "2026-07-28",
        "extraction_status": "RULE_VN_LEXICON",
        "materiality": "high",
        "event_type": "cash_dividend",
        "sentiment": "positive",
        "sentiment_score": 0.25,
        "title": "MBB chốt quyền trả cổ tức tiền mặt",
    }])
    n_sig = NewsSentimentAgent(mode="rule", event_study_priors={"dividend_capital": 0.015}).evaluate("MBB", "2026-07-30", n_df)
    assert "(EventStudy prior active)" in n_sig.rationale
    assert n_sig.score > 0.0
