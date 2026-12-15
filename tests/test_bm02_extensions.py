"""Unit tests for BM02 research extensions (component ablation, news event study, LLM audit, final report)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agents.schemas import FundamentalSignal, NewsSentimentSignal, TechnicalSignal
from src.eventstudy.car import run_structured_news_event_study_pipeline
from src.experiments.agent_ablation import compute_ablated_judge_score
from src.reporting.build_final_report import build_final_bm02_report
from src.reporting.llm_audit import audit_jsonl_traces, audit_local_notebook_reports


def test_compute_ablated_judge_score_zeroes_disabled_agents():
    tech = TechnicalSignal(
        ticker="ACB", as_of="2025-07-22", signal="BULLISH", score=0.60, confidence=0.80,
        key_drivers=["RSI ok"], rationale="ok"
    )
    fund = FundamentalSignal(
        ticker="ACB", as_of="2025-07-22", pit_status="VERIFIED_PIT", signal="BULLISH",
        score=0.50, confidence=0.90, key_metrics=["ROE: 20%"], rationale="ok"
    )
    news = NewsSentimentSignal(
        ticker="ACB", as_of="2025-07-22", n_articles=2, sentiment="POSITIVE",
        score=0.80, confidence=0.80, key_events=["Dividend"], rationale="ok"
    )
    ml_prior = -0.05

    full_score = compute_ablated_judge_score(tech, fund, news, ml_prior, disabled_components=set())
    no_tech = compute_ablated_judge_score(tech, fund, news, ml_prior, disabled_components={"technical"})
    no_fund = compute_ablated_judge_score(tech, fund, news, ml_prior, disabled_components={"fundamental"})
    no_news = compute_ablated_judge_score(tech, fund, news, ml_prior, disabled_components={"news"})
    no_ml = compute_ablated_judge_score(tech, fund, news, ml_prior, disabled_components={"ml_prior"})

    # Removing positive contributors lowers score; removing negative ML prior raises score
    assert no_tech < full_score
    assert no_fund < full_score
    assert no_news < full_score
    assert no_ml > full_score

    # Disabling everything returns exact 0.0
    assert compute_ablated_judge_score(
        tech, fund, news, ml_prior, disabled_components={"technical", "fundamental", "news", "ml_prior"}
    ) == 0.0


def test_run_structured_news_event_study_pipeline_dedup_and_outputs(tmp_path: Path):
    dates = pd.bdate_range("2025-01-01", periods=160)
    rng = np.random.default_rng(42)
    vni = 1200.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.008, size=len(dates)))
    mkt_rows = []
    for t in ("ACB", "VCB"):
        px = 25.0 * np.cumprod(1.0 + rng.normal(0.0007, 0.012, size=len(dates)))
        for d, c, v in zip(dates, px, vni):
            mkt_rows.append({"date": d, "ticker": t, "Open": c, "Close": c, "Volume": 1e6, "VNI_Close": v})
    mkt_df = pd.DataFrame(mkt_rows)
    mkt_path = tmp_path / "market.parquet"
    mkt_df.to_parquet(mkt_path, index=False)

    ev_date = dates[140].strftime("%Y-%m-%d")
    news_df = pd.DataFrame([
        # Duplicate same ticker + date + event_type -> must deduplicate to 1 event
        {"ticker": "ACB", "effective_date": ev_date, "extraction_status": "LLM_EXTRACTED", "materiality": "high", "event_type": "earnings", "sentiment": "positive"},
        {"ticker": "ACB", "effective_date": ev_date, "extraction_status": "LLM_EXTRACTED", "materiality": "high", "event_type": "earnings", "sentiment": "positive"},
        # Routine admin or low materiality -> must be filtered out
        {"ticker": "ACB", "effective_date": ev_date, "extraction_status": "LLM_EXTRACTED", "materiality": "high", "event_type": "routine_admin", "sentiment": "neutral"},
        {"ticker": "VCB", "effective_date": ev_date, "extraction_status": "LLM_EXTRACTED", "materiality": "low", "event_type": "dividend_capital", "sentiment": "neutral"},
        {"ticker": "VCB", "effective_date": dates[145].strftime("%Y-%m-%d"), "extraction_status": "LLM_EXTRACTED", "materiality": "high", "event_type": "dividend_capital", "sentiment": "positive"},
    ])
    news_path = tmp_path / "news_struct.parquet"
    news_df.to_parquet(news_path, index=False)

    t_dir = tmp_path / "tables"
    f_dir = tmp_path / "figures"
    ev_out, sum_out = run_structured_news_event_study_pipeline(
        news_path=news_path,
        market_path=mkt_path,
        tables_dir=t_dir,
        figures_dir=f_dir,
    )

    assert len(ev_out) == 2
    assert set(ev_out["event_type"]) == {"earnings", "dividend_capital"}
    assert (t_dir / "event_study_structured_news_events.csv").is_file()
    assert (t_dir / "event_study_structured_news_summary.csv").is_file()
    assert (f_dir / "event_study_car.png").is_file()
    assert "ALL_HIGH_MATERIALITY" in set(sum_out["event_type"])


def test_llm_audit_detects_leak_fallback_and_no_news_hallucination(tmp_path: Path):
    trace_p = tmp_path / "traces.jsonl"
    good_snap = {
        "ticker": "ACB",
        "as_of": "2025-07-22",
        "technical": {"score": 0.4, "confidence": 0.8, "rationale": "BANK_1 tích lũy tốt."},
        "fundamental": {"pit_status": "NO_VERIFIED_FUNDAMENTAL", "score": 0.0, "rationale": "Chưa có BCTC."},
        "news": {"sentiment": "NO_NEWS", "score": 0.0, "key_events": [], "rationale": "Không có tin."},
        "judge": {"action": "BUY", "conviction": 0.7, "target_score": 0.35, "rationale": "BANK_1 có điểm số tích cực."},
    }
    bad_snap = {
        "ticker": "VCB",
        "as_of": "2025-07-22",
        "technical": {"score": 0.1, "confidence": 0.5, "rationale": "Kỹ thuật fallback."},
        "fundamental": {"pit_status": "NO_VERIFIED_FUNDAMENTAL", "score": 0.2, "rationale": "VCB tăng trưởng tốt."},
        "news": {"sentiment": "NO_NEWS", "score": 0.5, "key_events": ["Fake"], "rationale": "Tin đồn VCB."},
        "judge": {"action": "BUY", "conviction": 0.4, "target_score": -0.2, "rationale": "Tổng hợp VCB fallback."},
    }
    trace_p.write_text(json.dumps(good_snap) + "\n" + json.dumps(bad_snap) + "\n", encoding="utf-8")

    res = audit_jsonl_traces(trace_p, "TestVar", "gemini-test", anonymized=True, has_pit_fundamentals=False)
    assert res is not None
    assert res["n_snapshots"] == 2
    assert res["n_rule_fallbacks"] == 1
    assert res["n_real_ticker_leaks"] == 1
    assert res["n_no_news_hallucinations"] == 1
    assert res["n_no_fund_hallucinations"] == 1
    assert res["action_score_consistency_pct"] == 50.0

    rep_p = tmp_path / "live_reports.json"
    rep_p.write_text(
        json.dumps({"MBB": {"llm_valid": True, "evidence": ["RSI14 is 42.1, overbought range"]}}),
        encoding="utf-8",
    )
    local_res = audit_local_notebook_reports(rep_p)
    assert local_res is not None
    assert local_res["n_no_news_hallucinations"] == 1


def test_build_final_bm02_report_creates_markdown(tmp_path: Path):
    t_dir = tmp_path / "tables"
    q_dir = tmp_path / "quality"
    r_dir = tmp_path / "research"
    f_dir = tmp_path / "figures"
    for d in (t_dir, q_dir, r_dir, f_dir):
        d.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{"strategy": "M5", "total_return": 0.5, "cagr": 0.1, "sharpe_ratio": 0.4, "max_drawdown": -0.3}]).to_csv(
        t_dir / "multi_agent_ablation_metrics.csv", index=False
    )
    pd.DataFrame([{"variant": "M5_llm_v2", "model": "gemini", "anonymized": True, "n_snapshots": 420, "schema_compliance_pct": 100.0}]).to_csv(
        t_dir / "llm_limitations_audit.csv", index=False
    )

    out_md = build_final_bm02_report(tables_dir=t_dir, quality_dir=q_dir, research_dir=r_dir, figures_dir=f_dir)
    assert out_md.is_file()
    txt = out_md.read_text(encoding="utf-8")
    assert "BÁO CÁO TỔNG HỢP KẾT QUẢ NGHIÊN CỨU KHOA HỌC (ĐỀ CƯƠNG BM02)" in txt
    assert "7.1. Kiểm định Định lượng Hallucination" in txt
