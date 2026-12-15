"""Unit tests for BM02 alignment closures (Event Study prior wiring, 3-class metrics, HTML replay)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agents.specialists import NewsSentimentAgent
from src.experiments.watch_ai_trading import build_live_trading_replay_html
from src.reporting.bm02_alignment import compute_3class_classification_metrics


def test_news_agent_event_study_prior_wiring():
    news_df = pd.DataFrame([
        {
            "ticker": "VCB",
            "effective_date": "2026-03-02",
            "extraction_status": "LLM_EXTRACTED",
            "materiality": "high",
            "event_type": "earnings",
            "sentiment": "neutral",
            "sentiment_score": 0.0,
            "summary_en": "Q4 bank earnings announced.",
        }
    ])

    agent_plain = NewsSentimentAgent(mode="rule", event_study_priors=None)
    agent_ev = NewsSentimentAgent(mode="rule", event_study_priors={"earnings": -0.02})

    sig_plain = agent_plain.evaluate("VCB", "2026-03-04", news_df=news_df)
    sig_ev = agent_ev.evaluate("VCB", "2026-03-04", news_df=news_df)

    assert sig_plain.score == 0.0
    assert sig_ev.score < 0.0
    assert "(EventStudy prior active)" in sig_ev.rationale


def test_compute_3class_classification_metrics(tmp_path: Path):
    oos_df = pd.DataFrame([
        {"date": "2026-02-02", "ticker": "ACB", "fwd_ret_exec_5d": 0.03, "pred_ML_Logistic": 0.06, "pred_ML_Ridge": 0.01},
        {"date": "2026-02-02", "ticker": "BID", "fwd_ret_exec_5d": 0.002, "pred_ML_Logistic": 0.01, "pred_ML_Ridge": 0.001},
        {"date": "2026-02-02", "ticker": "VCB", "fwd_ret_exec_5d": -0.025, "pred_ML_Logistic": -0.05, "pred_ML_Ridge": -0.01},
    ])
    df = compute_3class_classification_metrics(oos_df, tables_dir=tmp_path)
    assert not df.empty
    assert (df["accuracy_3class"] == 1.0).all()
    assert (df["macro_f1"] == 1.0).all()
    assert (tmp_path / "bm02_3class_classification_metrics.csv").is_file()


def test_build_live_trading_replay_html_valid(tmp_path: Path):
    out_html = tmp_path / "replay.html"
    p = build_live_trading_replay_html(out_path=out_html)
    assert p.is_file()
    txt = p.read_text(encoding="utf-8")
    assert "HOSE AI Multi-Agent Trading Room" in txt
    assert "const DATA =" in txt
    assert len(txt) > 5_000
