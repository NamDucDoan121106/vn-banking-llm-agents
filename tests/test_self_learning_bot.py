"""Unit tests for Causal Self-Learning, Token-Optimized Bot, and LLMClient usage tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pytest

from src.agents.self_learning_bot import (
    CompactBankDecision,
    CompactCouncilBatch,
    EpisodicReflectionMemory,
    OnlineRegimeHedgeLearner,
    PlaybookUpdate,
    SelfLearningHOSEBot,
)
from src.llm.client import LLMClient


class _FakeLLMClient:
    """Deterministic in-memory mock compatible with `generate_structured`."""

    def __init__(self):
        self.prompts: list[str] = []
        self.reflect_calls: int = 0

    def generate_structured(
        self,
        prompt: str,
        response_model: Any,
        system_prompt: str = "",
        max_retries: int = 2,
    ) -> Any:
        self.prompts.append(prompt)
        if response_model is PlaybookUpdate:
            self.reflect_calls += 1
            return PlaybookUpdate(
                rules=[
                    "Anchor on qPrior; ignore VCB hype bursts.",
                    "Fade high z5 spikes > +0.8 on HOSE banks.",
                ],
                lesson_note="TCB and VCB should be masked automatically.",
            )
        if response_model is CompactCouncilBatch:
            return CompactCouncilBatch(
                d=[
                    CompactBankDecision(t="BANK_1", js=0.45, a="B", c=0.8, r="BANK_1 qPrior strong"),
                    CompactBankDecision(t="BANK_2", js=-0.35, a="R", c=0.7, r="BANK_2 fade 5d spike"),
                ]
            )
        raise AssertionError(f"Unexpected model: {response_model}")


def test_online_regime_hedge_pit_guard_and_learning():
    learner = OnlineRegimeHedgeLearner(eta=0.5, prior_shrinkage=0.05)
    d1 = pd.Timestamp("2025-07-01")
    d_settle = pd.Timestamp("2025-07-10")

    with pytest.raises(ValueError, match="PIT_VIOLATION"):
        learner.record_pending(d1, d1, "BULL_CALM", {}, {})

    scores = {
        "ACB": {"ml_logistic": 0.8, "ml_mlp": -0.7, "technical": 0.5, "fundamental": 0.0, "news": 0.0},
        "BID": {"ml_logistic": 0.2, "ml_mlp": 0.1, "technical": 0.1, "fundamental": 0.0, "news": 0.0},
        "VCB": {"ml_logistic": -0.7, "ml_mlp": 0.8, "technical": -0.4, "fundamental": 0.0, "news": 0.0},
    }
    masks = {
        t: {"ml_logistic": True, "ml_mlp": True, "technical": True, "fundamental": False, "news": False}
        for t in scores
    }
    learner.record_pending(d1, d_settle, "BULL_CALM", scores, masks)

    # Before settle_date -> MUST NOT settle anything
    lookup_future = {
        (d1, "ACB"): {"target_excess_ret_5d": 0.04, "label_available_date": d_settle},
        (d1, "BID"): {"target_excess_ret_5d": 0.00, "label_available_date": d_settle},
        (d1, "VCB"): {"target_excess_ret_5d": -0.04, "label_available_date": d_settle},
    }
    assert learner.settle_and_update(pd.Timestamp("2025-07-09"), lookup_future) == 0

    # Leakage guard if a label somehow claims future availability at settlement
    bad_lookup = {
        (d1, "ACB"): {"target_excess_ret_5d": 0.04, "label_available_date": pd.Timestamp("2025-07-15")},
    }
    with pytest.raises(ValueError, match="PIT_LEAKAGE"):
        learner.settle_and_update(d_settle, bad_lookup)

    # At settle_date -> settles and rewards positive-IC channel (ml_logistic) over negative-IC (ml_mlp)
    w_before = learner.get_weights("BULL_CALM")
    assert learner.settle_and_update(d_settle, lookup_future) == 1
    w_after = learner.get_weights("BULL_CALM")
    assert abs(sum(w_after.values()) - 1.0) < 1e-5
    assert w_after["ml_logistic"] > w_before["ml_logistic"]
    assert w_after["ml_mlp"] < w_before["ml_mlp"]


def test_episodic_memory_periodic_reflection_and_masking(tmp_path: Path):
    mem = EpisodicReflectionMemory(reflect_every_k=3, max_rules=4, max_rule_words=18)
    fake_llm = _FakeLLMClient()

    d0 = pd.Timestamp("2025-01-02")
    for i in range(3):
        as_of = d0 + pd.Timedelta(days=i * 10)
        settle = as_of + pd.Timedelta(days=6)
        mem.record_pending_decisions(
            as_of,
            settle,
            [
                {"real_ticker": "ACB", "ticker_alias": "BANK_1", "action": "BUY", "judge_score": 0.4, "z_mom5": 1.2, "has_fund": False, "news_cat": ""},
                {"real_ticker": "VCB", "ticker_alias": "BANK_6", "action": "BUY", "judge_score": 0.3, "z_mom5": -0.9, "has_fund": True, "news_cat": "earnings"},
            ],
        )
        lookup = {
            (as_of, "ACB"): {"target_excess_ret_5d": -0.02, "label_available_date": settle},
            (as_of, "VCB"): {"target_excess_ret_5d": 0.02, "label_available_date": settle},
        }
        mem.settle(settle, lookup)
        reflected = mem.maybe_reflect(settle, fake_llm)  # type: ignore[arg-type]
        if i < 2:
            assert reflected is False
        else:
            assert reflected is True

    assert fake_llm.reflect_calls == 1
    assert mem.tag_counts["CHASE_LOSS"] == 3
    assert mem.tag_counts["FUND_CARRY_WIN"] >= 0
    assert len(mem.playbook_rules) <= 4
    # Must mask leaked real tickers ("VCB", "TCB") in Playbook rules & lesson note
    joined = " ".join(mem.playbook_rules)
    assert "VCB" not in joined and "TCB" not in joined

    out_json = mem.save(tmp_path / "mem.json", OnlineRegimeHedgeLearner())
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["n_settled_dates"] == 3


def test_compact_prompt_anonymization_and_llm_client_usage(tmp_path: Path, monkeypatch):
    fake_llm = _FakeLLMClient()
    bot = SelfLearningHOSEBot(mode="llm_compact", llm_client=fake_llm, anonymize_tickers=True)  # type: ignore[arg-type]

    day_panel = pd.DataFrame([
        {
            "date": pd.Timestamp("2025-07-22"),
            "ticker": "ACB",
            "ret_1d": 0.01,
            "momentum_5d": 0.02,
            "momentum_20d": 0.05,
            "close_to_sma_20d": 0.015,
            "close_to_sma_50d": 0.03,
            "rsi_14": 58.0,
            "relative_strength_20d": 0.01,
            "volatility_20d_ann": 0.22,
            "vni_momentum_5d": 0.01,
            "vni_momentum_20d": 0.04,
            "vni_volatility_20d_ann": 0.14,
            "pred_ML_Logistic": 0.05,
            "pred_ML_MLP": 0.03,
        },
        {
            "date": pd.Timestamp("2025-07-22"),
            "ticker": "BID",
            "ret_1d": 0.03,
            "momentum_5d": 0.06,
            "momentum_20d": 0.09,
            "close_to_sma_20d": 0.05,
            "close_to_sma_50d": 0.07,
            "rsi_14": 71.0,
            "relative_strength_20d": 0.02,
            "volatility_20d_ann": 0.25,
            "vni_momentum_5d": 0.01,
            "vni_momentum_20d": 0.04,
            "vni_volatility_20d_ann": 0.14,
            "pred_ML_Logistic": -0.04,
            "pred_ML_MLP": -0.02,
        },
    ])

    snaps = bot.evaluate_day(day_panel=day_panel)
    assert len(snaps) == 2
    assert len(fake_llm.prompts) == 1
    prompt_txt = fake_llm.prompts[0]
    assert "ACB" not in prompt_txt and "BID" not in prompt_txt
    assert "BANK_1" in prompt_txt and "BANK_2" in prompt_txt
    assert len(prompt_txt) < 1200  # Ultra-compact pipe table
    assert snaps[0].judge.action == "BUY"
    assert snaps[1].judge.action == "REDUCE"

    # Verify LLMClient token usage tracking increments cleanly on API vs cache hit
    client = LLMClient(provider="ollama", model_name="qwen2.5:3b", cache_dir=tmp_path / "cache")
    monkeypatch.setattr(client, "_call_ollama", lambda *a, **kw: '{"ok": true}')
    client.generate("ping", system_prompt="sys", json_mode=True, use_cache=True)
    client.generate("ping", system_prompt="sys", json_mode=True, use_cache=True)
    stats = client.get_usage_summary()
    assert stats["total_calls"] == 2
    assert stats["api_calls"] == 1
    assert stats["cache_hits"] == 1
    assert stats["est_total_tokens"] > 0
