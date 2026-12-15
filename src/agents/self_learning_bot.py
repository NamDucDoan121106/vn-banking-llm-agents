"""Causal Self-Learning & Ultra-Token-Optimized Multi-Agent HOSE Bot (M6).

Combines three causal, leak-free self-learning & token-efficiency layers:
1. `OnlineRegimeHedgeLearner` (0 LLM tokens):
   Regime-aware multiplicative-weights meta-learner over 5 signal channels
   (`ml_logistic`, `ml_mlp`, `technical`, `fundamental`, `news`). Strictly waits
   until `settle_date <= current_as_of` before updating trust weights from
   realized 5-session cross-sectional RankIC.
2. `EpisodicReflectionMemory` (0-token tagging + K=10 periodic Playbook updates):
   Deterministically tags settled trades (`CHASE_LOSS`, `PULLBACK_WIN`,
   `EARNINGS_SELL_NEWS`, `FUND_CARRY_WIN`, `MISS_HIGH_CONV`) and distills lessons
   into a hard-bounded 4-rule Playbook (<= 90 tokens) every `reflect_every_k=10`
   settled rebalance dates.
3. `SelfLearningHOSEBot`:
   Uses a single-pass anonymized pipe-delimited table prompt (`BANK_1..BANK_7`)
   plus `CompactCouncilBatch` short-key JSON output (~700-950 total tokens/date
   vs ~4,500+ in multi-call JSON pipelines).
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import re
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from scipy.stats import spearmanr

from src.agents.orchestrator import ANONYMIZATION_MAP
from src.agents.schemas import (
    FundamentalSignal,
    JudgeDecision,
    MultiAgentSnapshot,
    NewsSentimentSignal,
    RegimeSignal,
    TechnicalSignal,
)
from src.agents.specialists import (
    FundamentalAgent,
    NewsSentimentAgent,
    RegimeAgent,
    TechnicalAgent,
)
from src.llm.client import LLMClient
from src.utils.logger import setup_logger

logger = setup_logger("self_learning_bot")

REGIMES: Tuple[str, ...] = ("BULL_CALM", "BULL_VOLATILE", "SIDEWAYS", "BEAR_STRESS")
CHANNELS: Tuple[str, ...] = ("ml_logistic", "ml_mlp", "technical", "fundamental", "news")
CHANNEL_SHORT: Dict[str, str] = {
    "ml_logistic": "L",
    "ml_mlp": "N",
    "technical": "T",
    "fundamental": "F",
    "news": "W",
}
DEFAULT_CHANNEL_PRIOR: Dict[str, float] = {
    "ml_logistic": 0.42,
    "ml_mlp": 0.24,
    "technical": 0.16,
    "fundamental": 0.12,
    "news": 0.06,
}

REAL_TICKER_RE = re.compile(r"\b(ACB|BID|CTG|MBB|TCB|VCB|VPB)\b")

STARTER_PLAYBOOK_RULES: List[str] = [
    "Anchor ~75% on qPrior (causal ML + Hedge weights); limit discretionary shift to +-0.25.",
    "Fade 5d spike chasers (z5>+0.8 or RSI>68); HOSE banks mean-revert over 5 sessions.",
    "Use fnd when VERIFIED_PIT, otherwise ignore it; never infer missing fundamentals.",
    "Do not double-penalize market regime or chase earnings-pop news bursts.",
]


def _mask_real_tickers(text: str, alias_map: Optional[Dict[str, str]] = None) -> str:
    mp = alias_map or ANONYMIZATION_MAP

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(1)
        return mp.get(tok, "BANK_X")

    return REAL_TICKER_RE.sub(_sub, str(text or ""))


def _truncate_words(text: str, max_words: int = 18) -> str:
    words = str(text or "").strip().split()
    return " ".join(words[:max_words])


class CompactBankDecision(BaseModel):
    """Ultra-compact per-bank council output using 1-2 char keys to save output tokens."""

    t: str = Field(..., description="Exact anonymized bank ID (e.g. BANK_1)")
    js: float = Field(..., ge=-1.0, le=1.0, description="Cross-sectional score in [-1, 1]")
    a: Literal["B", "H", "R"] = Field(..., description="B=BUY, H=HOLD, R=REDUCE")
    c: float = Field(..., ge=0.0, le=1.0, description="Conviction in [0, 1]")
    r: str = Field(..., description="Concise <=12 word rationale")

    @field_validator("js", mode="before")
    @classmethod
    def _clamp_js(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.0
        return float(np.clip(f, -1.0, 1.0)) if np.isfinite(f) else 0.0

    @field_validator("c", mode="before")
    @classmethod
    def _clamp_c(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        return float(np.clip(f, 0.0, 1.0)) if np.isfinite(f) else 0.5

    @field_validator("a", mode="before")
    @classmethod
    def _norm_action(cls, v: Any) -> str:
        s = str(v or "H").strip().upper()
        if s in {"B", "BUY"}:
            return "B"
        if s in {"R", "REDUCE", "SELL"}:
            return "R"
        return "H"


class CompactCouncilBatch(BaseModel):
    """Single-pass batch decisions for all 7 HOSE banks."""

    d: List[CompactBankDecision]


class PlaybookUpdate(BaseModel):
    """Periodic reflection update returning max 4 concise rules."""

    rules: List[str] = Field(..., min_length=1, max_length=4)
    lesson_note: str = Field(..., description="Single sentence summary of settled window")


class OnlineRegimeHedgeLearner:
    """Zero-token causal Hedge meta-learner over specialist + ML channels per regime."""

    def __init__(
        self,
        eta: float = 0.35,
        prior_shrinkage: float = 0.15,
        min_weight: float = 0.03,
        max_weight: float = 0.60,
        ic_window: int = 12,
    ):
        self.eta = float(eta)
        self.prior_shrinkage = float(prior_shrinkage)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.ic_window = int(ic_window)

        self.weights_by_regime: Dict[str, Dict[str, float]] = {
            reg: dict(DEFAULT_CHANNEL_PRIOR) for reg in REGIMES
        }
        self.rolling_ic: Dict[str, Deque[float]] = {
            ch: deque(maxlen=self.ic_window) for ch in CHANNELS
        }
        self.pending: List[Dict[str, Any]] = []
        self.weight_history: List[Dict[str, Any]] = []
        self.n_settled_dates: int = 0

    def get_weights(self, regime: str) -> Dict[str, float]:
        if regime not in self.weights_by_regime:
            self.weights_by_regime[regime] = dict(DEFAULT_CHANNEL_PRIOR)
        return dict(self.weights_by_regime[regime])

    def predict_blended_score(
        self,
        regime: str,
        channel_scores: Dict[str, float],
        active_mask: Optional[Dict[str, bool]] = None,
    ) -> float:
        """Compute active-channel normalized meta-score in [-1, +1]."""
        w_map = self.get_weights(regime)
        mask = active_mask or {k: True for k in CHANNELS}
        num = 0.0
        den = 0.0
        for ch in CHANNELS:
            if not mask.get(ch, False):
                continue
            val = channel_scores.get(ch)
            if val is None or not np.isfinite(val):
                continue
            w = float(w_map.get(ch, 0.0))
            num += w * float(val)
            den += w
        if den <= 1e-12:
            return 0.0
        return float(np.clip(num / den, -1.0, 1.0))

    def record_pending(
        self,
        as_of: pd.Timestamp | str,
        settle_date: pd.Timestamp | str,
        regime: str,
        channel_scores_by_ticker: Dict[str, Dict[str, float]],
        active_masks_by_ticker: Dict[str, Dict[str, bool]],
    ) -> None:
        """Queue today's channel scores; NEVER eligible to learn until `settle_date <= current_as_of`."""
        as_ts = pd.to_datetime(as_of).normalize()
        settle_ts = pd.to_datetime(settle_date).normalize()
        if settle_ts <= as_ts:
            raise ValueError(
                f"PIT_VIOLATION: settle_date ({settle_ts.date()}) must be strictly after as_of ({as_ts.date()})"
            )
        self.pending.append({
            "as_of": as_ts,
            "settle_date": settle_ts,
            "regime": str(regime),
            "scores": {t: dict(v) for t, v in channel_scores_by_ticker.items()},
            "masks": {t: dict(v) for t, v in active_masks_by_ticker.items()},
        })

    def settle_and_update(
        self,
        current_as_of: pd.Timestamp | str,
        realized_fwd_lookup: Dict[Tuple[pd.Timestamp, str], Any],
    ) -> int:
        """Settle ONLY matured records whose `settle_date <= current_as_of` and update regime weights."""
        cur_ts = pd.to_datetime(current_as_of).normalize()
        remaining: List[Dict[str, Any]] = []
        settled_now = 0

        for rec in self.pending:
            settle_ts = pd.to_datetime(rec["settle_date"]).normalize()
            if settle_ts > cur_ts:
                remaining.append(rec)
                continue

            as_ts = rec["as_of"]
            tickers = sorted(rec["scores"].keys())
            y_map: Dict[str, float] = {}
            for t in tickers:
                entry = realized_fwd_lookup.get((as_ts, t))
                if entry is None:
                    continue
                if isinstance(entry, dict):
                    avail = entry.get("label_available_date")
                    if avail is not None and pd.to_datetime(avail).normalize() > cur_ts:
                        raise ValueError(
                            f"PIT_LEAKAGE: Attempted to use label available on {avail} while evaluating {cur_ts.date()}"
                        )
                    val = entry.get("target_excess_ret_5d")
                else:
                    val = entry
                if val is not None and np.isfinite(val):
                    y_map[t] = float(val)

            if len(y_map) < 2:
                self.n_settled_dates += 1
                settled_now += 1
                continue

            reg = rec["regime"]
            w_cur = self.get_weights(reg)
            w_raw: Dict[str, float] = {}
            y_vec = np.asarray([y_map[t] for t in y_map], dtype=float)
            valid_t = list(y_map.keys())

            for ch in CHANNELS:
                active_t = [t for t in valid_t if rec["masks"].get(t, {}).get(ch, False)]
                if len(active_t) >= 2:
                    x_arr = np.asarray([rec["scores"][t][ch] for t in active_t], dtype=float)
                    y_arr = np.asarray([y_map[t] for t in active_t], dtype=float)
                    if np.std(x_arr) > 1e-12 and np.std(y_arr) > 1e-12:
                        if len(active_t) >= 3:
                            corr = float(spearmanr(x_arr, y_arr).correlation)
                        else:
                            corr = float(np.sign(np.dot(x_arr - x_arr.mean(), y_arr - y_arr.mean())) * 0.5)
                    else:
                        corr = 0.0
                    if not np.isfinite(corr):
                        corr = 0.0
                    self.rolling_ic[ch].append(corr)
                    mult = math.exp(self.eta * float(np.clip(corr, -0.6, 0.6)))
                else:
                    mult = 1.0
                w_raw[ch] = float(w_cur[ch]) * mult

            raw_sum = sum(w_raw.values()) or 1.0
            normed = {ch: w_raw[ch] / raw_sum for ch in CHANNELS}
            # Shrink mildly toward prior, clip [min_weight, max_weight], renormalize
            shrunk = {
                ch: float(
                    np.clip(
                        (1.0 - self.prior_shrinkage) * normed[ch] + self.prior_shrinkage * DEFAULT_CHANNEL_PRIOR[ch],
                        self.min_weight,
                        self.max_weight,
                    )
                )
                for ch in CHANNELS
            }
            tot = sum(shrunk.values())
            updated = {ch: round(shrunk[ch] / tot, 6) for ch in CHANNELS}
            self.weights_by_regime[reg] = updated

            self.weight_history.append({
                "settled_on": cur_ts.strftime("%Y-%m-%d"),
                "decision_date": as_ts.strftime("%Y-%m-%d"),
                "regime": reg,
                **{f"w_{ch}": updated[ch] for ch in CHANNELS},
            })
            self.n_settled_dates += 1
            settled_now += 1

        self.pending = remaining
        return settled_now

    def format_compact_trust_line(self, regime: str) -> str:
        w = self.get_weights(regime)
        parts = [f"{CHANNEL_SHORT[ch]}={w[ch]:.2f}" for ch in CHANNELS]
        return f"TRUST[{regime}]:" + "|".join(parts)


class EpisodicReflectionMemory:
    """PIT-safe settled trade memory + periodic token-budgeted Playbook reflection."""

    def __init__(
        self,
        reflect_every_k: int = 10,
        max_rules: int = 4,
        max_rule_words: int = 18,
    ):
        self.reflect_every_k = max(1, int(reflect_every_k))
        self.max_rules = max(1, int(max_rules))
        self.max_rule_words = max(8, int(max_rule_words))
        self.playbook_rules: List[str] = list(STARTER_PLAYBOOK_RULES[: self.max_rules])

        self.pending_trades: List[Dict[str, Any]] = []
        self.settled_trades: List[Dict[str, Any]] = []
        self.settled_date_set: set[str] = set()
        self.last_reflected_at_dates: int = 0
        self.tag_counts: Dict[str, int] = {
            "CHASE_LOSS": 0,
            "PULLBACK_WIN": 0,
            "EARNINGS_SELL_NEWS": 0,
            "FUND_CARRY_WIN": 0,
            "MISS_HIGH_CONV": 0,
            "NORMAL": 0,
        }
        self.reflection_history: List[Dict[str, Any]] = []

    @staticmethod
    def _tag_trade(
        action: str,
        realized_excess_5d: float,
        z_mom5: float,
        has_fund: bool,
        news_cat: str,
    ) -> str:
        is_buy = action in {"BUY", "B"}
        if news_cat == "earnings" and realized_excess_5d < -0.005:
            return "EARNINGS_SELL_NEWS"
        if is_buy and z_mom5 > 0.7 and realized_excess_5d < -0.005:
            return "CHASE_LOSS"
        if is_buy and z_mom5 < -0.4 and realized_excess_5d > 0.005:
            return "PULLBACK_WIN"
        if has_fund and is_buy and realized_excess_5d > 0.005:
            return "FUND_CARRY_WIN"
        if is_buy and realized_excess_5d < -0.015:
            return "MISS_HIGH_CONV"
        return "NORMAL"

    def record_pending_decisions(
        self,
        as_of: pd.Timestamp | str,
        settle_date: pd.Timestamp | str,
        items: List[Dict[str, Any]],
    ) -> None:
        as_ts = pd.to_datetime(as_of).normalize()
        settle_ts = pd.to_datetime(settle_date).normalize()
        if settle_ts <= as_ts:
            raise ValueError("PIT_VIOLATION: Episodic memory settle_date must exceed as_of")
        for it in items:
            self.pending_trades.append({
                "as_of": as_ts,
                "settle_date": settle_ts,
                **it,
            })

    def settle(
        self,
        current_as_of: pd.Timestamp | str,
        realized_fwd_lookup: Dict[Tuple[pd.Timestamp, str], Any],
    ) -> int:
        cur_ts = pd.to_datetime(current_as_of).normalize()
        rem: List[Dict[str, Any]] = []
        n_settled = 0

        for rec in self.pending_trades:
            if rec["settle_date"] > cur_ts:
                rem.append(rec)
                continue

            entry = realized_fwd_lookup.get((rec["as_of"], rec["real_ticker"]))
            val: Optional[float] = None
            if isinstance(entry, dict):
                avail = entry.get("label_available_date")
                if avail is not None and pd.to_datetime(avail).normalize() > cur_ts:
                    raise ValueError(f"PIT_LEAKAGE: Future label {avail} read at {cur_ts.date()}")
                val = entry.get("target_excess_ret_5d")
            elif entry is not None:
                val = float(entry)

            if val is not None and np.isfinite(val):
                tag = self._tag_trade(
                    action=str(rec.get("action", "HOLD")),
                    realized_excess_5d=float(val),
                    z_mom5=float(rec.get("z_mom5", 0.0)),
                    has_fund=bool(rec.get("has_fund", False)),
                    news_cat=str(rec.get("news_cat", "")),
                )
                self.tag_counts[tag] = self.tag_counts.get(tag, 0) + 1
                self.settled_trades.append({
                    "as_of": rec["as_of"].strftime("%Y-%m-%d"),
                    "settle_date": rec["settle_date"].strftime("%Y-%m-%d"),
                    "ticker_alias": rec["ticker_alias"],
                    "action": rec["action"],
                    "judge_score": round(float(rec["judge_score"]), 3),
                    "z_mom5": round(float(rec.get("z_mom5", 0.0)), 2),
                    "realized_excess_5d": round(float(val), 4),
                    "tag": tag,
                })
                self.settled_date_set.add(rec["as_of"].strftime("%Y-%m-%d"))
                n_settled += 1

        self.pending_trades = rem
        return n_settled

    def maybe_reflect(
        self,
        current_as_of: pd.Timestamp | str,
        llm_client: Optional[LLMClient],
        alias_map: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Trigger periodic Playbook distillation only every `K` settled rebalance dates."""
        n_dates = len(self.settled_date_set)
        if llm_client is None or (n_dates - self.last_reflected_at_dates) < self.reflect_every_k:
            return False
        if not self.settled_trades:
            return False

        recent = self.settled_trades[-(self.reflect_every_k * 7) :]
        buys = [x for x in recent if x["action"] in {"BUY", "B"}]
        sample_pool = buys if len(buys) >= 4 else recent
        sorted_pool = sorted(sample_pool, key=lambda x: x["realized_excess_5d"])
        worst2 = sorted_pool[:2]
        best2 = sorted_pool[-2:]

        w_str = "; ".join(f"{x['ticker_alias']} ex={x['realized_excess_5d']:+.1%} z5={x['z_mom5']:+.1f} [{x['tag']}]" for x in worst2)
        b_str = "; ".join(f"{x['ticker_alias']} ex={x['realized_excess_5d']:+.1%} z5={x['z_mom5']:+.1f} [{x['tag']}]" for x in best2)
        tags_str = " ".join(f"{k}={v}" for k, v in self.tag_counts.items() if k != "NORMAL" and v > 0) or "NONE"
        cur_rules = "\n".join(f"{i+1}. {r}" for i, r in enumerate(self.playbook_rules))

        prompt = (
            f"Settled_dates={n_dates}|Tags:{tags_str}\n"
            f"Best:{b_str}\nWorst:{w_str}\n"
            f"Current rules:\n{cur_rules}\n"
            f"Refine up to {self.max_rules} concise trading rules (<=16 words each) keeping risk & anti-chasing focus."
        )
        try:
            upd = llm_client.generate_structured(
                prompt=prompt,
                response_model=PlaybookUpdate,
                system_prompt="Meta-strategy optimizer. Output JSON matching PlaybookUpdate cleanly, no real stock tickers.",
                max_retries=1,
            )
            cleaned = [
                _truncate_words(_mask_real_tickers(r, alias_map), self.max_rule_words)
                for r in upd.rules[: self.max_rules]
                if str(r).strip()
            ]
            if cleaned:
                self.playbook_rules = cleaned
            self.reflection_history.append({
                "reflected_on": pd.to_datetime(current_as_of).strftime("%Y-%m-%d"),
                "settled_dates": n_dates,
                "lesson_note": _mask_real_tickers(upd.lesson_note, alias_map),
                "rules": list(self.playbook_rules),
            })
            self.last_reflected_at_dates = n_dates
            return True
        except Exception as exc:
            logger.warning(f"Periodic reflection skipped ({exc}); retaining current Playbook")
            self.last_reflected_at_dates = n_dates
            return False

    def format_compact_rules(self) -> str:
        return "\n".join(f"R{i+1}:{r}" for i, r in enumerate(self.playbook_rules[: self.max_rules]))

    def save(self, path: Path, hedge_learner: OnlineRegimeHedgeLearner) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights_by_regime": hedge_learner.weights_by_regime,
            "rolling_channel_ic_mean": {
                ch: round(float(np.mean(vals)), 4) if vals else 0.0
                for ch, vals in hedge_learner.rolling_ic.items()
            },
            "tag_counts": self.tag_counts,
            "n_settled_trades": len(self.settled_trades),
            "n_settled_dates": len(self.settled_date_set),
            "playbook_rules": self.playbook_rules,
            "reflection_history": self.reflection_history,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class SelfLearningHOSEBot:
    """Single-Pass Token-Optimized Multi-Agent HOSE Bot with Causal Self-Learning."""

    SYSTEM_PROMPT = (
        "HOSE Banking Portfolio Council (5d horizon, T+2.5). "
        "Return JSON {d:[{t,js,a,c,r}]} for ALL IDs. "
        "js in [-1,1], c in [0,1], a in {B,H,R}, r<=10 words. Never leak real tickers."
    )

    def __init__(
        self,
        mode: Literal["online_hedge", "llm_compact"] = "llm_compact",
        llm_client: Optional[LLMClient] = None,
        anonymize_tickers: bool = True,
        reflect_every_k: int = 10,
        eta: float = 0.35,
    ):
        self.mode = mode
        self.llm_client = llm_client
        self.anonymize_tickers = anonymize_tickers

        self.tech_agent = TechnicalAgent(mode="rule")
        self.fund_agent = FundamentalAgent(mode="rule")
        self.news_agent = NewsSentimentAgent(mode="rule")
        self.regime_agent = RegimeAgent()

        self.hedge_learner = OnlineRegimeHedgeLearner(eta=eta)
        self.memory = EpisodicReflectionMemory(reflect_every_k=reflect_every_k)

    @staticmethod
    def _extract_top_news_meta(
        ticker: str,
        alias: str,
        as_of_ts: pd.Timestamp,
        news_df: Optional[pd.DataFrame],
        news_agent: NewsSentimentAgent,
        anonymize: bool,
    ) -> Tuple[str, str]:
        """Return `(dominant_event_category, <=10-word high-materiality note)` without look-ahead."""
        if news_df is None or news_df.empty or not news_agent._is_structured_pit(news_df):
            return "", "-"
        prep = news_agent._get_prepared_structured_news(news_df)
        win_start = as_of_ts - pd.Timedelta(days=news_agent.lookback_days)
        sub = prep[(prep["_eff_date"] <= as_of_ts) & (prep["_eff_date"] > win_start)]
        if "ticker" in sub.columns:
            sub = sub[sub["ticker"].astype(str).str.upper() == ticker.upper()]
        if "doc_category" in sub.columns:
            sub = sub[sub["doc_category"] != "DISCLOSURE_ADMIN"]
        sub = sub[sub["extraction_status"] != "RULE_ROUTINE_ADMIN"]
        if sub.empty:
            return "", "-"

        mat_rank = {"high": 3, "medium": 2, "low": 1}
        sub = sub.copy()
        sub["_mr"] = sub["materiality"].map(mat_rank).fillna(0)
        top = sub.sort_values(["_mr", "_eff_date"], ascending=[False, False]).iloc[0]
        cat = str(top.get("event_type", "") or "")
        if top.get("materiality") == "high" and top.get("extraction_status") == "LLM_EXTRACTED":
            txt = str(top.get("summary_en", "") or top.get("title", ""))
            if anonymize:
                txt = re.sub(rf"\b{re.escape(ticker)}\b", alias, txt, flags=re.IGNORECASE)
                txt = _mask_real_tickers(txt)
            txt = txt.replace("|", " ").replace("\n", " ")
            return cat, f"{cat}:{_truncate_words(txt, 9)}"
        return cat, "-"

    def build_compact_prompt(
        self,
        regime_sig: RegimeSignal,
        rows_payload: List[Dict[str, Any]],
    ) -> str:
        """Build pipe-delimited tabular prompt (~400 tokens for all 7 banks)."""
        trust_line = self.hedge_learner.format_compact_trust_line(regime_sig.regime)
        rules_block = self.memory.format_compact_rules()
        header = (
            f"REG:{regime_sig.regime}|CAP:{regime_sig.max_equity_exposure:.2f}|"
            f"VNIm20:{regime_sig.vni_momentum_20d:+.1%}|{trust_line}\n"
            f"RULES:\n{rules_block}\n"
            "ID|m5%|s20%|s50%|rsi|z5|qPrior|mlL|mlN|fnd|nws|note\n"
        )
        lines = []
        for x in rows_payload:
            f_str = "-" if not x["has_fund"] else f"{x['fnd']:+.2f}"
            lines.append(
                f"{x['alias']}|{x['m5']:+.1f}|{x['s20']:+.1f}|{x['s50']:+.1f}|"
                f"{x['rsi']:.0f}|{x['z5']:+.1f}|{x['qprior']:+.2f}|{x['mll']:+.2f}|"
                f"{x['mln']:+.2f}|{f_str}|{x['nws']:+.2f}|{x['note']}"
            )
        footer = (
            "\nDecide all 7 IDs: anchor ~75% on qPrior, adjust +-0.25 by z5/fnd/nws/RULES. "
            "Differentiate top 2-3 B vs R around 0."
        )
        return header + "\n".join(lines) + footer

    def evaluate_day(
        self,
        day_panel: pd.DataFrame,
        fundamental_df: Optional[pd.DataFrame] = None,
        news_df: Optional[pd.DataFrame] = None,
        realized_fwd_lookup: Optional[Dict[Tuple[pd.Timestamp, str], Any]] = None,
        settle_date: Optional[pd.Timestamp | str] = None,
        ml_logistic_col: str = "pred_ML_Logistic",
        ml_mlp_col: str = "pred_ML_MLP",
    ) -> List[MultiAgentSnapshot]:
        """Settle matured causal feedback, optionally reflect, and evaluate today's 7 banks."""
        if day_panel.empty:
            return []

        enriched = day_panel.copy()
        for col in ("ret_1d", "momentum_5d", "momentum_20d", "close_to_sma_20d", "close_to_sma_50d"):
            if col in enriched.columns and len(enriched) >= 2:
                vals = pd.to_numeric(enriched[col], errors="coerce")
                sd = float(vals.std(ddof=0))
                enriched[f"_cs_{col}"] = ((vals - float(vals.mean())) / sd).clip(-2.5, 2.5).fillna(0.0) if sd > 1e-12 else 0.0

        as_of_ts = pd.to_datetime(enriched["date"].iloc[0]).normalize()
        as_of_str = as_of_ts.strftime("%Y-%m-%d")

        # 1. Causal Self-Learning Update strictly on already-matured dates (`settle_date <= as_of_ts`)
        if realized_fwd_lookup:
            self.hedge_learner.settle_and_update(as_of_ts, realized_fwd_lookup)
            self.memory.settle(as_of_ts, realized_fwd_lookup)
            if self.mode == "llm_compact":
                self.memory.maybe_reflect(as_of_ts, self.llm_client)

        regime_sig = self.regime_agent.evaluate(enriched.iloc[0])
        enriched["_market_regime"] = regime_sig.regime
        sorted_rows = [r for _, r in enriched.sort_values("ticker").iterrows()]

        rows_payload: List[Dict[str, Any]] = []
        tech_by_t: Dict[str, TechnicalSignal] = {}
        fund_by_t: Dict[str, FundamentalSignal] = {}
        news_by_t: Dict[str, NewsSentimentSignal] = {}
        qprior_by_t: Dict[str, float] = {}
        alias_by_t: Dict[str, str] = {}
        t_by_alias: Dict[str, str] = {}
        ch_scores_day: Dict[str, Dict[str, float]] = {}
        masks_day: Dict[str, Dict[str, bool]] = {}
        news_cats: Dict[str, str] = {}

        for idx_r, row in enumerate(sorted_rows, start=1):
            t = str(row["ticker"])
            alias = ANONYMIZATION_MAP.get(t, f"BANK_{idx_r}") if self.anonymize_tickers else t
            alias_by_t[t] = alias
            t_by_alias[alias] = t

            t_sig = self.tech_agent.evaluate(row)
            f_sig = self.fund_agent.evaluate(t, as_of_str, fundamental_df=fundamental_df)
            n_sig = self.news_agent.evaluate(t, as_of_str, news_df=news_df)
            tech_by_t[t] = t_sig
            fund_by_t[t] = f_sig
            news_by_t[t] = n_sig

            ml_l_raw = float(row[ml_logistic_col]) if (ml_logistic_col in row.index and pd.notna(row[ml_logistic_col])) else None
            ml_n_raw = float(row[ml_mlp_col]) if (ml_mlp_col in row.index and pd.notna(row[ml_mlp_col])) else None
            ml_l_sc = float(np.tanh(ml_l_raw / 0.12)) if ml_l_raw is not None else 0.0
            ml_n_sc = float(np.tanh(ml_n_raw / 0.12)) if ml_n_raw is not None else 0.0

            has_fund = f_sig.pit_status == "VERIFIED_PIT" and f_sig.confidence > 0
            has_news = n_sig.sentiment != "NO_NEWS" and abs(n_sig.score) >= 0.30 and n_sig.confidence > 0

            ch_scores = {
                "ml_logistic": ml_l_sc,
                "ml_mlp": ml_n_sc,
                "technical": float(t_sig.score),
                "fundamental": float(f_sig.score) if has_fund else 0.0,
                "news": float(n_sig.score) if has_news else 0.0,
            }
            active_mask = {
                "ml_logistic": ml_l_raw is not None,
                "ml_mlp": ml_n_raw is not None,
                "technical": True,
                "fundamental": has_fund,
                "news": has_news,
            }
            qprior = self.hedge_learner.predict_blended_score(regime_sig.regime, ch_scores, active_mask)
            qprior_by_t[t] = qprior
            ch_scores_day[t] = ch_scores
            masks_day[t] = active_mask

            cat, note = self._extract_top_news_meta(t, alias, as_of_ts, news_df, self.news_agent, self.anonymize_tickers)
            news_cats[t] = cat

            rows_payload.append({
                "ticker": t,
                "alias": alias,
                "m5": float(row.get("momentum_5d", 0.0)) * 100.0,
                "s20": float(row.get("close_to_sma_20d", 0.0)) * 100.0,
                "s50": float(row.get("close_to_sma_50d", 0.0)) * 100.0,
                "rsi": float(row.get("rsi_14", 50.0)),
                "z5": float(row.get("_cs_momentum_5d", 0.0)),
                "qprior": qprior,
                "mll": ml_l_sc,
                "mln": ml_n_sc,
                "fnd": float(f_sig.score),
                "has_fund": has_fund,
                "nws": float(n_sig.score),
                "note": note,
            })

        raw_llm_by_id: Dict[str, CompactBankDecision] = {}
        if self.mode == "llm_compact" and self.llm_client is not None:
            compact_prompt = self.build_compact_prompt(regime_sig, rows_payload)
            batch = self.llm_client.generate_structured(
                prompt=compact_prompt,
                response_model=CompactCouncilBatch,
                system_prompt=self.SYSTEM_PROMPT,
                max_retries=2,
            )
            raw_llm_by_id = {item.t: item for item in batch.d}

        act_map = {"B": "BUY", "H": "HOLD", "R": "REDUCE"}
        snapshots: List[MultiAgentSnapshot] = []
        mem_items: List[Dict[str, Any]] = []

        for x in rows_payload:
            t = x["ticker"]
            alias = x["alias"]
            dec_llm = raw_llm_by_id.get(alias) or raw_llm_by_id.get(t)
            if dec_llm is not None:
                score = float(dec_llm.js)
                action = act_map[dec_llm.a]
                conv = float(dec_llm.c)
                rat = _mask_real_tickers(dec_llm.r) if self.anonymize_tickers else dec_llm.r
                flags = ["SELF_LEARNING_LLM"]
            else:
                score = float(qprior_by_t[t])
                action = "BUY" if score >= 0.08 else ("REDUCE" if score <= -0.08 else "HOLD")
                conv = float(np.clip(abs(score) * 1.25, 0.10, 0.95))
                rat = f"OnlineHedge {alias}: qPrior={score:+.2f}, z5={x['z5']:+.1f}."
                flags = ["ONLINE_HEDGE_FALLBACK" if self.mode == "llm_compact" else "ONLINE_HEDGE_ZERO_TOK"]

            if regime_sig.regime in {"BEAR_STRESS", "BULL_VOLATILE"}:
                flags.append(f"REGIME_{regime_sig.regime}")

            j_dec = JudgeDecision(
                ticker=t,
                as_of=as_of_str,
                action=action,  # type: ignore[arg-type]
                conviction=conv,
                target_score=score,
                ml_prior_score=ch_scores_day[t]["ml_logistic"],
                rationale=rat,
                risk_flags=flags,
            )
            snapshots.append(
                MultiAgentSnapshot(
                    ticker=t,
                    as_of=as_of_str,
                    pit_checked=True,
                    technical=tech_by_t[t],
                    fundamental=fund_by_t[t],
                    news=news_by_t[t],
                    regime=regime_sig,
                    judge=j_dec,
                )
            )
            mem_items.append({
                "real_ticker": t,
                "ticker_alias": alias,
                "action": action,
                "judge_score": score,
                "z_mom5": x["z5"],
                "has_fund": x["has_fund"],
                "news_cat": news_cats.get(t, ""),
            })

        eff_settle = pd.to_datetime(settle_date).normalize() if settle_date is not None else (as_of_ts + pd.Timedelta(days=10))
        if eff_settle > as_of_ts:
            self.hedge_learner.record_pending(as_of_ts, eff_settle, regime_sig.regime, ch_scores_day, masks_day)
            self.memory.record_pending_decisions(as_of_ts, eff_settle, mem_items)

        return snapshots
