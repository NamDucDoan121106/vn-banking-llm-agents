"""Typed Pydantic schemas for all specialist agents and the Judge agent."""

from __future__ import annotations

from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


def _clamp_signed(val: Any) -> Any:
    try:
        return float(max(-1.0, min(1.0, float(val))))
    except (TypeError, ValueError):
        return val


def _clamp_unit(val: Any) -> Any:
    try:
        f = float(val)
        if 10.0 <= f <= 100.0:
            f = f / 100.0
        return float(max(0.0, min(1.0, f)))
    except (TypeError, ValueError):
        return val


SignalLabel = Literal["BULLISH", "NEUTRAL", "BEARISH"]
NewsSentimentLabel = Literal["POSITIVE", "NEUTRAL", "NEGATIVE", "NO_NEWS"]
RegimeLabel = Literal["BULL_CALM", "BULL_VOLATILE", "SIDEWAYS", "BEAR_STRESS"]
ActionLabel = Literal["BUY", "HOLD", "REDUCE"]


class TechnicalSignal(BaseModel):
    ticker: str
    as_of: str
    signal: SignalLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_drivers: List[str] = Field(default_factory=list)
    rationale: str

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, v: Any) -> Any:
        return _clamp_unit(v)


class FundamentalSignal(BaseModel):
    ticker: str
    as_of: str
    pit_status: Literal["VERIFIED_PIT", "NO_VERIFIED_FUNDAMENTAL"]
    signal: SignalLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_metrics: List[str] = Field(default_factory=list)
    rationale: str

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, v: Any) -> Any:
        return _clamp_unit(v)


class NewsSentimentSignal(BaseModel):
    ticker: str
    as_of: str
    n_articles: int = Field(..., ge=0)
    sentiment: NewsSentimentLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_events: List[str] = Field(default_factory=list)
    rationale: str

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, v: Any) -> Any:
        return _clamp_unit(v)


class RegimeSignal(BaseModel):
    as_of: str
    regime: RegimeLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    max_equity_exposure: float = Field(..., ge=0.0, le=1.0)
    vni_momentum_20d: float
    vni_volatility_20d_ann: float
    rationale: str

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> Any:
        return _clamp_signed(v)


class JudgeDecision(BaseModel):
    ticker: str
    as_of: str
    action: ActionLabel
    conviction: float = Field(..., ge=0.0, le=1.0)
    target_score: float = Field(..., ge=-1.0, le=1.0)
    ml_prior_score: Optional[float] = None
    prob_up: Optional[float] = Field(None, ge=0.0, le=1.0)
    prob_sideways: Optional[float] = Field(None, ge=0.0, le=1.0)
    prob_down: Optional[float] = Field(None, ge=0.0, le=1.0)
    conviction_tier: Literal["HIGH", "MEDIUM", "CAUTIOUS"] = "MEDIUM"
    rationale: str
    risk_flags: List[str] = Field(default_factory=list)

    @field_validator("target_score", mode="before")
    @classmethod
    def _clamp_target_score(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("conviction", mode="before")
    @classmethod
    def _clamp_conviction(cls, v: Any) -> Any:
        return _clamp_unit(v)


class MultiAgentSnapshot(BaseModel):
    ticker: str
    as_of: str
    pit_checked: bool = True
    technical: TechnicalSignal
    fundamental: FundamentalSignal
    news: NewsSentimentSignal
    regime: RegimeSignal
    judge: JudgeDecision
    dissent_summary: str = ""
    consistency_warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> "MultiAgentSnapshot":
        parts: List[str] = [f"Technical={self.technical.signal}"]
        labels: List[str] = [self.technical.signal]
        if self.fundamental.pit_status == "VERIFIED_PIT":
            parts.append(f"Fundamental={self.fundamental.signal}")
            labels.append(self.fundamental.signal)
        if self.news.n_articles > 0 and self.news.sentiment != "NO_NEWS":
            news_map = {"POSITIVE": "BULLISH", "NEGATIVE": "BEARISH", "NEUTRAL": "NEUTRAL"}
            n_lbl = news_map.get(self.news.sentiment, "NEUTRAL")
            parts.append(f"News={self.news.sentiment}")
            labels.append(n_lbl)

        has_directional = any(l in {"BULLISH", "BEARISH"} for l in labels)
        specialists_disagree = (
            ("BULLISH" in labels and "BEARISH" in labels)
            or (has_directional and len(set(labels)) >= 2)
        )
        consensus_terms = ("đồng thuận", "unanimous")
        if specialists_disagree:
            auto_dissent = f"Bất đồng chuyên gia: {', '.join(parts)}"
            d_low = self.dissent_summary.lower()
            r_low = self.judge.rationale.lower()
            if any(t in d_low or t in r_low for t in consensus_terms):
                msg = "Contradictory consensus claim while specialists disagree"
                if msg not in self.consistency_warnings:
                    self.consistency_warnings.append(msg)
                if any(t in d_low for t in consensus_terms):
                    self.dissent_summary = auto_dissent
            if not self.dissent_summary.strip():
                self.dissent_summary = auto_dissent

        if (
            (self.judge.action == "BUY" and self.judge.target_score < 0.0)
            or (self.judge.action == "REDUCE" and self.judge.target_score > 0.05)
        ):
            msg = "Action/score sign mismatch"
            if msg not in self.consistency_warnings:
                self.consistency_warnings.append(msg)
        return self


class DaySpecialistBatch(BaseModel):
    """Cross-sectional specialist evaluation across all tickers on one session."""

    as_of: str
    technical_signals: List[TechnicalSignal]
    news_signals: List[NewsSentimentSignal]


class DayJudgeBatch(BaseModel):
    """Cross-sectional Portfolio Committee Judge decisions across all tickers on one session."""

    as_of: str
    decisions: List[JudgeDecision]


VetoSeverity = Literal["NONE", "SOFT_HAIRCUT", "HARD_VETO"]


class DebateArgument(BaseModel):
    """Structured bullish or bearish thesis from an adversarial debate round."""

    side: Literal["BULL", "BEAR"]
    round_num: int = Field(..., ge=1, le=3)
    ticker: str
    conviction: float = Field(..., ge=0.0, le=1.0)
    thesis: str
    key_points: List[str] = Field(default_factory=list)

    @field_validator("conviction", mode="before")
    @classmethod
    def _clamp_conv(cls, v: Any) -> Any:
        return _clamp_unit(v)


class RiskVetoDecision(BaseModel):
    """Post-Judge compliance and downside-risk gate output."""

    ticker: str
    as_of: str
    approved: bool
    veto_triggered: bool
    severity: VetoSeverity = "NONE"
    original_action: ActionLabel
    final_action: ActionLabel
    original_score: float = Field(..., ge=-1.0, le=1.0)
    final_score: float = Field(..., ge=-1.0, le=1.0)
    exposure_multiplier: float = Field(1.0, ge=0.0, le=1.0)
    triggered_rules: List[str] = Field(default_factory=list)
    rationale: str

    @field_validator("original_score", "final_score", mode="before")
    @classmethod
    def _clamp_scores(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("exposure_multiplier", mode="before")
    @classmethod
    def _clamp_mult(cls, v: Any) -> Any:
        return _clamp_unit(v)


class DebateVetoTrace(BaseModel):
    """Full auditable trace of multi-round Bull/Bear debate, preliminary Judge, and Risk Veto."""

    ticker: str
    as_of: str
    n_rounds: int = Field(..., ge=1, le=3)
    bull_arguments: List[DebateArgument] = Field(default_factory=list)
    bear_arguments: List[DebateArgument] = Field(default_factory=list)
    debate_spread: float = Field(..., ge=-1.0, le=1.0)
    debate_disagreement: float = Field(..., ge=0.0, le=1.0)
    preliminary_judge: JudgeDecision
    risk_veto: RiskVetoDecision
    final_snapshot: MultiAgentSnapshot
    dissent_summary: str = ""
    consistency_warnings: List[str] = Field(default_factory=list)

    @field_validator("debate_spread", mode="before")
    @classmethod
    def _clamp_spread(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("debate_disagreement", mode="before")
    @classmethod
    def _clamp_disagreement(cls, v: Any) -> Any:
        return _clamp_unit(v)

    @model_validator(mode="after")
    def _check_debate_veto_consistency(self) -> "DebateVetoTrace":
        if (
            self.risk_veto.veto_triggered
            and self.risk_veto.severity == "HARD_VETO"
            and self.risk_veto.final_action == "BUY"
        ):
            raise ValueError("HARD_VETO cannot leave final_action as BUY")

        if self.bull_arguments and self.bear_arguments:
            b_conv = float(self.bull_arguments[-1].conviction)
            s_conv = float(self.bear_arguments[-1].conviction)
            if self.debate_disagreement >= 0.45 or (b_conv >= 0.45 and s_conv >= 0.45):
                auto_split = f"Tranh biện phân hóa: Phe Mua {b_conv:.0%} vs Phe Bán {s_conv:.0%}"
                d_low = self.dissent_summary.lower()
                if any(t in d_low for t in ("đồng thuận", "unanimous")):
                    msg = "Contradictory consensus claim in debate trace"
                    if msg not in self.consistency_warnings:
                        self.consistency_warnings.append(msg)
                    self.dissent_summary = auto_split
                elif not self.dissent_summary.strip():
                    self.dissent_summary = auto_split
        return self
