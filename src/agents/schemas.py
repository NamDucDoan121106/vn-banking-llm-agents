"""Typed Pydantic schemas for all specialist agents and the Judge agent."""

from __future__ import annotations

from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


def _clamp_signed(val: Any) -> Any:
    try:
        return float(max(-1.0, min(1.0, float(val))))
    except (TypeError, ValueError):
        return val


def _clamp_unit(val: Any) -> Any:
    try:
        return float(max(0.0, min(1.0, float(val))))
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

    @field_validator("debate_spread", mode="before")
    @classmethod
    def _clamp_spread(cls, v: Any) -> Any:
        return _clamp_signed(v)

    @field_validator("debate_disagreement", mode="before")
    @classmethod
    def _clamp_disagreement(cls, v: Any) -> Any:
        return _clamp_unit(v)
