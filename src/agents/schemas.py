"""Typed Pydantic schemas for all specialist agents and the Judge agent."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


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


class FundamentalSignal(BaseModel):
    ticker: str
    as_of: str
    pit_status: Literal["VERIFIED_PIT", "NO_VERIFIED_FUNDAMENTAL"]
    signal: SignalLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_metrics: List[str] = Field(default_factory=list)
    rationale: str


class NewsSentimentSignal(BaseModel):
    ticker: str
    as_of: str
    n_articles: int = Field(..., ge=0)
    sentiment: NewsSentimentLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    key_events: List[str] = Field(default_factory=list)
    rationale: str


class RegimeSignal(BaseModel):
    as_of: str
    regime: RegimeLabel
    score: float = Field(..., ge=-1.0, le=1.0)
    max_equity_exposure: float = Field(..., ge=0.0, le=1.0)
    vni_momentum_20d: float
    vni_volatility_20d_ann: float
    rationale: str


class JudgeDecision(BaseModel):
    ticker: str
    as_of: str
    action: ActionLabel
    conviction: float = Field(..., ge=0.0, le=1.0)
    target_score: float = Field(..., ge=-1.0, le=1.0)
    ml_prior_score: Optional[float] = None
    rationale: str
    risk_flags: List[str] = Field(default_factory=list)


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
