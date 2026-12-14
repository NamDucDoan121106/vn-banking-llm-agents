"""Multi-Agent financial analysis package for Vietnamese banking stocks."""

from src.agents.orchestrator import (
    MultiAgentOrchestrator,
    allocate_weights_with_hysteresis,
    save_snapshots_jsonl,
)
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
    JudgeAgent,
    NewsSentimentAgent,
    RegimeAgent,
    TechnicalAgent,
)

__all__ = [
    "FundamentalAgent",
    "FundamentalSignal",
    "JudgeAgent",
    "JudgeDecision",
    "MultiAgentOrchestrator",
    "MultiAgentSnapshot",
    "NewsSentimentAgent",
    "NewsSentimentSignal",
    "RegimeAgent",
    "RegimeSignal",
    "TechnicalAgent",
    "TechnicalSignal",
    "allocate_weights_with_hysteresis",
    "save_snapshots_jsonl",
]
