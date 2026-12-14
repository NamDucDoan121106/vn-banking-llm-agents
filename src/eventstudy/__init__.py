"""Market-model Event Study (AR & CAR) utilities for Vietnamese banking disclosures."""

__all__ = [
    "run_market_model_event_study",
    "run_disclosure_event_study_pipeline",
]


def __getattr__(name: str):
    if name in __all__:
        from src.eventstudy import car

        return getattr(car, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
