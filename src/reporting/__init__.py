"""Econometric significance, regime attribution, and thesis reporting utilities."""

__all__ = [
    "newey_west_active_return_test",
    "block_bootstrap_sharpe_test",
    "compute_regime_attribution",
    "run_cost_sensitivity_grid",
]


def __getattr__(name: str):
    if name in __all__:
        from src.reporting import significance

        return getattr(significance, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
