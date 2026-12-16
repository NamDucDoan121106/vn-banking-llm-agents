"""Unit & integration tests for P0 Volatility Targeting, Turnover Control & Web P0 Guard."""

from __future__ import annotations

import pandas as pd
import pytest

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.experiments.p0_optimization import P0Profile, run_p0_optimization_study
from src.regime.detector import compute_volatility_targeted_exposure
from src.web.advisor_engine import InvestmentAdvisorService


def test_volatility_targeted_exposure_caps_and_scales() -> None:
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]),
        "vni_momentum_5d": [0.02, 0.02, 0.00, -0.03],
        "vni_momentum_20d": [0.03, 0.03, 0.00, -0.04],
        "vni_volatility_20d_ann": [0.14, 0.25, 0.20, 0.32],
    })
    exp = compute_volatility_targeted_exposure(
        df,
        bull_volatile_cap=0.40,
        sideways_cap=0.45,
        bear_stress_cap=0.25,
        target_vol_ann=0.16,
    )
    # Row 0: BULL_CALM (1.0), vol=0.14 < 0.16 -> 1.0
    assert float(exp.iloc[0]) == pytest.approx(1.0)
    # Row 1: BULL_VOLATILE (0.40) * (0.16/0.25) = 0.256
    assert float(exp.iloc[1]) == pytest.approx(0.256, abs=1e-4)
    # Row 2: SIDEWAYS (0.45) * (0.16/0.20) = 0.36
    assert float(exp.iloc[2]) == pytest.approx(0.36, abs=1e-4)
    # Row 3: BEAR_STRESS (0.25) * (0.16/0.32) = 0.125
    assert float(exp.iloc[3]) == pytest.approx(0.125, abs=1e-4)


def test_allocate_weights_no_trade_band_and_stride_override() -> None:
    dates = list(pd.to_datetime(["2025-01-02", "2025-01-09", "2025-01-16", "2025-01-23"]))
    # Same winning holdings; exposure wiggles slightly on date 1 (+0.02), then crashes -0.40 on date 3
    rows = []
    caps = [0.60, 0.62, 0.58, 0.20]
    for d, cap in zip(dates, caps):
        rows.append({"date": d, "ticker": "ACB", "judge_score": 0.40, "max_equity_exposure": cap})
        rows.append({"date": d, "ticker": "MBB", "judge_score": 0.35, "max_equity_exposure": cap})
        rows.append({"date": d, "ticker": "VCB", "judge_score": -0.20, "max_equity_exposure": cap})
    dec = pd.DataFrame(rows)

    # No-trade band 0.05 prevents tiny 0.01/share weight wiggle on date 1 when holdings are unchanged
    sig_ntb = allocate_weights_with_hysteresis(
        dec, dates, score_col="judge_score", top_k=2, entry_threshold=0.05, no_trade_band=0.05
    )
    w_d0 = float(sig_ntb[(sig_ntb["date"] == dates[0]) & (sig_ntb["ticker"] == "ACB")]["target_weight"].iloc[0])
    w_d1 = float(sig_ntb[(sig_ntb["date"] == dates[1]) & (sig_ntb["ticker"] == "ACB")]["target_weight"].iloc[0])
    assert w_d1 == pytest.approx(w_d0)

    # Stride=2 skips intermediate rebalance when budget change < 0.15, but overrides immediately on -0.38 drop
    sig_str = allocate_weights_with_hysteresis(
        dec, dates, score_col="judge_score", top_k=2, entry_threshold=0.05, rebalance_stride=2, regime_override_delta=0.15
    )
    w_s1 = float(sig_str[(sig_str["date"] == dates[1]) & (sig_str["ticker"] == "ACB")]["target_weight"].iloc[0])
    w_s3 = float(sig_str[(sig_str["date"] == dates[3]) & (sig_str["ticker"] == "ACB")]["target_weight"].iloc[0])
    assert w_s1 == pytest.approx(0.30)  # carried forward from dates[0]
    assert w_s3 == pytest.approx(0.10)  # emergency cut on dates[3] despite odd index 3!


def test_p0_optimization_artifacts_exist(tmp_path) -> None:
    out = run_p0_optimization_study(tables_dir=tmp_path, figures_dir=tmp_path)
    assert out["selected_profile"] != "Baseline_BM02"
    assert (tmp_path / "p0_calibration_pre2026.csv").is_file()
    assert (tmp_path / "p0_oos_validation_comparison.csv").is_file()
    assert (tmp_path / "p0_regime_attribution_before_after.csv").is_file()
    assert (tmp_path / "p0_paper_trading_500m_before_after.csv").is_file()
    assert (tmp_path / "p0_optimization_before_after.png").is_file()


def test_web_advisor_p0_guard_toggle() -> None:
    svc = InvestmentAdvisorService()
    st_on = svc.get_dashboard_state(capital_vnd=500_000_000, risk_profile="balanced", p0_guard=True)
    st_off = svc.get_dashboard_state(capital_vnd=500_000_000, risk_profile="balanced", p0_guard=False)
    assert st_on["regime"]["p0_guard_enabled"] is True
    assert st_off["regime"]["p0_guard_enabled"] is False
    assert st_on["regime"]["adjusted_max_exposure_pct"] <= st_off["regime"]["adjusted_max_exposure_pct"]
