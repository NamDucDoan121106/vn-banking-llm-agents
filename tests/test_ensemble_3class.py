"""Unit tests for the Multi-Modal 3-Class Calibrated Ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.ensemble_3class import (
    ALL_MULTIMODAL_FEATURE_COLS,
    EXTRA_FEATURE_COLS,
    CalibratedEnsemble3Class,
    build_multimodal_feature_panel,
    classify_conviction_tier,
    walk_forward_predict,
)


def _make_synthetic_tech_df(n_dates: int = 90, tickers: tuple[str, ...] = ("VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB")) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    rows = []
    for t_i, t in enumerate(tickers):
        px = 30.0 + t_i * 5.0
        for d in dates:
            ret = float(rng.normal(0.0005, 0.02))
            px = max(5.0, px * (1.0 + ret))
            rows.append({
                "date": d,
                "ticker": t,
                "group": "state_owned" if t in {"VCB", "BID", "CTG"} else "private",
                "Open": px * 0.995,
                "High": px * 1.015,
                "Low": px * 0.985,
                "Close": px,
                "Volume": float(rng.integers(1_000_000, 10_000_000)),
                "VNI_Close": 1200.0 + float(rng.normal(0.0, 20.0)),
                "ret_1d": ret,
                "momentum_5d": float(rng.normal(0.0, 0.04)),
                "momentum_10d": float(rng.normal(0.0, 0.05)),
                "momentum_20d": float(rng.normal(0.0, 0.07)),
                "momentum_60d": float(rng.normal(0.0, 0.12)),
                "volatility_5d_ann": float(rng.uniform(0.15, 0.45)),
                "volatility_10d_ann": float(rng.uniform(0.15, 0.45)),
                "volatility_20d_ann": float(rng.uniform(0.15, 0.45)),
                "volatility_60d_ann": float(rng.uniform(0.15, 0.45)),
                "close_to_sma_5d": float(rng.normal(0.0, 0.02)),
                "close_to_sma_10d": float(rng.normal(0.0, 0.03)),
                "close_to_sma_20d": float(rng.normal(0.0, 0.04)),
                "close_to_sma_50d": float(rng.normal(0.0, 0.06)),
                "close_to_sma_200d": float(rng.normal(0.0, 0.10)),
                "macd": float(rng.normal(0.0, 0.5)),
                "macd_signal": float(rng.normal(0.0, 0.4)),
                "macd_hist": float(rng.normal(0.0, 0.2)),
                "rsi_14": float(rng.uniform(25.0, 75.0)),
                "volume_to_sma_20d": float(rng.uniform(0.5, 2.0)),
                "volume_zscore_20d": float(rng.normal(0.0, 1.0)),
                "log_volume_change_1d": float(rng.normal(0.0, 0.3)),
                "atr_14_pct": float(rng.uniform(0.01, 0.04)),
                "intraday_range_pct": float(rng.uniform(0.01, 0.05)),
                "close_location_in_range": float(rng.uniform(0.0, 1.0)),
                "bollinger_width_20d": float(rng.uniform(0.04, 0.15)),
                "bollinger_pct_b_20d": float(rng.uniform(0.0, 1.0)),
                "vni_momentum_5d": float(rng.normal(0.0, 0.02)),
                "vni_momentum_20d": float(rng.normal(0.0, 0.05)),
                "vni_volatility_20d_ann": float(rng.uniform(0.10, 0.30)),
                "relative_strength_20d": float(rng.normal(0.0, 0.04)),
                "beta_60d": float(rng.uniform(0.7, 1.3)),
                "correlation_60d": float(rng.uniform(0.4, 0.9)),
            })
    return pd.DataFrame(rows)


def test_build_multimodal_panel_pit_and_missing_inputs() -> None:
    tech_df = _make_synthetic_tech_df(n_dates=60)
    dates = sorted(tech_df["date"].unique())
    mid_date = dates[30]
    future_date = dates[50]

    fund_df = pd.DataFrame([
        {
            "ticker": "VCB",
            "available_date": dates[5],
            "roe_ttm": 0.21,
            "roa_ttm": 0.02,
            "nim_ttm": 0.032,
            "cir_proxy": 0.30,
            "ldr_proxy": 0.85,
            "provision_to_loans": 0.01,
            "profit_growth_yoy": 0.15,
            "credit_growth_yoy": 0.12,
        },
        {
            # Future quarter — must NOT leak backward before future_date
            "ticker": "VCB",
            "available_date": future_date,
            "roe_ttm": 0.99,
            "roa_ttm": 0.99,
            "nim_ttm": 0.99,
            "cir_proxy": 0.10,
            "ldr_proxy": 0.50,
            "provision_to_loans": 0.001,
            "profit_growth_yoy": 2.00,
            "credit_growth_yoy": 2.00,
        },
    ])
    news_df = pd.DataFrame([
        {
            "ticker": "VCB",
            "effective_date": dates[29],
            "extraction_status": "RULE_VN_LEXICON",
            "sentiment_score": 0.4,
        },
        {
            "ticker": "VCB",
            "effective_date": future_date,
            "extraction_status": "LLM_EXTRACTED",
            "sentiment_score": -0.9,
        },
    ])

    panel = build_multimodal_feature_panel(tech_df, fundamental_df=fund_df, news_df=news_df)
    for col in EXTRA_FEATURE_COLS:
        assert col in panel.columns, f"Missing extra feature column: {col}"

    vcb_mid = panel[(panel["ticker"] == "VCB") & (panel["date"] == mid_date)].iloc[0]
    assert vcb_mid["roe_ttm"] == pytest.approx(0.21)
    assert vcb_mid["news_sent_5d"] > 0.0

    # Gracefully handles None inputs
    panel_minimal = build_multimodal_feature_panel(tech_df, fundamental_df=None, news_df=None)
    assert len(panel_minimal) == len(tech_df)
    assert (panel_minimal["news_count_5d"] == 0.0).all()
    assert panel_minimal["roe_ttm"].isna().all()


def test_ensemble_handles_all_nan_and_constant_columns() -> None:
    tech_df = _make_synthetic_tech_df(n_dates=70)
    panel = build_multimodal_feature_panel(tech_df)
    # Inject all-NaN and constant columns (Pitfall 1)
    panel["profit_growth_yoy"] = np.nan
    panel["credit_growth_yoy"] = 0.0

    matured = panel[panel["fwd_ret_exec_5d"].notna()].copy()
    ens = CalibratedEnsemble3Class(decay=0.25, seed=42)
    ens.fit(matured, ref_date=matured["date"].max())

    sample = matured.tail(7).copy()
    out = ens.predict_proba_df(sample)
    assert {"prob_down", "prob_sideways", "prob_up", "pred_ML_Ensemble3C"}.issubset(out.columns)
    prob_sum = out["prob_down"] + out["prob_sideways"] + out["prob_up"]
    assert np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-5)
    assert ((out["prob_down"] >= 0.0) & (out["prob_down"] <= 1.0)).all()
    assert ((out["prob_up"] >= 0.0) & (out["prob_up"] <= 1.0)).all()
    assert np.allclose(
        out["pred_ML_Ensemble3C"].to_numpy(),
        (out["prob_up"] - out["prob_down"]).to_numpy(),
        atol=1e-6,
    )
    assert "profit_growth_yoy" not in ens.valid_cols_
    assert "credit_growth_yoy" not in ens.valid_cols_


def test_classify_conviction_tier() -> None:
    assert classify_conviction_tier(0.52, 0.25, 0.23, veto_severity="NONE") == ("HIGH", "Độ tin cậy cao")
    assert classify_conviction_tier(0.20, 0.28, 0.52, veto_severity="NONE") == ("HIGH", "Độ tin cậy cao")
    assert classify_conviction_tier(0.52, 0.25, 0.23, veto_severity="HARD_VETO") == ("CAUTIOUS", "Thận trọng (Veto)")
    assert classify_conviction_tier(0.52, 0.25, 0.23, veto_severity="SOFT_HAIRCUT")[0] == "MEDIUM"
    assert classify_conviction_tier(0.25, 0.50, 0.25, veto_severity="NONE")[0] == "CAUTIOUS"
    assert classify_conviction_tier(0.40, 0.30, 0.30, veto_severity="NONE")[0] == "MEDIUM"


def test_walk_forward_predict_strict_pit_labels() -> None:
    tech_df = _make_synthetic_tech_df(n_dates=65)
    panel = build_multimodal_feature_panel(tech_df)
    dates = sorted(panel["date"].unique())
    eval_dates = [dates[-10], dates[-5]]
    out = walk_forward_predict(panel, eval_dates=eval_dates, refit_every_days=45, decay=0.25, seed=42)
    assert not out.empty
    assert len(out) == len(eval_dates) * 7
    assert set(out["date"]).issubset(set(eval_dates))
    assert np.allclose((out["prob_down"] + out["prob_sideways"] + out["prob_up"]).to_numpy(), 1.0, atol=1e-5)
    assert len(ALL_MULTIMODAL_FEATURE_COLS) == 58


def test_calibrate_regime_3class_decision_debias_and_bear_stress() -> None:
    from src.models.ensemble_3class import calibrate_regime_3class_decision

    # 1. Structural debias shifts neutral-positive drift into HOLD in SIDEWAYS
    c_sw = calibrate_regime_3class_decision(
        score=0.05,
        p_up=0.42,
        p_sideways=0.28,
        p_down=0.30,
        regime="SIDEWAYS",
        veto_severity="NONE",
    )
    assert c_sw["score"] == pytest.approx(-0.03, abs=1e-6)
    assert c_sw["action"] == "HOLD"
    assert c_sw["prob_up"] == pytest.approx(0.42, abs=1e-4)
    assert c_sw["prob_up"] + c_sw["prob_sideways"] + c_sw["prob_down"] == pytest.approx(1.0, abs=1e-3)

    # 2. BEAR_STRESS applies base_bias + bear_shift (-0.16) and logit-shifts prob_up down / prob_down up
    c_bear = calibrate_regime_3class_decision(
        score=0.05,
        p_up=0.42,
        p_sideways=0.28,
        p_down=0.30,
        regime="BEAR_STRESS",
        veto_severity="NONE",
    )
    assert c_bear["score"] == pytest.approx(-0.11, abs=1e-6)
    assert c_bear["action"] == "REDUCE"
    assert c_bear["prob_up"] < 0.42
    assert c_bear["prob_down"] > 0.30
    assert c_bear["prob_up"] + c_bear["prob_sideways"] + c_bear["prob_down"] == pytest.approx(1.0, abs=1e-3)

    # 3. HARD_VETO never outputs BUY even for high score; weak HARD_VETO in BEAR_STRESS maps to REDUCE
    c_veto_hi = calibrate_regime_3class_decision(
        score=0.80,
        p_up=0.60,
        p_sideways=0.20,
        p_down=0.20,
        regime="BEAR_STRESS",
        veto_severity="HARD_VETO",
    )
    assert c_veto_hi["action"] == "HOLD"
    assert c_veto_hi["conviction_tier"] == "CAUTIOUS"

    c_veto_wk = calibrate_regime_3class_decision(
        score=0.05,
        p_up=0.35,
        p_sideways=0.25,
        p_down=0.40,
        regime="BEAR_STRESS",
        veto_severity="HARD_VETO",
    )
    assert c_veto_wk["score"] == pytest.approx(-0.11, abs=1e-6)
    assert c_veto_wk["action"] == "REDUCE"
    assert c_veto_wk["conviction_tier"] == "CAUTIOUS"

    # 4. Cross-sectional rank invariance within the same regime
    raw_scores = [0.35, 0.12, -0.05, 0.28]
    cal_scores = [
        calibrate_regime_3class_decision(
            score=s, p_up=0.4, p_sideways=0.2, p_down=0.4, regime="BEAR_STRESS"
        )["score"]
        for s in raw_scores
    ]
    assert np.argsort(raw_scores).tolist() == np.argsort(cal_scores).tolist()

    # 5. SIDEWAYS dominance guard (abs(cal_score) < 0.25 -> HOLD)
    c_dom_sw = calibrate_regime_3class_decision(
        score=0.20,
        p_up=0.25,
        p_sideways=0.55,
        p_down=0.20,
        regime="BULL_CALM",
        veto_severity="NONE",
    )
    assert c_dom_sw["score"] == pytest.approx(0.12, abs=1e-6)
    assert c_dom_sw["action"] == "HOLD"


def test_classify_conviction_tier_action_alignment() -> None:
    assert classify_conviction_tier(0.28, 0.14, 0.58, veto_severity="NONE", action="BUY") == (
        "CAUTIOUS",
        "Thận trọng (Tín hiệu trái chiều)",
    )
    assert classify_conviction_tier(0.58, 0.14, 0.28, veto_severity="NONE", action="REDUCE") == (
        "CAUTIOUS",
        "Thận trọng (Tín hiệu trái chiều)",
    )
    assert classify_conviction_tier(0.25, 0.17, 0.58, veto_severity="NONE", action="HOLD") == (
        "MEDIUM",
        "Trung bình",
    )
    assert classify_conviction_tier(0.58, 0.17, 0.25, veto_severity="NONE", action="BUY") == (
        "HIGH",
        "Độ tin cậy cao",
    )
    assert classify_conviction_tier(0.22, 0.18, 0.60, veto_severity="NONE", action="REDUCE") == (
        "HIGH",
        "Độ tin cậy cao",
    )
