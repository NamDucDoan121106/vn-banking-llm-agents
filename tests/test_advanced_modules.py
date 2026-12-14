"""Unit tests for VNStock 5/6 adapter, econometric significance, event study, and Track B PIT."""

import numpy as np
import pandas as pd
import pytest

from src.data.vnstock_adapter import (
    VNStockAdapter,
    VNStockRuntimeInfo,
    is_placeholder_secret,
)
from src.eventstudy.car import run_market_model_event_study
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.reporting.significance import (
    block_bootstrap_sharpe_test,
    compute_regime_attribution,
    newey_west_active_return_test,
)


def test_placeholder_secret_detection():
    assert is_placeholder_secret(None) is True
    assert is_placeholder_secret("") is True
    assert is_placeholder_secret("your_gemini_api_key_here") is True
    assert is_placeholder_secret("vnstock_real_token_1234567890abcdef") is False


def test_vnstock_adapter_v5_and_v6_resolution(monkeypatch):
    rt_v5 = VNStockRuntimeInfo(installed=True, version="5.2.1", major_generation=5, available_v6_providers=())
    adapter_v5 = VNStockAdapter(runtime=rt_v5)
    assert adapter_v5.resolve_ohlcv_source("kbs") == "kbs"
    assert adapter_v5.resolve_fundamental_source() is None

    # v6 without credentials raises clear RuntimeError
    monkeypatch.setenv("SSI_API_KEY", "")
    monkeypatch.setenv("SSI_API_SECRET", "")
    rt_v6_empty = VNStockRuntimeInfo(installed=True, version="6.0.3", major_generation=6, available_v6_providers=())
    adapter_v6_empty = VNStockAdapter(runtime=rt_v6_empty)
    with pytest.raises(RuntimeError, match="ngừng hỗ trợ"):
        adapter_v6_empty.resolve_ohlcv_source("kbs")

    # v6 with SSI credentials maps legacy 'kbs' -> 'ssi'
    monkeypatch.setenv("SSI_API_KEY", "ssi_valid_key_123456")
    monkeypatch.setenv("SSI_API_SECRET", "ssi_valid_secret_123456")
    rt_v6_ssi = VNStockRuntimeInfo(installed=True, version="6.0.3", major_generation=6, available_v6_providers=("ssi",))
    adapter_v6_ssi = VNStockAdapter(runtime=rt_v6_ssi)
    assert adapter_v6_ssi.resolve_ohlcv_source("kbs") == "ssi"


def test_newey_west_and_block_bootstrap_significance():
    rng = np.random.default_rng(42)
    bmk = rng.normal(0.0003, 0.012, size=300)
    strat = bmk + 0.0012 + rng.normal(0.0, 0.004, size=300)

    nw = newey_west_active_return_test(strat, bmk, max_lags=5)
    assert nw["n_obs"] == 300
    assert nw["ann_active_return"] > 0.10
    assert nw["nw_t_stat"] > 2.0
    assert nw["nw_p_value_two_sided"] < 0.05

    boot = block_bootstrap_sharpe_test(strat, bmk, block_size=5, n_boot=400, seed=42)
    assert boot["delta_sharpe"] > 0.5
    assert boot["ci95_low"] > 0.0


def test_regime_attribution_table():
    dates = pd.bdate_range("2025-01-02", periods=20)
    daily_nav = pd.DataFrame({
        "date": dates,
        "portfolio_ret": np.full(20, 0.002),
        "vni_ret": np.full(20, 0.001),
        "equity_weight": np.where(np.arange(20) < 10, 1.0, 0.25),
    })
    reg_df = pd.DataFrame({
        "date": dates,
        "market_regime": ["BULL_CALM"] * 10 + ["BEAR_STRESS"] * 10,
    })
    attr = compute_regime_attribution(daily_nav, reg_df, "TestStrat")
    assert set(attr["market_regime"]) == {"BULL_CALM", "BEAR_STRESS"}
    bear_row = attr[attr["market_regime"] == "BEAR_STRESS"].iloc[0]
    assert bear_row["avg_equity_exposure"] == pytest.approx(0.25)


def test_market_model_event_study_detects_positive_jump():
    dates = pd.bdate_range("2024-01-02", periods=180)
    rng = np.random.default_rng(7)
    r_m = rng.normal(0.0004, 0.01, size=180)
    r_i = 0.8 * r_m + rng.normal(0.0, 0.003, size=180)
    # Inject +4% positive abnormal jump on event index 150
    r_i[150] += 0.04

    vni_px = 1200.0 * np.cumprod(1.0 + r_m)
    stk_px = 50.0 * np.cumprod(1.0 + r_i)

    mkt = pd.DataFrame({
        "date": dates,
        "ticker": "VCB",
        "Close": stk_px,
        "VNI_Close": vni_px,
    })
    events = pd.DataFrame([{
        "ticker": "VCB",
        "event_date": dates[150],
        "event_type": "OFFICIAL_BCTC_DISCLOSURE",
    }])
    ev_df, sum_df = run_market_model_event_study(mkt, events, pre_days=2, post_days=3)
    assert len(ev_df) == 1
    assert ev_df["ar_t0"].iloc[0] > 0.03
    assert sum_df["mean_car_m2_to_p3"].iloc[0] > 0.02


def test_track_b_strict_pit_uses_strictly_next_market_session(tmp_path):
    cal = pd.DatetimeIndex(pd.bdate_range("2025-10-15", periods=20))
    v12_fake = pd.DataFrame([
        {
            "ticker": "TCB",
            "fiscal_period": "2025-Q3",
            "available_date": pd.Timestamp("2025-11-14"),
            "roe_ttm": 0.18,
            "nim_ttm": 0.038,
            "cir_proxy": 0.32,
            "profit_growth_yoy": 0.15,
        },
        {
            "ticker": "ACB",
            "fiscal_period": "2025-Q3",
            "available_date": pd.Timestamp("2025-11-14"),
            "roe_ttm": 0.21,
            "nim_ttm": 0.039,
            "cir_proxy": 0.33,
            "profit_growth_yoy": 0.12,
        },
    ])
    reg_fake = pd.DataFrame([
        {
            "ticker": "TCB",
            "fiscal_period": "2025-Q3",
            "publication_date_evidence": "2025-10-21",
            "date_evidence_level": "OFFICIAL_RELEASE_DATE_CONFIRMED",
            "official_date_recorded": True,
        },
        {
            "ticker": "ACB",
            "fiscal_period": "2025-Q3",
            "publication_date_evidence": "",
            "date_evidence_level": "PENDING",
            "official_date_recorded": False,
        },
    ])
    p_v12 = tmp_path / "v12.parquet"
    p_reg = tmp_path / "reg.csv"
    v12_fake.to_parquet(p_v12, index=False)
    reg_fake.to_csv(p_reg, index=False)

    strict_df, sens_df = build_track_b_pit_fundamental_tables(p_v12, p_reg, market_calendar=cal)
    tcb_row = strict_df[strict_df["ticker"] == "TCB"].iloc[0]
    acb_row = strict_df[strict_df["ticker"] == "ACB"].iloc[0]

    assert bool(tcb_row["pit_eligible"]) is True
    assert tcb_row["available_date"] == pd.Timestamp("2025-10-22")  # strictly after 2025-10-21!
    assert bool(acb_row["pit_eligible"]) is False
    assert pd.isna(acb_row["available_date"])
    assert bool(sens_df[sens_df["ticker"] == "ACB"].iloc[0]["pit_eligible"]) is True
