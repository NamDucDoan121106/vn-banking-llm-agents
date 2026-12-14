import numpy as np
import pandas as pd
import pytest

from src.features.technical import build_technical_features, _wilder_average


def make_market_data(n=260, tickers=("VCB", "ACB")):
    dates = pd.bdate_range("2024-01-02", periods=n)
    x = np.arange(n, dtype=float)
    vni_close = 1200.0 + 0.25 * x + 2.0 * np.sin(x / 9.0)
    vni_ret = pd.Series(vni_close).pct_change(fill_method=None).to_numpy()
    rows = []
    for j, ticker in enumerate(tickers):
        close = 20.0 + 0.04 * x + 0.4 * np.sin((x + j) / 7.0)
        ticker_dates = dates
        keep = np.ones(n, dtype=bool)
        if ticker == "ACB":
            keep[100:105] = False  # simulate the five-session gap
        for i in np.flatnonzero(keep):
            c = close[i]
            rows.append({
                "date": dates[i],
                "ticker": ticker,
                "group": "state_owned" if ticker == "VCB" else "private",
                "Open": c * 0.999,
                "High": c * 1.01,
                "Low": c * 0.99,
                "Close": c,
                "Adj Close": np.nan,
                "Volume": 1_000_000 + int(x[i]) * 1_000,
                "VNI_Open": vni_close[i] * 0.999,
                "VNI_High": vni_close[i] * 1.01,
                "VNI_Low": vni_close[i] * 0.99,
                "VNI_Close": vni_close[i],
                "VNI_Volume": 500_000_000,
                "VNI_ret": vni_ret[i],
                # Legacy `data_source` is the VN-Index source, not the stock source.
                "data_source": "KBS",
            })
    return pd.DataFrame(rows)


def test_v11_creates_features_and_keeps_provenance_separate():
    source = make_market_data()
    result = build_technical_features(source)

    assert len(result) == len(source)
    assert result["technical_feature_version"].eq("1.1.0").all()
    assert result["research_status"].eq("EXPLORATORY_ONLY").all()
    assert result["vni_data_source"].eq("KBS").all()
    assert result["stock_data_source"].eq("LEGACY_SOURCE_UNRECORDED").all()

    required = {
        "ret_1d", "momentum_5d", "momentum_20d", "volatility_20d_ann",
        "rsi_14", "macd_hist", "atr_14_pct", "vni_momentum_20d",
        "beta_60d", "correlation_60d", "relative_strength_20d",
    }
    assert required.issubset(result.columns)
    assert result["rsi_14"].dropna().between(0, 100).all()


def test_vni_features_are_identical_for_all_tickers_on_same_date():
    result = build_technical_features(make_market_data())
    for col in ["vni_momentum_5d", "vni_momentum_20d", "vni_volatility_20d_ann"]:
        assert (result.groupby("date")[col].nunique(dropna=False) <= 1).all()


def test_gap_does_not_create_mismatched_one_day_stock_return():
    source = make_market_data()
    result = build_technical_features(source)
    acb = result[result["ticker"] == "ACB"].sort_values("date").reset_index(drop=True)
    # First ACB quote after the 5-session gap: daily return must be missing,
    # because no quote exists for the immediately preceding market session.
    gap_end = pd.Timestamp("2024-01-02") + pd.offsets.BDay(105)
    row = acb[acb["date"] == gap_end]
    if not row.empty:
        assert row["ret_1d"].isna().all()


def test_future_changes_do_not_change_past_features():
    source = make_market_data(n=260, tickers=("VCB",))
    baseline = build_technical_features(source)
    cutoff_date = source.iloc[120]["date"]
    altered = source.copy()
    altered.loc[altered["date"] > cutoff_date, ["Open", "High", "Low", "Close"]] *= 1.5
    altered.loc[altered["date"] > cutoff_date, "Volume"] *= 2
    changed = build_technical_features(altered)

    cols = ["momentum_5d", "volatility_20d_ann", "rsi_14", "macd_hist", "atr_14_pct", "beta_60d"]
    a = baseline[baseline["date"] == cutoff_date].iloc[0]
    b = changed[changed["date"] == cutoff_date].iloc[0]
    for col in cols:
        if pd.isna(a[col]):
            assert pd.isna(b[col])
        else:
            assert np.isclose(a[col], b[col])


def test_rejects_duplicate_ticker_date():
    source = make_market_data(n=30, tickers=("VCB",))
    source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate ticker/date"):
        build_technical_features(source)


def test_rejects_invalid_ohlc():
    source = make_market_data(n=30, tickers=("VCB",))
    source.loc[10, "High"] = source.loc[10, "Close"] * 0.9
    with pytest.raises(ValueError, match="Invalid OHLC bounds"):
        build_technical_features(source)


def test_wilder_average_uses_sma_seed_then_recursive_update():
    x = pd.Series([1.0] * 14 + [2.0, 2.0])
    result = _wilder_average(x, 14)
    assert np.isclose(result.iloc[13], 1.0)
    assert np.isclose(result.iloc[14], (13 * 1.0 + 2.0) / 14)
    assert np.isclose(result.iloc[15], (13 * result.iloc[14] + 2.0) / 14)
