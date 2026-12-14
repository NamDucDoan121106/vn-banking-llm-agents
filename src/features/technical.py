"""Backward-looking technical and market features for the banking-stock study.

Input (default): data/research/market_merged.parquet
Output (default): data/research/technical_features_v1_1.parquet

Important semantics
-------------------
* All indicators use data available on or before the row's market close.
* `feature_timestamp=AFTER_MARKET_CLOSE_T`; use these features only for a
  decision after close on t, or from t+1 onward.
* Stock and VN-Index source provenance are kept separately.
* Legacy `data_source` in market_merged is interpreted as VN-Index provenance
  only. It is NOT copied into stock_data_source.
* Daily stock returns, realized volatility, beta and correlation are aligned
  to the common VN-Index trading calendar. This prevents an ACB observation
  after its listing-transfer gap from being paired with a one-day VN-Index
  return when the stock return spans multiple sessions.
* The source-specific corporate-action adjustment methodology has not been
  independently reconciled. Output remains exploratory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR

REQUIRED_COLUMNS = {
    "date", "ticker", "Open", "High", "Low", "Close", "Volume",
    "VNI_Close", "VNI_ret",
}
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
NUMERIC_COLUMNS = PRICE_COLUMNS + ["Volume", "VNI_Close", "VNI_ret"]
SOURCE_UNKNOWN = "LEGACY_SOURCE_UNRECORDED"


def _normalize_dates(values: pd.Series) -> pd.Series:
    """Normalize date/time values to naive Vietnam-local calendar dates."""
    dates = pd.to_datetime(values, errors="coerce")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
    return dates.dt.normalize()


def _rsi_wilder(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI using recursive averages of gains and losses."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(
        alpha=1.0 / window, adjust=False, min_periods=window
    ).mean()
    avg_loss = loss.ewm(
        alpha=1.0 / window, adjust=False, min_periods=window
    ).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return result.clip(0.0, 100.0)


def _wilder_average(values: pd.Series, window: int) -> pd.Series:
    """Wilder smoothing with an SMA seed and alpha=1/window thereafter.

    The seed is the first `window` non-missing observations. Missing values do
    not update the recursive average and remain missing in the output row.
    """
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    valid_positions = np.flatnonzero(np.isfinite(arr))
    if len(valid_positions) < window:
        return pd.Series(out, index=values.index, dtype=float)

    seed_positions = valid_positions[:window]
    seed_end = int(seed_positions[-1])
    previous = float(np.mean(arr[seed_positions]))
    out[seed_end] = previous

    for i in range(seed_end + 1, len(arr)):
        current = arr[i]
        if np.isfinite(current):
            previous = ((window - 1) * previous + current) / window
            out[i] = previous
        # For a missing observation, leave the output missing but retain the
        # previous smoothed value for the next valid observation.
    return pd.Series(out, index=values.index, dtype=float)


def _prepare_market_calendar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Build one verified VN-Index row per common market date."""
    check_cols = ["VNI_Close", "VNI_ret"]
    consistency = df.groupby("date")[check_cols].nunique(dropna=False)
    bad_dates = consistency[(consistency > 1).any(axis=1)]
    if not bad_dates.empty:
        raise ValueError(
            "VN-Index fields differ across tickers for the same dates: "
            f"{bad_dates.index[:10].tolist()}"
        )

    market = (
        df[["date", "VNI_Close", "VNI_ret"]]
        .drop_duplicates("date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    market["VNI_Close"] = pd.to_numeric(market["VNI_Close"], errors="coerce")
    market["VNI_ret"] = pd.to_numeric(market["VNI_ret"], errors="coerce")

    if market["VNI_Close"].isna().any() or (market["VNI_Close"] <= 0).any():
        raise ValueError("VN-Index Close contains missing or non-positive values")

    # Recompute market return from the actual index Close series. Compare with
    # the supplied return to catch a misaligned or stale VNI_ret column.
    market["_vni_ret_recomputed"] = market["VNI_Close"].pct_change(fill_method=None)
    supplied = market["VNI_ret"]
    recomputed = market["_vni_ret_recomputed"]
    comparable = supplied.notna() & recomputed.notna()
    if comparable.any() and not np.allclose(
        supplied.loc[comparable].to_numpy(dtype=float),
        recomputed.loc[comparable].to_numpy(dtype=float),
        rtol=1e-5,
        atol=1e-8,
    ):
        max_diff = float(
            (supplied.loc[comparable] - recomputed.loc[comparable]).abs().max()
        )
        raise ValueError(
            "VNI_ret is inconsistent with VNI_Close; "
            f"maximum absolute difference={max_diff:.8g}"
        )

    market["market_ret"] = recomputed
    calendar = pd.DatetimeIndex(market["date"])
    return market, calendar


def _add_market_features(market: pd.DataFrame) -> pd.DataFrame:
    """Calculate index-level features once on the actual VN-Index calendar."""
    m = market.copy().sort_values("date").reset_index(drop=True)
    close = m["VNI_Close"].astype(float)
    ret = m["market_ret"].astype(float)

    for window in (5, 20):
        m[f"vni_momentum_{window}d"] = close / close.shift(window) - 1.0

    m["vni_volatility_20d_ann"] = (
        ret.rolling(window=20, min_periods=20).std(ddof=1) * np.sqrt(252.0)
    )
    return m[[
        "date", "vni_momentum_5d", "vni_momentum_20d",
        "vni_volatility_20d_ann", "market_ret",
    ]]


def _add_ticker_features(
    group: pd.DataFrame,
    market_features: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Add stock-level indicators and calendar-aligned market risk features."""
    g = group.sort_values("date").copy().reset_index(drop=True)
    close = g["Close"].astype(float)
    high = g["High"].astype(float)
    low = g["Low"].astype(float)
    volume = g["Volume"].astype(float)

    # Align each bank to the complete VN-Index session calendar. Missing stock
    # quotes stay NaN; no forward fill is performed.
    close_calendar = pd.Series(
        g.set_index("date")["Close"].astype(float),
        index=g["date"],
    ).reindex(calendar)
    stock_ret_calendar = close_calendar.pct_change(fill_method=None)
    stock_log_ret_calendar = np.log(close_calendar).diff()

    # Map calendar-aligned daily returns back to the ticker's observed dates.
    g["ret_1d"] = g["date"].map(stock_ret_calendar)
    g["log_ret_1d"] = g["date"].map(stock_log_ret_calendar)

    # Momentum uses exactly N common market sessions, not N ticker rows.
    for window in (5, 10, 20, 60):
        mom_calendar = close_calendar / close_calendar.shift(window) - 1.0
        g[f"momentum_{window}d"] = g["date"].map(mom_calendar)

    # Realized volatility uses synchronized one-session stock returns.
    for window in (5, 10, 20, 60):
        vol_calendar = (
            stock_ret_calendar.rolling(window=window, min_periods=window).std(ddof=1)
            * np.sqrt(252.0)
        )
        g[f"volatility_{window}d_ann"] = g["date"].map(vol_calendar)

    # Moving averages use the stock's own observed trading bars.
    for window in (5, 10, 20, 50, 200):
        sma = close.rolling(window=window, min_periods=window).mean()
        g[f"close_to_sma_{window}d"] = close / sma.replace(0.0, np.nan) - 1.0

    # MACD (12, 26, 9), standard EMA definition.
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    g["macd"] = ema12 - ema26
    g["macd_signal"] = g["macd"].ewm(
        span=9, adjust=False, min_periods=9
    ).mean()
    g["macd_hist"] = g["macd"] - g["macd_signal"]
    g["rsi_14"] = _rsi_wilder(close, 14)

    # Volume (stock-observation windows).
    vol_mean20 = volume.rolling(window=20, min_periods=20).mean()
    vol_std20 = volume.rolling(window=20, min_periods=20).std(ddof=1)
    g["volume_to_sma_20d"] = volume / vol_mean20.replace(0.0, np.nan)
    g["volume_zscore_20d"] = (volume - vol_mean20) / vol_std20.replace(0.0, np.nan)
    g["log_volume_change_1d"] = np.log1p(volume).diff()

    # True Range: do not compare across a multi-session gap. For a row with
    # no preceding-session quote, retain the observable high-low range only.
    previous_market_date = pd.Series(calendar[:-1], index=calendar[1:])
    expected_previous = g["date"].map(previous_market_date)
    observed_previous = g["date"].shift(1)
    consecutive = observed_previous.eq(expected_previous)
    previous_close = close.shift(1).where(consecutive)

    true_range = pd.concat(
        [
            (high - low),
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=True)
    atr = _wilder_average(true_range, 14)
    g["atr_14_pct"] = atr / close.replace(0.0, np.nan)
    g["intraday_range_pct"] = (high - low) / close.replace(0.0, np.nan)
    g["close_location_in_range"] = (
        (close - low) / (high - low).replace(0.0, np.nan)
    )

    # Bollinger Bands (20, 2 standard deviations, population std).
    mid = close.rolling(window=20, min_periods=20).mean()
    std = close.rolling(window=20, min_periods=20).std(ddof=0)
    upper = mid + 2.0 * std
    lower = mid - 2.0 * std
    band_range = (upper - lower).replace(0.0, np.nan)
    g["bollinger_width_20d"] = (upper - lower) / mid.replace(0.0, np.nan)
    g["bollinger_pct_b_20d"] = (close - lower) / band_range

    # Attach market-level signals computed once from the complete index series.
    g = g.merge(market_features, on="date", how="left", validate="many_to_one")
    g["VNI_ret"] = g["market_ret"]
    g = g.drop(columns=["market_ret"])

    # Relative strength compares stock and index over the same 20 market sessions.
    g["relative_strength_20d"] = (
        g["momentum_20d"] - g["vni_momentum_20d"]
    )

    # Beta and correlation use synchronized daily returns on the full market
    # calendar. ACB's listing-transition gap is therefore not a multi-day stock
    # return paired with a one-day index return.
    stock_ret_aligned = stock_ret_calendar.reindex(calendar)
    market_ret_aligned = pd.Series(
        market_features.set_index("date")["market_ret"], index=calendar
    )
    covariance = stock_ret_aligned.rolling(
        window=60, min_periods=60
    ).cov(market_ret_aligned)
    market_variance = market_ret_aligned.rolling(
        window=60, min_periods=60
    ).var(ddof=1)
    beta_calendar = covariance / market_variance.replace(0.0, np.nan)
    corr_calendar = stock_ret_aligned.rolling(
        window=60, min_periods=60
    ).corr(market_ret_aligned)

    g["beta_60d"] = g["date"].map(beta_calendar)
    g["correlation_60d"] = g["date"].map(corr_calendar)
    return g


def build_technical_features(market_df: pd.DataFrame) -> pd.DataFrame:
    """Build one row per ticker/date with source and calendar provenance."""
    missing = REQUIRED_COLUMNS - set(market_df.columns)
    if missing:
        raise ValueError(f"market_merged is missing columns: {sorted(missing)}")

    df = market_df.copy()
    df["date"] = _normalize_dates(df["date"])
    if df["date"].isna().any():
        raise ValueError("Invalid dates found in market data")
    if df["ticker"].isna().any():
        raise ValueError("Missing ticker values")
    if df.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date rows found")

    # Backward-compatible interpretation of the previous merged schema:
    # `data_source` came from VN-Index and was repeated across seven tickers.
    if "vni_data_source" not in df.columns:
        if "data_source" in df.columns:
            df = df.rename(columns={"data_source": "vni_data_source"})
        else:
            df["vni_data_source"] = "VNINDEX_SOURCE_UNRECORDED"

    # The legacy ohlcv_long has no stock-source field. Never infer stock source
    # from the VN-Index `data_source` column.
    if "stock_data_source" not in df.columns:
        df["stock_data_source"] = SOURCE_UNKNOWN
    df["stock_data_source"] = df["stock_data_source"].fillna(SOURCE_UNKNOWN).astype(str)
    df["vni_data_source"] = df["vni_data_source"].fillna("VNINDEX_SOURCE_UNRECORDED").astype(str)

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    core = PRICE_COLUMNS + ["Volume", "VNI_Close"]
    if df[core].isna().any().any():
        raise ValueError("Missing OHLCV or VNI_Close values")
    if not np.isfinite(df[core].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite OHLCV or VNI_Close values")
    if (df[PRICE_COLUMNS + ["VNI_Close"]] <= 0).any().any():
        raise ValueError("Prices and VNI_Close must be positive")
    if (df["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")

    ohlc_max = df[["Open", "Close", "Low"]].max(axis=1)
    ohlc_min = df[["Open", "Close"]].min(axis=1)
    invalid_ohlc = (
        (df["High"] < ohlc_max)
        | (df["Low"] > ohlc_min)
        | (df["High"] < df["Low"])
    )
    if invalid_ohlc.any():
        sample = df.loc[
            invalid_ohlc,
            ["date", "ticker", "Open", "High", "Low", "Close"],
        ].head(10)
        raise ValueError(
            "Invalid OHLC bounds detected:\n" + sample.to_string(index=False)
        )

    market, calendar = _prepare_market_calendar(df)
    market_features = _add_market_features(market)

    # All per-date index features must be identical across ticker rows.
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    pieces = [
        _add_ticker_features(group, market_features, calendar)
        for _, group in df.groupby("ticker", sort=False)
    ]
    result = pd.concat(pieces, ignore_index=True)

    result["feature_timestamp"] = "AFTER_MARKET_CLOSE_T"
    known_stock_source = result["stock_data_source"].ne(SOURCE_UNKNOWN)
    result["price_basis_status"] = np.where(
        known_stock_source,
        "SOURCE_KNOWN_ADJUSTMENT_NOT_INDEPENDENTLY_RECONCILED",
        "STOCK_SOURCE_UNRECORDED_ADJUSTMENT_NOT_INDEPENDENTLY_RECONCILED",
    )
    result["research_status"] = "EXPLORATORY_ONLY"
    result["technical_feature_version"] = "1.1.0"
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


def run_technical_feature_pipeline(
    input_path: Path | None = None,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Load market_merged and save v1.1 features without silent overwrite."""
    source = Path(input_path) if input_path else RESEARCH_DATA_DIR / "market_merged.parquet"
    target = Path(output_path) if output_path else (
        RESEARCH_DATA_DIR / "technical_features_v1_1.parquet"
    )

    if not source.is_file():
        raise FileNotFoundError(f"Missing input dataset: {source}")
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {target}. Use --overwrite only after reviewing it."
        )

    market_df = pd.read_parquet(source)
    features = build_technical_features(market_df)

    target.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    temp_target = target.with_name(f"{target.stem}.tmp{target.suffix}")
    features.to_parquet(temp_target, index=False)
    temp_target.replace(target)

    source_summary = (
        features.groupby(["stock_data_source", "vni_data_source"], dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    source_summary.to_csv(
        QUALITY_DIR / "technical_source_provenance_v1_1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    feature_cols = [
        c for c in features.columns
        if c not in market_df.columns
        and c not in {
            "feature_timestamp", "price_basis_status", "research_status",
            "technical_feature_version", "stock_data_source", "vni_data_source",
        }
    ]
    summary = features.groupby("ticker").agg(
        rows=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    ).reset_index()
    missing_cells = (
        features.assign(_missing_cells=features[feature_cols].isna().sum(axis=1))
        .groupby("ticker")[["_missing_cells"]].sum()
        .reset_index()
    )
    summary = summary.merge(missing_cells, on="ticker", how="left", validate="one_to_one")
    summary = summary.rename(columns={"_missing_cells": "missing_feature_cells"})
    summary.to_csv(
        QUALITY_DIR / "technical_feature_coverage_v1_1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n=== TECHNICAL FEATURE V1.1 SUMMARY ===")
    print("Rows:", len(features))
    print("Banks:", features["ticker"].nunique())
    print("Feature columns:", len(feature_cols))
    print("Versions:", features["technical_feature_version"].value_counts().to_dict())
    print("Stock source summary:")
    print(features["stock_data_source"].value_counts(dropna=False).to_string())
    print("VN-Index source summary:")
    print(features["vni_data_source"].value_counts(dropna=False).to_string())
    print(summary.to_string(index=False))
    print("Feature timing: after close t; use from t+1 onward")
    print("Price adjustment: not independently reconciled; exploratory only")
    print("Saved:", target)
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build technical features v1.1.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run_technical_feature_pipeline(args.input, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
