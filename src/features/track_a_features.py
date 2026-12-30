"""Scale-invariant technical & same-session cross-sectional features for Track A / 3-class models."""

from __future__ import annotations

import numpy as np
import pandas as pd

TECH_FEATURE_COLS = [
    "ret_1d",
    "momentum_5d",
    "momentum_10d",
    "momentum_20d",
    "momentum_60d",
    "volatility_5d_ann",
    "volatility_10d_ann",
    "volatility_20d_ann",
    "volatility_60d_ann",
    "close_to_sma_5d",
    "close_to_sma_10d",
    "close_to_sma_20d",
    "close_to_sma_50d",
    "close_to_sma_200d",
    "macd_pct",
    "macd_signal_pct",
    "macd_hist_pct",
    "rsi_14",
    "volume_to_sma_20d",
    "volume_zscore_20d",
    "log_volume_change_1d",
    "atr_14_pct",
    "intraday_range_pct",
    "close_location_in_range",
    "bollinger_width_20d",
    "bollinger_pct_b_20d",
    "vni_momentum_5d",
    "vni_momentum_20d",
    "vni_volatility_20d_ann",
    "relative_strength_20d",
    "beta_60d",
    "correlation_60d",
    "is_state_owned",
    "cs_ret_1d",
    "cs_close_to_sma_20d",
    "cs_rsi_14",
]


def prepare_track_a_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create scale-invariant & same-session cross-sectional Z-score features (zero look-ahead)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    close_safe = out["Close"].astype(float).replace(0.0, np.nan)
    out["macd_pct"] = out["macd"].astype(float) / close_safe
    out["macd_signal_pct"] = out["macd_signal"].astype(float) / close_safe
    out["macd_hist_pct"] = out["macd_hist"].astype(float) / close_safe
    if "group" in out.columns:
        out["is_state_owned"] = (out["group"].astype(str) == "state_owned").astype(float)
    else:
        out["is_state_owned"] = 0.0

    # Compact same-session cross-sectional Z-scores (zero look-ahead) preserving level timing signals
    grouped = out.groupby("date", sort=False)
    for col in ("ret_1d", "close_to_sma_20d", "rsi_14"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals
            mean_t = grouped[col].transform("mean")
            std_t = grouped[col].transform(lambda s: s.std(ddof=0))
            cs_z = (vals - mean_t) / std_t.replace(0.0, np.nan)
            out[f"cs_{col}"] = cs_z.clip(-3.0, 3.0).fillna(0.0)
        else:
            out[f"cs_{col}"] = 0.0
    return out
