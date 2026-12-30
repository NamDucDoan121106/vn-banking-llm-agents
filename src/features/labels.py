"""Forward return label builder aligned to the common VN-Index trading calendar.

Semantics
---------
* Features at row `(ticker, t)` are computed with `feature_timestamp=AFTER_MARKET_CLOSE_T`.
* Therefore, any realistic trade triggered by features at `t` executes at the
  next market session's open (`t + 1`) and exits at the close of `t + horizon_h`
  (holding `horizon_h` sessions, e.g. 5 sessions >= HOSE T+2.5 settlement).
* Both execution-realistic (`Open[t+1] -> Close[t+h]`) and close-to-close
  (`Close[t] -> Close[t+h]`) forward returns are recorded, along with
  `label_available_date = exit_date` for strict purge/embargo enforcement.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def build_forward_labels(
    df: pd.DataFrame,
    horizon_h: int = 5,
    price_col: str = "Close",
    open_col: str = "Open",
    vni_close_col: str = "VNI_Close",
    vni_open_col: str = "VNI_Open",
) -> pd.DataFrame:
    """Attach forward return labels without look-ahead leakage into features.

    Args:
        df: Market/feature panel containing at least `date`, `ticker`, `Open`, `Close`, `VNI_Close`.
        horizon_h: Forward holding horizon in market sessions (must be >= 1).
        price_col: Column used for exit close price (and close-to-close return).
        open_col: Column used for next-session execution entry open price.
        vni_close_col: Benchmark VN-Index close column.
        vni_open_col: Optional benchmark VN-Index open column.

    Returns:
        Copy of `df` sorted by `["ticker", "date"]` with forward target columns appended.
    """
    if horizon_h < 1:
        raise ValueError(f"horizon_h must be >= 1, got {horizon_h}")

    required = {"date", "ticker", open_col, price_col, vni_close_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if out.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate (ticker, date) rows detected in input DataFrame")

    calendar = pd.DatetimeIndex(sorted(out["date"].unique()))
    cal_pos = pd.Series(np.arange(len(calendar), dtype=int), index=calendar)

    # Map each market session t -> entry session (t+1) and exit session (t+horizon_h)
    entry_dates = pd.Series(
        [calendar[i + 1] if i + 1 < len(calendar) else pd.NaT for i in range(len(calendar))],
        index=calendar,
    )
    exit_dates = pd.Series(
        [calendar[i + horizon_h] if i + horizon_h < len(calendar) else pd.NaT for i in range(len(calendar))],
        index=calendar,
    )

    # Market benchmark forward return on the common VN-Index calendar
    vni_series = (
        out[["date", vni_close_col]]
        .drop_duplicates("date")
        .set_index("date")[vni_close_col]
        .astype(float)
        .reindex(calendar)
    )
    if vni_open_col in out.columns:
        vni_open_series = (
            out[["date", vni_open_col]]
            .drop_duplicates("date")
            .set_index("date")[vni_open_col]
            .astype(float)
            .reindex(calendar)
        )
        vni_entry = vni_open_series.shift(-1)
    else:
        vni_entry = vni_series

    vni_exit = vni_series.shift(-horizon_h)
    vni_fwd_exec = (vni_exit / vni_entry.replace(0.0, np.nan)) - 1.0
    vni_fwd_close = (vni_exit / vni_series.replace(0.0, np.nan)) - 1.0

    pieces = []
    for _, grp in out.groupby("ticker", sort=False):
        g = grp.sort_values("date").copy()
        idx_open = g.set_index("date")[open_col].astype(float).reindex(calendar)
        idx_close = g.set_index("date")[price_col].astype(float).reindex(calendar)

        entry_px = idx_open.shift(-1)
        exit_px = idx_close.shift(-horizon_h)

        fwd_exec = (exit_px / entry_px.replace(0.0, np.nan)) - 1.0
        fwd_close = (exit_px / idx_close.replace(0.0, np.nan)) - 1.0

        g["label_horizon_h"] = int(horizon_h)
        g["entry_date"] = g["date"].map(entry_dates)
        g["exit_date"] = g["date"].map(exit_dates)
        g["label_available_date"] = g["exit_date"]

        g[f"fwd_ret_exec_{horizon_h}d"] = g["date"].map(fwd_exec)
        g[f"fwd_ret_close_{horizon_h}d"] = g["date"].map(fwd_close)
        g[f"vni_fwd_ret_exec_{horizon_h}d"] = g["date"].map(vni_fwd_exec)
        g[f"vni_fwd_ret_close_{horizon_h}d"] = g["date"].map(vni_fwd_close)

        excess = g[f"fwd_ret_exec_{horizon_h}d"] - g[f"vni_fwd_ret_exec_{horizon_h}d"]
        g[f"target_excess_ret_{horizon_h}d"] = excess

        valid_ret = g[f"fwd_ret_exec_{horizon_h}d"].notna()
        valid_exc = excess.notna()
        g[f"target_up_{horizon_h}d"] = np.where(
            valid_ret, (g[f"fwd_ret_exec_{horizon_h}d"] > 0.0).astype(float), np.nan
        )
        g[f"target_outperform_{horizon_h}d"] = np.where(
            valid_exc, (excess > 0.0).astype(float), np.nan
        )
        pieces.append(g)

    result = pd.concat(pieces, ignore_index=True)
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


def assert_labels_no_overlap(
    train_df: pd.DataFrame,
    test_start_date: pd.Timestamp | str,
    label_avail_col: str = "label_available_date",
) -> None:
    """Verify that no training sample's forward label overlaps into the test period."""
    if train_df.empty:
        return
    test_start = pd.to_datetime(test_start_date).normalize()
    avail = pd.to_datetime(train_df[label_avail_col]).dt.normalize()
    if avail.isna().any():
        raise ValueError("Training set contains missing label_available_date rows")
    leaking = avail >= test_start
    if leaking.any():
        max_avail = avail[leaking].max().strftime("%Y-%m-%d")
        raise ValueError(
            f"Label overlap leakage detected: {int(leaking.sum())} training rows "
            f"have {label_avail_col} >= test_start ({test_start.strftime('%Y-%m-%d')}); "
            f"max={max_avail}"
        )


def label_true_3class(rets: pd.Series, band: float = 0.01) -> pd.Series:
    """Classify realized forward returns into DOWN / SIDEWAYS / UP using symmetric ±band."""
    arr = pd.to_numeric(rets, errors="coerce")
    return pd.Series(
        np.where(arr > band, "UP", np.where(arr < -band, "DOWN", "SIDEWAYS")),
        index=rets.index,
    )


_label_true_3class = label_true_3class
