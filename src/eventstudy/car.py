"""Market-Model Event Study (Abnormal Returns & Cumulative Abnormal Returns) on HOSE.

Estimates pre-event OLS Market Model strictly prior to the event window:
    R_{i,t} = alpha_i + beta_i * R_{VNI,t} + eps_{i,t},   t in [T_0 - est_len - gap, T_0 - gap - 1]
and evaluates `AR_{i,tau}` and `CAR_i[-w_pre, +w_post]` around verified disclosure or
corporate-action dates without look-ahead contamination.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src.utils.logger import setup_logger
from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR, ROOT_DIR, TABLES_DIR

logger = setup_logger("eventstudy_car")


def run_market_model_event_study(
    market_df: pd.DataFrame,
    events_df: pd.DataFrame,
    event_date_col: str = "event_date",
    event_type_col: str = "event_type",
    pre_days: int = 3,
    post_days: int = 5,
    estimation_sessions: int = 120,
    estimation_buffer: int = 10,
    min_estimation_obs: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-event `CAR` and cross-sectional summary t-tests by `event_type`.

    Args:
        market_df: Panel containing `date`, `ticker`, `Close`, `VNI_Close`.
        events_df: Table containing `ticker`, `event_date_col`, and optionally `event_type_col`.
        event_date_col: Event date column (mapped to first trading session `>= event_date`).
        event_type_col: Grouping label for summary statistics.
        pre_days: Event window start offset (`-pre_days` sessions).
        post_days: Event window end offset (`+post_days` sessions).
        estimation_sessions: Number of historical sessions in OLS market-model window.
        estimation_buffer: Gap sessions separating estimation window from `T_0` (>= `pre_days`).

    Returns:
        `(event_level_df, summary_by_type_df)`
    """
    mkt = market_df.copy()
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.normalize()
    calendar = pd.DatetimeIndex(sorted(mkt["date"].unique()))

    vni = (
        mkt[["date", "VNI_Close"]]
        .drop_duplicates("date")
        .set_index("date")["VNI_Close"]
        .astype(float)
        .reindex(calendar)
    )
    r_m = vni.pct_change(fill_method=None)

    stock_rets: Dict[str, pd.Series] = {}
    for ticker, grp in mkt.groupby("ticker"):
        px = grp.sort_values("date").set_index("date")["Close"].astype(float).reindex(calendar)
        stock_rets[str(ticker)] = px.pct_change(fill_method=None)

    ev_in = events_df.copy()
    ev_in[event_date_col] = pd.to_datetime(ev_in[event_date_col], errors="coerce").dt.normalize()
    if event_type_col not in ev_in.columns:
        ev_in[event_type_col] = "ALL_EVENTS"
    ev_in = ev_in.dropna(subset=["ticker", event_date_col]).reset_index(drop=True)

    gap = max(estimation_buffer, pre_days + 1)
    event_rows: List[Dict[str, Any]] = []

    for _, ev in ev_in.iterrows():
        ticker = str(ev["ticker"])
        if ticker not in stock_rets:
            continue
        raw_dt = ev[event_date_col]
        pos = int(np.searchsorted(calendar, raw_dt))
        if pos >= len(calendar) or pos - gap - estimation_sessions < 0 or pos + post_days >= len(calendar):
            continue

        r_i = stock_rets[ticker]
        est_slice = slice(pos - gap - estimation_sessions, pos - gap)
        y_est = r_i.iloc[est_slice].to_numpy(dtype=float)
        x_est = r_m.iloc[est_slice].to_numpy(dtype=float)
        valid = np.isfinite(y_est) & np.isfinite(x_est)
        if int(valid.sum()) < min_estimation_obs:
            continue

        yv = y_est[valid]
        xv = x_est[valid]
        x_mean = float(np.mean(xv))
        y_mean = float(np.mean(yv))
        denom = float(np.sum((xv - x_mean) ** 2))
        beta = float(np.sum((xv - x_mean) * (yv - y_mean)) / denom) if denom > 1e-12 else 1.0
        alpha = y_mean - beta * x_mean
        resid = yv - (alpha + beta * xv)
        sigma_eps = float(np.std(resid, ddof=2)) if len(yv) > 2 else np.nan

        win_slice = slice(pos - pre_days, pos + post_days + 1)
        y_win = r_i.iloc[win_slice].to_numpy(dtype=float)
        x_win = r_m.iloc[win_slice].to_numpy(dtype=float)
        if not (np.isfinite(y_win).all() and np.isfinite(x_win).all()):
            continue

        ar = y_win - (alpha + beta * x_win)
        car_full = float(np.sum(ar))
        car_post = float(np.sum(ar[pre_days:]))  # [0, +post_days]
        win_len = pre_days + post_days + 1
        scar = car_full / (sigma_eps * np.sqrt(win_len)) if (np.isfinite(sigma_eps) and sigma_eps > 1e-12) else np.nan

        event_rows.append({
            "ticker": ticker,
            "event_type": str(ev[event_type_col]),
            "raw_event_date": raw_dt.strftime("%Y-%m-%d"),
            "event_session_t0": calendar[pos].strftime("%Y-%m-%d"),
            "alpha": alpha,
            "beta": beta,
            "ar_t0": float(ar[pre_days]),
            f"car_0_to_{post_days}": car_post,
            f"car_m{pre_days}_to_p{post_days}": car_full,
            "scar": scar,
        })

    event_df = pd.DataFrame(event_rows)
    if event_df.empty:
        return event_df, pd.DataFrame()

    car_col = f"car_m{pre_days}_to_p{post_days}"
    post_col = f"car_0_to_{post_days}"
    summary_rows: List[Dict[str, Any]] = []
    for etype, grp in event_df.groupby("event_type"):
        vals = grp[car_col].dropna().to_numpy(dtype=float)
        post_vals = grp[post_col].dropna().to_numpy(dtype=float)
        n = len(vals)
        mean_car = float(np.mean(vals)) if n > 0 else np.nan
        std_car = float(np.std(vals, ddof=1)) if n > 1 else np.nan
        t_stat = (mean_car / (std_car / np.sqrt(n))) if (n > 1 and std_car > 1e-12) else np.nan
        p_val = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=n - 1))) if np.isfinite(t_stat) else np.nan
        summary_rows.append({
            "event_type": etype,
            "n_events": int(n),
            "mean_ar_t0": float(grp["ar_t0"].mean()),
            f"mean_{post_col}": float(np.mean(post_vals)) if len(post_vals) > 0 else np.nan,
            f"mean_{car_col}": mean_car,
            "positive_car_ratio": float((vals > 0).mean()) if n > 0 else np.nan,
            "t_stat": t_stat,
            "p_value_two_sided": p_val,
        })

    return event_df, pd.DataFrame(summary_rows)


def run_disclosure_event_study_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Event Study on Stage 3 verified official BCTC disclosure dates."""
    mkt = pd.read_parquet(RESEARCH_DATA_DIR / "market_merged.parquet")
    reg_path = ROOT_DIR / "NCKH_DISCLOSURE_VERIFICATION_STAGE3" / "financial_disclosure_evidence_register_stage3.csv"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing Stage 3 disclosure register: {reg_path}")

    reg = pd.read_csv(reg_path)
    dated = reg[reg["publication_date_evidence"].notna() & (reg["publication_date_evidence"].astype(str).str.strip() != "")].copy()
    dated["event_date"] = pd.to_datetime(dated["publication_date_evidence"]).dt.normalize()
    dated["event_type"] = "OFFICIAL_BCTC_DISCLOSURE"

    ev_df, sum_df = run_market_model_event_study(
        market_df=mkt,
        events_df=dated,
        event_date_col="event_date",
        event_type_col="event_type",
        pre_days=3,
        post_days=5,
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ev_df.to_csv(TABLES_DIR / "event_study_bctc_disclosures.csv", index=False, encoding="utf-8-sig")
    sum_df.to_csv(TABLES_DIR / "event_study_summary.csv", index=False, encoding="utf-8-sig")
    logger.info(f"Saved Event Study results: {len(ev_df)} verified BCTC events")
    return ev_df, sum_df


if __name__ == "__main__":
    ev_df, sum_df = run_disclosure_event_study_pipeline()
    print("\n=== BCTC DISCLOSURE EVENT STUDY SUMMARY ===")
    print(sum_df.to_string(index=False))
