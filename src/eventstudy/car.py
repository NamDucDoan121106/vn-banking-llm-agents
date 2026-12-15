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
from src.utils.paths import FIGURES_DIR, QUALITY_DIR, RESEARCH_DATA_DIR, ROOT_DIR, TABLES_DIR

logger = setup_logger("eventstudy_car")


def _compute_event_records(
    market_df: pd.DataFrame,
    events_df: pd.DataFrame,
    event_date_col: str = "event_date",
    event_type_col: str = "event_type",
    pre_days: int = 3,
    post_days: int = 5,
    estimation_sessions: int = 120,
    estimation_buffer: int = 10,
    min_estimation_obs: int = 60,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """Shared OLS market-model estimator returning event dicts and daily `AR(tau)` arrays."""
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
    ar_paths: List[np.ndarray] = []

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
        car_post = float(np.sum(ar[pre_days:]))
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
        ar_paths.append(ar)

    return event_rows, ar_paths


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
    """Compute per-event `CAR` and cross-sectional summary t-tests by `event_type`."""
    event_rows, _ = _compute_event_records(
        market_df=market_df,
        events_df=events_df,
        event_date_col=event_date_col,
        event_type_col=event_type_col,
        pre_days=pre_days,
        post_days=post_days,
        estimation_sessions=estimation_sessions,
        estimation_buffer=estimation_buffer,
        min_estimation_obs=min_estimation_obs,
    )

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


def _compute_car_curve_stats(
    market_df: pd.DataFrame,
    events_df: pd.DataFrame,
    event_date_col: str,
    pre_days: int = 3,
    post_days: int = 5,
    estimation_sessions: int = 120,
    estimation_buffer: int = 10,
    min_estimation_obs: int = 60,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Return `(taus, mean_car_curve, se_car_curve, n_events)` over `[-pre_days, +post_days]`."""
    if events_df.empty:
        return None
    _, ar_paths = _compute_event_records(
        market_df=market_df,
        events_df=events_df,
        event_date_col=event_date_col,
        pre_days=pre_days,
        post_days=post_days,
        estimation_sessions=estimation_sessions,
        estimation_buffer=estimation_buffer,
        min_estimation_obs=min_estimation_obs,
    )
    if not ar_paths:
        return None
    ar_mat = np.vstack(ar_paths)
    car_mat = np.cumsum(ar_mat, axis=1)
    taus = np.arange(-pre_days, post_days + 1)
    mean_car = np.mean(car_mat, axis=0)
    se_car = np.std(car_mat, axis=0, ddof=1) / np.sqrt(len(ar_paths)) if len(ar_paths) > 1 else np.zeros_like(mean_car)
    return taus, mean_car, se_car, len(ar_paths)


def _save_event_study_figure(
    curve_specs: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int], str]],
    bar_summary_df: pd.DataFrame,
    out_path: Path,
    pre_days: int = 3,
    post_days: int = 5,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        for label, (taus, mean_c, se_c, n_ev), color in curve_specs:
            y_pct = mean_c * 100.0
            se_pct = se_c * 100.0
            axes[0].plot(taus, y_pct, marker="o", linewidth=1.9, color=color, label=f"{label} (n={n_ev})")
            if n_ev > 1:
                axes[0].fill_between(taus, y_pct - se_pct, y_pct + se_pct, color=color, alpha=0.14)
        axes[0].axvline(0, color="#555555", linestyle="--", linewidth=1.0, label="Event Effective Session (t=0)")
        axes[0].axhline(0.0, color="black", linewidth=0.8)
        axes[0].set_title(f"Market-Model Mean CAR[-{pre_days}, +{post_days}] (±1 SE)")
        axes[0].set_xlabel("Event Window Day (tau)")
        axes[0].set_ylabel("Cumulative Abnormal Return (%)")
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(alpha=0.3)

        car_col = f"mean_car_m{pre_days}_to_p{post_days}"
        if not bar_summary_df.empty and car_col in bar_summary_df.columns:
            bdf = bar_summary_df.sort_values(car_col, ascending=True).copy()
            vals_pct = bdf[car_col] * 100.0
            colors = ["#27ae60" if v >= 0 else "#c0392b" for v in vals_pct]
            bars = axes[1].barh(bdf["event_type"], vals_pct, color=colors, alpha=0.88)
            axes[1].axvline(0.0, color="black", linewidth=0.9)
            for bar, (_, row) in zip(bars, bdf.iterrows()):
                x_val = float(row[car_col]) * 100.0
                p_txt = f"n={int(row['n_events'])}, p={row['p_value_two_sided']:.2f}" if pd.notna(row.get("p_value_two_sided")) else f"n={int(row['n_events'])}"
                offset = 0.08 if x_val >= 0 else -0.08
                ha = "left" if x_val >= 0 else "right"
                axes[1].text(x_val + offset, bar.get_y() + bar.get_height() / 2.0, p_txt, va="center", ha=ha, fontsize=8)
            pad = max(0.5, float(vals_pct.abs().max()) * 0.45)
            axes[1].set_xlim(float(vals_pct.min()) - pad, float(vals_pct.max()) + pad)
        axes[1].set_title(f"Mean CAR[-{pre_days}, +{post_days}] by Event Category")
        axes[1].set_xlabel("Mean CAR (%)")
        axes[1].grid(axis="x", alpha=0.3)

        fig.suptitle("HOSE Banking Event Study: Official BCTC vs High-Materiality Structured PIT News", fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
    except Exception as exc:
        logger.warning(f"Could not save Event Study figure: {exc}")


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


def run_structured_news_event_study_pipeline(
    news_path: Optional[Path] = None,
    market_path: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    pre_days: int = 3,
    post_days: int = 5,
    estimation_sessions: int = 120,
    min_estimation_obs: int = 60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Event Study on high-materiality PIT structured news & generate CAR comparison figure."""
    src_news = Path(news_path) if news_path else RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    src_mkt = Path(market_path) if market_path else RESEARCH_DATA_DIR / "market_merged.parquet"
    out_tables = Path(tables_dir) if tables_dir else TABLES_DIR
    out_figs = Path(figures_dir) if figures_dir else FIGURES_DIR
    out_tables.mkdir(parents=True, exist_ok=True)

    mkt = pd.read_parquet(src_mkt)
    ndf = pd.read_parquet(src_news).copy()
    ndf["effective_date"] = pd.to_datetime(ndf["effective_date"], errors="coerce").dt.normalize()

    high = ndf[
        (ndf["extraction_status"] == "LLM_EXTRACTED")
        & (ndf["materiality"] == "high")
        & (ndf["event_type"] != "routine_admin")
        & ndf["effective_date"].notna()
    ].copy()

    # Deduplicate same-day same-category disclosures per bank to prevent sample inflation
    by_type_df = high.drop_duplicates(subset=["ticker", "effective_date", "event_type"]).copy()
    ev_by_type, sum_by_type = run_market_model_event_study(
        market_df=mkt,
        events_df=by_type_df,
        event_date_col="effective_date",
        event_type_col="event_type",
        pre_days=pre_days,
        post_days=post_days,
        estimation_sessions=estimation_sessions,
        min_estimation_obs=min_estimation_obs,
    )

    all_high_df = high.drop_duplicates(subset=["ticker", "effective_date"]).copy()
    all_high_df["cohort"] = "ALL_HIGH_MATERIALITY"
    pos_high_df = high[high["sentiment"] == "positive"].drop_duplicates(subset=["ticker", "effective_date"]).copy()
    pos_high_df["cohort"] = "HIGH_MAT_POSITIVE"
    cohorts_in = pd.concat([all_high_df, pos_high_df], ignore_index=True)

    _, sum_cohorts = run_market_model_event_study(
        market_df=mkt,
        events_df=cohorts_in,
        event_date_col="effective_date",
        event_type_col="cohort",
        pre_days=pre_days,
        post_days=post_days,
        estimation_sessions=estimation_sessions,
        min_estimation_obs=min_estimation_obs,
    )

    sum_combined = pd.concat([sum_cohorts, sum_by_type], ignore_index=True)
    ev_by_type.to_csv(out_tables / "event_study_structured_news_events.csv", index=False, encoding="utf-8-sig")
    sum_combined.to_csv(out_tables / "event_study_structured_news_summary.csv", index=False, encoding="utf-8-sig")

    # Build figure combining Stage 3 BCTC (if present) + High-Materiality cohorts
    curve_specs: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int], str]] = []
    bctc_curve = None
    reg_path = ROOT_DIR / "NCKH_DISCLOSURE_VERIFICATION_STAGE3" / "financial_disclosure_evidence_register_stage3.csv"
    if reg_path.is_file() and news_path is None:
        reg = pd.read_csv(reg_path)
        dated = reg[reg["publication_date_evidence"].notna() & (reg["publication_date_evidence"].astype(str).str.strip() != "")].copy()
        dated["event_date"] = pd.to_datetime(dated["publication_date_evidence"]).dt.normalize()
        bctc_curve = _compute_car_curve_stats(
            mkt, dated, "event_date", pre_days, post_days, estimation_sessions, 10, min_estimation_obs
        )
    if bctc_curve is not None:
        curve_specs.append(("Official BCTC Disclosures", bctc_curve, "#1f77b4"))

    all_curve = _compute_car_curve_stats(
        mkt, all_high_df, "effective_date", pre_days, post_days, estimation_sessions, 10, min_estimation_obs
    )
    if all_curve is not None:
        curve_specs.append(("High-Materiality PIT News (All)", all_curve, "#e67e22"))

    pos_curve = _compute_car_curve_stats(
        mkt, pos_high_df, "effective_date", pre_days, post_days, estimation_sessions, 10, min_estimation_obs
    )
    if pos_curve is not None:
        curve_specs.append(("High-Materiality Positive News", pos_curve, "#27ae60"))

    if curve_specs:
        _save_event_study_figure(
            curve_specs=curve_specs,
            bar_summary_df=sum_by_type,
            out_path=out_figs / "event_study_car.png",
            pre_days=pre_days,
            post_days=post_days,
        )

    logger.info(
        f"Saved Structured News Event Study: {len(ev_by_type)} deduplicated high-materiality events, "
        f"{len(sum_combined)} summary cohorts"
    )
    return ev_by_type, sum_combined


if __name__ == "__main__":
    ev_df, sum_df = run_disclosure_event_study_pipeline()
    print("\n=== BCTC DISCLOSURE EVENT STUDY SUMMARY ===")
    print(sum_df.to_string(index=False))

    _, news_sum_df = run_structured_news_event_study_pipeline()
    print("\n=== STRUCTURED PIT NEWS (HIGH MATERIALITY) EVENT STUDY SUMMARY ===")
    print(news_sum_df.to_string(index=False))
