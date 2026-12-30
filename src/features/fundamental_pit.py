"""Point-in-Time Track B fundamental table builder (zero dependencies on `src.experiments`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.paths import RESEARCH_DATA_DIR, ROOT_DIR


def build_track_b_pit_fundamental_tables(
    v12_path: Optional[Path] = None,
    stage3_register_path: Optional[Path] = None,
    market_calendar: Optional[pd.DatetimeIndex] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construct `(strict_31q_df, statutory_sensitivity_56q_df)` aligned to market sessions.

    Conservative PIT rule:
    If official publication date is `D_pub`, `available_date` is mapped to the
    **first trading session strictly greater than `D_pub`** (`session > D_pub`),
    eliminating intraday publication-hour ambiguity (e.g. post-close 17:00/18:30 filings).
    """
    src_v12 = Path(v12_path) if v12_path else RESEARCH_DATA_DIR / "banking_features_pit_final_v12.parquet"
    src_reg = (
        Path(stage3_register_path)
        if stage3_register_path
        else ROOT_DIR / "NCKH_DISCLOSURE_VERIFICATION_STAGE3" / "financial_disclosure_evidence_register_stage3.csv"
    )

    v12 = pd.read_parquet(src_v12).copy()
    reg = pd.read_csv(src_reg).copy()

    v12["fiscal_period"] = v12["fiscal_period"].astype(str).str.strip()
    reg["fiscal_period"] = reg["fiscal_period"].astype(str).str.strip()

    if market_calendar is None:
        mkt = pd.read_parquet(RESEARCH_DATA_DIR / "market_merged.parquet")
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(mkt["date"]).dt.normalize().unique()))
    else:
        cal = pd.DatetimeIndex(sorted(pd.to_datetime(market_calendar).normalize().unique()))

    def _next_strict_session(dt_val: Any) -> pd.Timestamp:
        if pd.isna(dt_val) or str(dt_val).strip() == "":
            return pd.NaT
        ts = pd.to_datetime(dt_val, errors="coerce")
        if pd.isna(ts):
            return pd.NaT
        ts = ts.normalize()
        idx = int(np.searchsorted(cal, ts, side="right"))
        return cal[idx] if idx < len(cal) else (ts + pd.Timedelta(days=1))

    reg_sub = reg[[
        "ticker",
        "fiscal_period",
        "publication_date_evidence",
        "date_evidence_level",
        "official_date_recorded",
    ]].copy()

    merged = v12.merge(reg_sub, on=["ticker", "fiscal_period"], how="left", validate="one_to_one")
    has_official = (
        merged["official_date_recorded"].astype(str).str.lower().eq("true")
        & merged["publication_date_evidence"].notna()
        & (merged["publication_date_evidence"].astype(str).str.strip() != "")
    )

    # 1. Strict Official Disclosure PIT Table (31 dated quarters only)
    strict_df = merged.copy()
    strict_df["available_date"] = np.where(
        has_official,
        strict_df["publication_date_evidence"].apply(_next_strict_session),
        pd.NaT,
    )
    strict_df["available_date"] = pd.to_datetime(strict_df["available_date"])
    strict_df["pit_eligible"] = has_official & strict_df["available_date"].notna()
    strict_df["pit_mode"] = np.where(strict_df["pit_eligible"], "OFFICIAL_PRIMARY_DISCLOSURE_NEXT_SESSION", "BLOCKED_UNDATED")

    # 2. Statutory Lag Sensitivity Table (31 official + 25 conservative +45/+90d statutory)
    sens_df = merged.copy()
    statutory_avail = pd.to_datetime(sens_df["available_date"]).apply(
        lambda ts: cal[int(np.searchsorted(cal, ts.normalize(), side="left"))]
        if (pd.notna(ts) and int(np.searchsorted(cal, ts.normalize(), side="left")) < len(cal))
        else ts
    )
    sens_df["available_date"] = np.where(
        has_official,
        strict_df["available_date"],
        statutory_avail,
    )
    sens_df["available_date"] = pd.to_datetime(sens_df["available_date"])
    sens_df["pit_eligible"] = sens_df["available_date"].notna()
    sens_df["pit_mode"] = np.where(
        has_official,
        "OFFICIAL_PRIMARY_DISCLOSURE_NEXT_SESSION",
        "STATUTORY_DEADLINE_SENSITIVITY_ONLY",
    )

    return strict_df, sens_df
