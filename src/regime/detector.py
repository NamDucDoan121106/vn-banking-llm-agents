"""Backward-looking VN-Index Market Regime Detector & Exposure Controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


REGIME_EXPOSURE_CAP: Dict[str, float] = {
    "BULL_CALM": 1.00,
    "BULL_VOLATILE": 0.70,
    "SIDEWAYS": 0.50,
    "BEAR_STRESS": 0.25,
}

P0_REGIME_EXPOSURE_CAP: Dict[str, float] = {
    "BULL_CALM": 1.00,
    "BULL_VOLATILE": 0.40,
    "SIDEWAYS": 0.45,
    "BEAR_STRESS": 0.25,
}

REGIME_SCORE_MAP: Dict[str, float] = {
    "BULL_CALM": 0.80,
    "BULL_VOLATILE": 0.35,
    "SIDEWAYS": 0.00,
    "BEAR_STRESS": -0.80,
}


def compute_volatility_targeted_exposure(
    df: pd.DataFrame,
    bull_volatile_cap: float = 0.40,
    sideways_cap: float = 0.45,
    bear_stress_cap: float = 0.25,
    target_vol_ann: float | None = 0.16,
    vol_floor: float = 0.10,
    vol_col: str = "vni_volatility_20d_ann",
) -> pd.Series:
    """Compute strictly backward-looking P0 Regime + Volatility-Targeted exposure cap."""
    work = df if "market_regime" in df.columns else detect_market_regimes(df)
    cap_map = {
        "BULL_CALM": 1.00,
        "BULL_VOLATILE": float(np.clip(bull_volatile_cap, 0.0, 1.0)),
        "SIDEWAYS": float(np.clip(sideways_cap, 0.0, 1.0)),
        "BEAR_STRESS": float(np.clip(bear_stress_cap, 0.0, 1.0)),
    }
    base_cap = work["market_regime"].map(cap_map).fillna(0.50).astype(float)
    if target_vol_ann is None or vol_col not in work.columns:
        return base_cap.clip(0.0, 1.0)

    vol = pd.to_numeric(work[vol_col], errors="coerce").fillna(float(target_vol_ann)).clip(lower=vol_floor)
    vol_scale = (float(target_vol_ann) / vol).clip(upper=1.0)
    return (base_cap * vol_scale).clip(0.0, 1.0)


@dataclass(frozen=True)
class RegimeObservation:
    """Point-in-time market regime summary as of market close `as_of`."""

    as_of: str
    regime: str
    score: float
    max_equity_exposure: float
    vni_momentum_5d: float
    vni_momentum_20d: float
    vni_volatility_20d_ann: float
    rationale: str


def classify_regime_row(
    vni_mom_5d: float,
    vni_mom_20d: float,
    vni_vol_20d: float,
) -> tuple[str, float, float, str]:
    """Classify a single market session strictly from backward-looking VNI metrics."""
    m5 = 0.0 if pd.isna(vni_mom_5d) else float(vni_mom_5d)
    m20 = 0.0 if pd.isna(vni_mom_20d) else float(vni_mom_20d)
    vol = 0.18 if pd.isna(vni_vol_20d) else float(vni_vol_20d)

    if vol >= 0.28 or (m20 < -0.02 and m5 < -0.005) or m20 < -0.035:
        regime = "BEAR_STRESS"
        rationale = (
            f"Thị trường suy yếu/rủi ro cao: VNI mom20={m20:+.2%}, "
            f"mom5={m5:+.2%}, vol20={vol:.1%}."
        )
    elif m20 > 0.015 and vol < 0.22:
        regime = "BULL_CALM"
        rationale = (
            f"Xu hướng tăng ổn định: VNI mom20={m20:+.2%}, "
            f"mom5={m5:+.2%}, vol20={vol:.1%}."
        )
    elif m20 > 0.015:
        regime = "BULL_VOLATILE"
        rationale = (
            f"Xu hướng tăng nhưng biến động cao: VNI mom20={m20:+.2%}, "
            f"vol20={vol:.1%}."
        )
    else:
        regime = "SIDEWAYS"
        rationale = (
            f"Thị trường đi ngang/lưỡng lự: VNI mom20={m20:+.2%}, "
            f"mom5={m5:+.2%}, vol20={vol:.1%}."
        )

    return regime, REGIME_SCORE_MAP[regime], REGIME_EXPOSURE_CAP[regime], rationale


def detect_market_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Attach backward-looking `market_regime`, `regime_score`, `max_equity_exposure`."""
    required = {"date", "vni_momentum_5d", "vni_momentum_20d", "vni_volatility_20d_ann"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for regime detection: {sorted(missing)}")

    out = df.copy()
    regimes = []
    scores = []
    caps = []
    for m5, m20, vol in zip(
        out["vni_momentum_5d"],
        out["vni_momentum_20d"],
        out["vni_volatility_20d_ann"],
    ):
        reg, sc, cap, _ = classify_regime_row(m5, m20, vol)
        regimes.append(reg)
        scores.append(sc)
        caps.append(cap)

    out["market_regime"] = regimes
    out["regime_score"] = np.asarray(scores, dtype=float)
    out["max_equity_exposure"] = np.asarray(caps, dtype=float)
    return out


def build_regime_observation(row: pd.Series) -> RegimeObservation:
    """Build a `RegimeObservation` from a single row at market close `as_of`."""
    as_of = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")
    m5 = 0.0 if pd.isna(row.get("vni_momentum_5d")) else float(row["vni_momentum_5d"])
    m20 = 0.0 if pd.isna(row.get("vni_momentum_20d")) else float(row["vni_momentum_20d"])
    vol = 0.18 if pd.isna(row.get("vni_volatility_20d_ann")) else float(row["vni_volatility_20d_ann"])
    reg, sc, cap, rationale = classify_regime_row(m5, m20, vol)
    return RegimeObservation(
        as_of=as_of,
        regime=reg,
        score=sc,
        max_equity_exposure=cap,
        vni_momentum_5d=m5,
        vni_momentum_20d=m20,
        vni_volatility_20d_ann=vol,
        rationale=rationale,
    )
