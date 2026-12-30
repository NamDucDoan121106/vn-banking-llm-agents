"""Multi-Modal 3-Class Calibrated Ensemble (`DOWN / SIDEWAYS / UP`, ±1% 5-session band).

Combines strictly Point-in-Time features across four domains:
- 36 scale-invariant technical & VN-Index features (`TECH_FEATURE_COLS`)
- 11 same-day sector breadth & regime features
- 8 Point-in-Time banking fundamental ratios (`available_date <= date`)
- 3 Point-in-Time rolling news sentiment features (`effective_date <= date`)

Fits regularized LogisticRegression, HistGradientBoostingClassifier,
RandomForestClassifier, and optional XGBClassifier with exponential recency
weighting (`decay=0.25`) and natural class priors (no inverse-frequency balancing).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.labels import build_forward_labels, label_true_3class as _label_true_3class
from src.features.track_a_features import TECH_FEATURE_COLS, prepare_track_a_features
from src.regime.detector import detect_market_regimes

CLASS_LABELS: Tuple[str, str, str] = ("DOWN", "SIDEWAYS", "UP")
LABEL_TO_INT: Dict[str, int] = {"DOWN": 0, "SIDEWAYS": 1, "UP": 2}
INT_TO_LABEL: Dict[int, str] = {0: "DOWN", 1: "SIDEWAYS", 2: "UP"}

SECTOR_REGIME_FEATURE_COLS: List[str] = [
    "sector_ret_1d_mean",
    "sector_mom_5d_mean",
    "sector_mom_20d_mean",
    "sector_rsi_mean",
    "sector_pct_above_sma20",
    "sector_pct_above_sma50",
    "sector_vol_20d_mean",
    "sector_dispersion_5d",
    "regime_exposure",
    "rel_mom_5d_vs_sector",
    "rel_mom_20d_vs_sector",
]

FUNDAMENTAL_FEATURE_COLS: List[str] = [
    "roe_ttm",
    "roa_ttm",
    "nim_ttm",
    "cir_proxy",
    "ldr_proxy",
    "provision_to_loans",
    "profit_growth_yoy",
    "credit_growth_yoy",
]

NEWS_FEATURE_COLS: List[str] = [
    "news_sent_5d",
    "news_count_5d",
    "news_sent_20d",
]

EXTRA_FEATURE_COLS: List[str] = (
    SECTOR_REGIME_FEATURE_COLS + FUNDAMENTAL_FEATURE_COLS + NEWS_FEATURE_COLS
)
ALL_MULTIMODAL_FEATURE_COLS: List[str] = list(TECH_FEATURE_COLS) + list(EXTRA_FEATURE_COLS)

_VALID_NEWS_STATUSES = {"LLM_EXTRACTED", "RULE_VN_LEXICON"}

try:
    from xgboost import XGBClassifier

    _HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment]
    _HAS_XGBOOST = False


def classify_conviction_tier(
    p_up: float,
    p_sideways: float,
    p_down: float,
    veto_severity: str = "NONE",
    action: Optional[str] = None,
) -> Tuple[str, str]:
    """Map 3-class probabilities, Risk Veto severity, and optional action into a conviction tier."""
    sev = str(veto_severity or "NONE").strip().upper()
    if sev == "HARD_VETO":
        return "CAUTIOUS", "Thận trọng (Veto)"

    pu = float(p_up) if np.isfinite(p_up) else 1.0 / 3.0
    ps = float(p_sideways) if np.isfinite(p_sideways) else 1.0 / 3.0
    pdn = float(p_down) if np.isfinite(p_down) else 1.0 / 3.0
    max_dir = max(pu, pdn)
    edge = abs(pu - pdn)

    if action is not None:
        act = str(action).strip().upper()
        if (act == "BUY" and pdn > pu + 0.05) or (act == "REDUCE" and pu > pdn + 0.05):
            return "CAUTIOUS", "Thận trọng (Tín hiệu trái chiều)"
        if act == "HOLD":
            if ps >= max_dir + 0.08:
                return "CAUTIOUS", "Thận trọng (Đi ngang)"
            return "MEDIUM", "Trung bình"

    if sev == "NONE" and max_dir >= 0.46 and edge >= 0.14 and max_dir >= ps:
        return "HIGH", "Độ tin cậy cao"
    if ps >= max_dir + 0.08:
        return "CAUTIOUS", "Thận trọng (Đi ngang)"
    return "MEDIUM", "Trung bình"


def calibrate_regime_3class_decision(
    score: float,
    p_up: float,
    p_sideways: float,
    p_down: float,
    regime: str,
    veto_severity: str = "NONE",
    base_bias: float = -0.08,
    bear_shift: float = -0.08,
    action_threshold: float = 0.06,
    bear_prob_logit_shift: float = -0.22,
) -> Dict[str, Any]:
    """Debias structural bullish drift and calibrate 3-class probs/actions in BEAR_STRESS.

    Parameters are frozen from Val_2025 validation (zero Test_2026 tuning).
    Adding a constant regime offset strictly preserves cross-sectional RankIC.
    """
    reg = str(regime or "SIDEWAYS").strip().upper()
    sev = str(veto_severity or "NONE").strip().upper()

    try:
        pu = float(p_up)
        ps = float(p_sideways)
        pdn = float(p_down)
    except (TypeError, ValueError):
        pu = ps = pdn = 1.0 / 3.0
    if not (np.isfinite(pu) and np.isfinite(ps) and np.isfinite(pdn)) or min(pu, ps, pdn) < 0.0:
        pu = ps = pdn = 1.0 / 3.0
    psum = pu + ps + pdn
    if psum <= 1e-9:
        pu = ps = pdn = 1.0 / 3.0
    else:
        pu, ps, pdn = pu / psum, ps / psum, pdn / psum

    # Align displayed probabilities with BEAR_STRESS downside shift via softmax logit shift
    if reg == "BEAR_STRESS" and bear_prob_logit_shift != 0.0:
        logits = np.log(np.clip([pdn, ps, pu], 1e-6, 1.0)) + np.array(
            [-float(bear_prob_logit_shift), 0.0, float(bear_prob_logit_shift)],
            dtype=float,
        )
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs_cal = exp_l / exp_l.sum()
        pdn, ps, pu = float(probs_cal[0]), float(probs_cal[1]), float(probs_cal[2])

    raw_s = float(score) if np.isfinite(score) else 0.0
    cal_score = float(
        np.clip(
            raw_s + float(base_bias) + (float(bear_shift) if reg == "BEAR_STRESS" else 0.0),
            -1.0,
            1.0,
        )
    )
    thr = float(action_threshold)

    if sev == "HARD_VETO":
        action = "REDUCE" if cal_score <= -thr else "HOLD"
    elif ps >= max(pu, pdn) + 0.03 and abs(cal_score) < 0.25:
        action = "HOLD"
    elif cal_score >= thr:
        action = "BUY"
    elif cal_score <= -thr:
        action = "REDUCE"
    else:
        action = "HOLD"

    tier_code, tier_vi = classify_conviction_tier(pu, ps, pdn, veto_severity=sev)
    return {
        "score": round(cal_score, 6),
        "action": action,
        "prob_up": round(pu, 4),
        "prob_sideways": round(ps, 4),
        "prob_down": round(pdn, 4),
        "conviction_tier": tier_code,
        "conviction_tier_vi": tier_vi,
    }


def build_multimodal_feature_panel(
    tech_df: pd.DataFrame,
    fundamental_df: Optional[pd.DataFrame] = None,
    news_df: Optional[pd.DataFrame] = None,
    horizon_h: int = 5,
    band: float = 0.01,
) -> pd.DataFrame:
    """Build strictly Point-in-Time multimodal feature panel for 3-class forecasting."""
    feat = prepare_track_a_features(tech_df)
    panel = build_forward_labels(feat, horizon_h=horizon_h)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel["ticker"] = panel["ticker"].astype(str).str.upper()

    reg_df = detect_market_regimes(panel)
    reg_col = "market_regime" if "market_regime" in reg_df.columns else "regime"
    reg_keep = [c for c in ("date", reg_col, "max_equity_exposure") if c in reg_df.columns]
    reg_sub = reg_df[reg_keep].drop_duplicates(subset=["date"]).copy()
    if reg_col != "market_regime" and reg_col in reg_sub.columns:
        reg_sub = reg_sub.rename(columns={reg_col: "market_regime"})
    drop_existing = [c for c in ("market_regime", "max_equity_exposure") if c in panel.columns]
    if drop_existing:
        panel = panel.drop(columns=drop_existing)
    panel = panel.merge(reg_sub, on="date", how="left")

    # Same-day cross-sectional sector breadth & regime features (zero look-ahead)
    grp = panel.groupby("date", sort=False)
    panel["sector_ret_1d_mean"] = pd.to_numeric(panel["ret_1d"], errors="coerce")
    panel["sector_ret_1d_mean"] = grp["ret_1d"].transform("mean")
    panel["sector_mom_5d_mean"] = grp["momentum_5d"].transform("mean")
    panel["sector_mom_20d_mean"] = grp["momentum_20d"].transform("mean")
    panel["sector_rsi_mean"] = grp["rsi_14"].transform("mean")
    panel["sector_pct_above_sma20"] = grp["close_to_sma_20d"].transform(lambda s: (s > 0).mean())
    panel["sector_pct_above_sma50"] = grp["close_to_sma_50d"].transform(lambda s: (s > 0).mean())
    panel["sector_vol_20d_mean"] = grp["volatility_20d_ann"].transform("mean")
    panel["sector_dispersion_5d"] = grp["momentum_5d"].transform("std").fillna(0.0)
    panel["regime_exposure"] = pd.to_numeric(panel.get("max_equity_exposure"), errors="coerce").fillna(0.75)
    panel["rel_mom_5d_vs_sector"] = pd.to_numeric(panel["momentum_5d"], errors="coerce") - panel["sector_mom_5d_mean"]
    panel["rel_mom_20d_vs_sector"] = pd.to_numeric(panel["momentum_20d"], errors="coerce") - panel["sector_mom_20d_mean"]

    # Strictly Point-in-Time fundamental merge (`available_date <= date`)
    present_fund_cols = (
        [c for c in FUNDAMENTAL_FEATURE_COLS if c in fundamental_df.columns]
        if (fundamental_df is not None and not fundamental_df.empty and "available_date" in fundamental_df.columns)
        else []
    )
    if present_fund_cols and fundamental_df is not None:
        drop_f = [c for c in FUNDAMENTAL_FEATURE_COLS if c in panel.columns]
        if drop_f:
            panel = panel.drop(columns=drop_f)
        f_sub = fundamental_df[["ticker", "available_date"] + present_fund_cols].copy()
        f_sub["ticker"] = f_sub["ticker"].astype(str).str.upper()
        f_sub["available_date"] = pd.to_datetime(f_sub["available_date"], errors="coerce").dt.normalize()
        for c in present_fund_cols:
            f_sub[c] = pd.to_numeric(f_sub[c], errors="coerce")
        f_sub = f_sub.dropna(subset=["available_date"]).sort_values(["available_date", "ticker"])
        panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
        panel = pd.merge_asof(
            panel,
            f_sub,
            left_on="date",
            right_on="available_date",
            by="ticker",
            direction="backward",
        )
        if "available_date" in panel.columns:
            panel = panel.drop(columns=["available_date"])
    for c in FUNDAMENTAL_FEATURE_COLS:
        if c not in panel.columns:
            panel[c] = np.nan

    # Strictly Point-in-Time rolling news sentiment (`effective_date <= date`)
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    if (
        news_df is not None
        and not news_df.empty
        and "ticker" in news_df.columns
        and "sentiment_score" in news_df.columns
        and ("effective_date" in news_df.columns or "published_at" in news_df.columns)
    ):
        nd = news_df.copy()
        nd["ticker"] = nd["ticker"].astype(str).str.upper()
        if "effective_date" in nd.columns:
            nd["_eff_date"] = pd.to_datetime(nd["effective_date"], errors="coerce").dt.normalize()
        else:
            nd["_eff_date"] = pd.to_datetime(nd["published_at"], utc=True, errors="coerce").dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None).dt.normalize()
        if "extraction_status" in nd.columns:
            nd = nd[nd["extraction_status"].isin(_VALID_NEWS_STATUSES)]
        nd["sentiment_score"] = pd.to_numeric(nd["sentiment_score"], errors="coerce")
        nd = nd.dropna(subset=["_eff_date", "sentiment_score"])
        if not nd.empty:
            daily_news = nd.groupby(["ticker", "_eff_date"], as_index=False).agg(
                _news_sent_mean=("sentiment_score", "mean"),
                _news_count=("sentiment_score", "count"),
            )
            n_merged = panel[["ticker", "date"]].merge(
                daily_news,
                left_on=["ticker", "date"],
                right_on=["ticker", "_eff_date"],
                how="left",
            )
            n_merged["_news_sent_mean"] = n_merged["_news_sent_mean"].fillna(0.0)
            n_merged["_news_count"] = n_merged["_news_count"].fillna(0.0)
            panel["news_sent_5d"] = n_merged.groupby("ticker")["_news_sent_mean"].transform(
                lambda s: s.rolling(5, min_periods=1).mean()
            )
            panel["news_count_5d"] = n_merged.groupby("ticker")["_news_count"].transform(
                lambda s: s.rolling(5, min_periods=1).sum()
            )
            panel["news_sent_20d"] = n_merged.groupby("ticker")["_news_sent_mean"].transform(
                lambda s: s.rolling(20, min_periods=1).mean()
            )
        else:
            panel["news_sent_5d"] = 0.0
            panel["news_count_5d"] = 0.0
            panel["news_sent_20d"] = 0.0
    else:
        panel["news_sent_5d"] = 0.0
        panel["news_count_5d"] = 0.0
        panel["news_sent_20d"] = 0.0

    if "fwd_ret_exec_5d" in panel.columns:
        panel["y_true_3c"] = _label_true_3class(panel["fwd_ret_exec_5d"], band=band)
    return panel


def _build_base_models(seed: int = 42) -> List[Tuple[str, float, Any]]:
    """Return weighted 3-class estimators validated on `Val_2025`."""
    if _HAS_XGBOOST and XGBClassifier is not None:
        return [
            (
                "logreg",
                0.30,
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("m", LogisticRegression(C=0.05, max_iter=1000, random_state=seed)),
                ]),
            ),
            (
                "histgb",
                0.30,
                HistGradientBoostingClassifier(
                    max_depth=3,
                    learning_rate=0.03,
                    max_iter=100,
                    min_samples_leaf=50,
                    l2_regularization=15.0,
                    random_state=seed,
                ),
            ),
            (
                "rf",
                0.20,
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "m",
                        RandomForestClassifier(
                            n_estimators=150,
                            max_depth=6,
                            min_samples_leaf=25,
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]),
            ),
            (
                "xgb",
                0.20,
                XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.03,
                    subsample=0.75,
                    colsample_bytree=0.65,
                    reg_lambda=20.0,
                    min_child_weight=30,
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    random_state=seed,
                    n_jobs=2,
                    verbosity=0,
                ),
            ),
        ]

    return [
        (
            "logreg",
            0.35,
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", LogisticRegression(C=0.05, max_iter=1000, random_state=seed)),
            ]),
        ),
        (
            "histgb",
            0.40,
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.03,
                max_iter=100,
                min_samples_leaf=50,
                l2_regularization=15.0,
                random_state=seed,
            ),
        ),
        (
            "rf",
            0.25,
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                (
                    "m",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=6,
                        min_samples_leaf=25,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]),
        ),
    ]


class CalibratedEnsemble3Class:
    """Weighted multi-model 3-class classifier (`DOWN / SIDEWAYS / UP`) with recency decay."""

    def __init__(
        self,
        feature_cols: Optional[Sequence[str]] = None,
        decay: float = 0.25,
        seed: int = 42,
        min_non_null: int = 30,
        min_train_rows: int = 50,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(ALL_MULTIMODAL_FEATURE_COLS)
        self.decay = float(decay)
        self.seed = int(seed)
        self.min_non_null = int(min_non_null)
        self.min_train_rows = int(min_train_rows)

        self.valid_cols_: List[str] = []
        self.fitted_models_: List[Tuple[str, float, Any]] = []
        self.fallback_priors_: np.ndarray = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
        self.is_fallback_: bool = False

    def fit(self, train_df: pd.DataFrame, ref_date: Optional[pd.Timestamp] = None) -> "CalibratedEnsemble3Class":
        self.fitted_models_ = []
        self.valid_cols_ = []
        self.is_fallback_ = False

        if train_df is None or train_df.empty:
            self.is_fallback_ = True
            self.fallback_priors_ = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
            return self

        df = train_df.copy()
        if "y_true_3c" in df.columns:
            y_raw = df["y_true_3c"]
        elif "fwd_ret_exec_5d" in df.columns:
            y_raw = _label_true_3class(df["fwd_ret_exec_5d"], band=0.01)
        else:
            self.is_fallback_ = True
            return self

        y_mapped = y_raw.map(LABEL_TO_INT)
        ok_mask = y_mapped.notna()
        df = df.loc[ok_mask].copy()
        y_arr = y_mapped.loc[ok_mask].to_numpy(dtype=int)

        if len(y_arr) < self.min_train_rows or len(np.unique(y_arr)) < 3:
            self.is_fallback_ = True
            if len(y_arr) > 0:
                counts = np.bincount(y_arr, minlength=3).astype(float)
                self.fallback_priors_ = counts / counts.sum()
            else:
                self.fallback_priors_ = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
            return self

        # Pitfall 1 guard: drop all-NaN or constant columns before HistGradientBoosting binning
        self.valid_cols_ = [
            c
            for c in self.feature_cols
            if c in df.columns
            and int(pd.to_numeric(df[c], errors="coerce").notna().sum()) >= self.min_non_null
            and int(pd.to_numeric(df[c], errors="coerce").nunique(dropna=True)) >= 2
        ]
        if not self.valid_cols_:
            self.is_fallback_ = True
            counts = np.bincount(y_arr, minlength=3).astype(float)
            self.fallback_priors_ = counts / counts.sum()
            return self

        X_tr = df[self.valid_cols_].apply(pd.to_numeric, errors="coerce")
        dt_col = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        ref_ts = pd.to_datetime(ref_date).normalize() if ref_date is not None else dt_col.max()
        if pd.isna(ref_ts):
            sw = np.ones(len(y_arr), dtype=float)
        else:
            age_days = (ref_ts - dt_col).dt.days.fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
            sw = np.exp(-self.decay * (age_days / 365.25))

        for name, weight, est in _build_base_models(seed=self.seed):
            if isinstance(est, Pipeline):
                est.fit(X_tr, y_arr, m__sample_weight=sw)
            else:
                est.fit(X_tr, y_arr, sample_weight=sw)
            self.fitted_models_.append((name, float(weight), est))

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        if n == 0:
            return np.zeros((0, 3), dtype=float)
        if self.is_fallback_ or not self.fitted_models_ or not self.valid_cols_:
            return np.tile(self.fallback_priors_, (n, 1))

        X_te = pd.DataFrame(index=df.index)
        for c in self.valid_cols_:
            if c in df.columns:
                X_te[c] = pd.to_numeric(df[c], errors="coerce")
            else:
                X_te[c] = np.nan

        total_w = sum(w for _, w, _ in self.fitted_models_)
        probs = np.zeros((n, 3), dtype=float)
        for _, w, est in self.fitted_models_:
            p = np.asarray(est.predict_proba(X_te), dtype=float)
            probs += (w / total_w) * p

        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        bad = (row_sums[:, 0] <= 1e-12) | (~np.isfinite(row_sums[:, 0]))
        if bad.any():
            probs[bad] = self.fallback_priors_
            row_sums = probs.sum(axis=1, keepdims=True)
        return probs / row_sums

    def predict_proba_df(self, df: pd.DataFrame) -> pd.DataFrame:
        probs = self.predict_proba(df)
        out = pd.DataFrame(index=df.index)
        out["prob_down"] = probs[:, 0]
        out["prob_sideways"] = probs[:, 1]
        out["prob_up"] = probs[:, 2]
        out["pred_ML_Ensemble3C"] = out["prob_up"] - out["prob_down"]
        out["pred_3c_label"] = [INT_TO_LABEL[int(i)] for i in np.argmax(probs, axis=1)]
        return out


def walk_forward_predict(
    panel: pd.DataFrame,
    eval_dates: Sequence[pd.Timestamp],
    refit_every_days: int = 45,
    decay: float = 0.25,
    seed: int = 42,
    feature_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Strict PIT walk-forward 3-class ensemble prediction across `eval_dates`."""
    if panel.empty or not eval_dates:
        return pd.DataFrame()

    df = panel.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    avail_col = pd.to_datetime(df["label_available_date"], errors="coerce").dt.normalize()
    has_label = avail_col.notna() & df["fwd_ret_exec_5d"].notna()

    sorted_dates = sorted(pd.to_datetime(d).normalize() for d in eval_dates)
    chunks: List[pd.DataFrame] = []
    last_fit: Optional[pd.Timestamp] = None
    model: Optional[CalibratedEnsemble3Class] = None

    for d in sorted_dates:
        day_df = df[df["date"] == d].copy()
        if day_df.empty:
            continue
        if model is None or last_fit is None or (d - last_fit).days >= int(refit_every_days):
            train_df = df[has_label & (avail_col <= d)].copy()
            model = CalibratedEnsemble3Class(feature_cols=feature_cols, decay=decay, seed=seed)
            model.fit(train_df, ref_date=d)
            last_fit = d

        pred_df = model.predict_proba_df(day_df)
        keep_cols = [c for c in ("date", "ticker", "fwd_ret_exec_5d", "y_true_3c") if c in day_df.columns]
        chunk = pd.concat([day_df[keep_cols].reset_index(drop=True), pred_df.reset_index(drop=True)], axis=1)
        chunks.append(chunk)

    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
