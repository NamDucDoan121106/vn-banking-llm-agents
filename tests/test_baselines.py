"""Unit tests for Track A ML Baselines using synthetic technical features."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.experiments.baselines import run_track_a_baselines
from src.features.technical import build_technical_features


def _make_synthetic_market(n_days: int = 340) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    x = np.arange(n_days, dtype=float)
    vni_close = 1100.0 + 0.15 * x + 5.0 * np.sin(x / 11.0)
    vni_ret = pd.Series(vni_close).pct_change(fill_method=None).to_numpy()
    rows = []
    for idx, ticker in enumerate(["VCB", "BID", "MBB", "TCB"]):
        close = 25.0 + 0.03 * x + (1.0 + 0.2 * idx) * np.sin((x + idx * 3) / 8.0)
        for i, d in enumerate(dates):
            c = float(close[i])
            rows.append({
                "date": d,
                "ticker": ticker,
                "group": "state_owned" if ticker in {"VCB", "BID"} else "private",
                "Open": c * 0.998,
                "High": c * 1.01,
                "Low": c * 0.99,
                "Close": c,
                "Adj Close": np.nan,
                "Volume": 1_000_000 + i * 500,
                "VNI_Open": float(vni_close[i] * 0.999),
                "VNI_High": float(vni_close[i] * 1.005),
                "VNI_Low": float(vni_close[i] * 0.995),
                "VNI_Close": float(vni_close[i]),
                "VNI_Volume": 400_000_000,
                "VNI_ret": float(vni_ret[i]) if np.isfinite(vni_ret[i]) else np.nan,
                "data_source": "KBS",
            })
    return pd.DataFrame(rows)


def test_run_track_a_baselines_end_to_end(tmp_path):
    mkt = _make_synthetic_market(340)
    tech = build_technical_features(mkt)
    feat_path = tmp_path / "tech.parquet"
    tech.to_parquet(feat_path, index=False)

    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figures"
    qual_dir = tmp_path / "quality"

    metrics_df, fold_df, oos_df = run_track_a_baselines(
        input_path=feat_path,
        tables_dir=tables_dir,
        figures_dir=figs_dir,
        quality_dir=qual_dir,
        min_train_sessions=210,
        test_sessions=40,
        horizon_h=5,
        decision_every_n_days=5,
    )

    assert len(fold_df) >= 3
    assert not oos_df.empty
    assert "ML_Ridge_Top2_Always" in set(metrics_df["strategy"])
    assert "Bmk_EW_Rebal5d" in set(metrics_df["strategy"])
    assert (tables_dir / "track_a_baseline_metrics.csv").exists()
    assert (tables_dir / "track_a_fold_summary.csv").exists()
    assert (tables_dir / "track_a_oos_predictions.parquet").exists()
