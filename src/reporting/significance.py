"""Statistical Significance, Regime Attribution, and Friction Sensitivity Reporting.

Provides publication-grade econometric validation for portfolio backtests:
1. Newey-West HAC t-statistic & p-value on daily active returns (`r_strategy - r_benchmark`).
2. Circular Block Bootstrap (`block_size=horizon_h`) 95% confidence interval and p-value
   for annualized Sharpe Ratio difference (`Sharpe_strategy - Sharpe_benchmark`).
3. Four-state VN-Index Regime Attribution (`BULL_CALM`, `BULL_VOLATILE`, `SIDEWAYS`, `BEAR_STRESS`).
4. HOSE Transaction-Cost & Slippage Sensitivity Grid (`20 bps` .. `100 bps` round-trip).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.backtest.engine import BacktestConfig, run_backtest
from src.utils.logger import setup_logger
from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("reporting_significance")


def newey_west_active_return_test(
    strategy_ret: np.ndarray | pd.Series,
    benchmark_ret: np.ndarray | pd.Series,
    max_lags: int = 5,
) -> Dict[str, float]:
    """Compute Newey-West HAC t-statistic and two-sided p-value for mean active return."""
    r_s = np.asarray(strategy_ret, dtype=float)
    r_b = np.asarray(benchmark_ret, dtype=float)
    mask = np.isfinite(r_s) & np.isfinite(r_b)
    diff = r_s[mask] - r_b[mask]
    n = len(diff)
    if n < 10:
        return {
            "n_obs": int(n),
            "ann_active_return": np.nan,
            "nw_t_stat": np.nan,
            "nw_p_value_two_sided": np.nan,
            "nw_p_value_one_sided": np.nan,
        }

    mean_d = float(np.mean(diff))
    centered = diff - mean_d

    gamma_0 = float(np.dot(centered, centered) / n)
    hac_var = gamma_0
    L = min(max_lags, n - 1)
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1.0)
        gamma_l = float(np.dot(centered[lag:], centered[:-lag]) / n)
        hac_var += 2.0 * weight * gamma_l

    hac_var = max(hac_var, 1e-18)
    se_mean = float(np.sqrt(hac_var / n))
    t_stat = mean_d / se_mean if se_mean > 0 else 0.0
    p_two = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    p_one = float(1.0 - norm.cdf(t_stat))

    return {
        "n_obs": int(n),
        "ann_active_return": mean_d * 252.0,
        "nw_t_stat": t_stat,
        "nw_p_value_two_sided": p_two,
        "nw_p_value_one_sided": p_one,
    }


def _annualized_sharpe(ret: np.ndarray, rf_daily: float) -> float:
    std = float(np.std(ret, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(ret - rf_daily) / std * np.sqrt(252.0))


def block_bootstrap_sharpe_test(
    strategy_ret: np.ndarray | pd.Series,
    benchmark_ret: np.ndarray | pd.Series,
    risk_free_rate_annual: float = 0.03,
    block_size: int = 5,
    n_boot: int = 1500,
    seed: int = 42,
) -> Dict[str, float]:
    """Circular Block Bootstrap test for `Delta_Sharpe = Sharpe(strategy) - Sharpe(benchmark)`."""
    r_s = np.asarray(strategy_ret, dtype=float)
    r_b = np.asarray(benchmark_ret, dtype=float)
    mask = np.isfinite(r_s) & np.isfinite(r_b)
    r_s = r_s[mask]
    r_b = r_b[mask]
    n = len(r_s)
    rf_daily = risk_free_rate_annual / 252.0

    if n < max(20, block_size * 2):
        return {
            "sharpe_strategy": np.nan,
            "sharpe_benchmark": np.nan,
            "delta_sharpe": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "boot_p_value_one_sided": np.nan,
        }

    obs_s = _annualized_sharpe(r_s, rf_daily)
    obs_b = _annualized_sharpe(r_b, rf_daily)
    obs_delta = obs_s - obs_b

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    offsets = np.arange(block_size)

    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        deltas[b] = _annualized_sharpe(r_s[idx], rf_daily) - _annualized_sharpe(r_b[idx], rf_daily)

    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    # Studentized / centered bootstrap p-value under H0: delta <= 0
    centered_deltas = deltas - np.mean(deltas)
    p_one = float(np.mean(centered_deltas >= obs_delta)) if obs_delta >= 0 else float(1.0 - np.mean(centered_deltas <= obs_delta))

    return {
        "sharpe_strategy": obs_s,
        "sharpe_benchmark": obs_b,
        "delta_sharpe": obs_delta,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "boot_p_value_one_sided": p_one,
    }


def compute_regime_attribution(
    daily_nav: pd.DataFrame,
    regime_df: pd.DataFrame,
    strategy_name: str,
    risk_free_rate_annual: float = 0.03,
) -> pd.DataFrame:
    """Break down strategy return, volatility, Sharpe, and exposure across VN-Index regimes."""
    nav = daily_nav.copy()
    nav["date"] = pd.to_datetime(nav["date"]).dt.normalize()
    reg = regime_df[["date", "market_regime"]].drop_duplicates("date").copy()
    reg["date"] = pd.to_datetime(reg["date"]).dt.normalize()

    merged = nav.merge(reg, on="date", how="inner")
    rf_daily = risk_free_rate_annual / 252.0
    rows: List[Dict[str, Any]] = []

    for regime_name in ["BULL_CALM", "BULL_VOLATILE", "SIDEWAYS", "BEAR_STRESS"]:
        sub = merged[merged["market_regime"] == regime_name]
        if sub.empty:
            continue
        r_p = sub["portfolio_ret"].to_numpy(dtype=float)
        r_m = sub["vni_ret"].to_numpy(dtype=float)
        n = len(sub)
        ann_ret = float(np.mean(r_p) * 252.0)
        ann_bmk = float(np.mean(r_m) * 252.0)
        std = float(np.std(r_p, ddof=1)) if n > 1 else 0.0
        ann_vol = std * np.sqrt(252.0)
        sharpe = float(np.mean(r_p - rf_daily) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
        avg_exp = float(sub["equity_weight"].mean()) if "equity_weight" in sub.columns else np.nan
        rows.append({
            "strategy": strategy_name,
            "market_regime": regime_name,
            "n_sessions": int(n),
            "session_share": float(n / len(merged)),
            "ann_return": ann_ret,
            "ann_vni_return": ann_bmk,
            "ann_active_return": ann_ret - ann_bmk,
            "ann_volatility": ann_vol,
            "regime_sharpe": sharpe,
            "avg_equity_exposure": avg_exp,
        })
    return pd.DataFrame(rows)


def run_cost_sensitivity_grid(
    market_df: pd.DataFrame,
    strategy_signals: Dict[str, pd.DataFrame],
    cost_profiles: Optional[List[Tuple[str, float, float, float]]] = None,
) -> pd.DataFrame:
    """Evaluate strategies across multiple HOSE fee + slippage regimes.

    Default profiles `(label, buy_fee_bps, sell_fee_bps, slippage_bps)`:
    - `Low_30bps_RT`: 10 buy + 20 sell + 0 slip = 30 bps round-trip
    - `Base_50bps_RT`: 15 buy + 25 sell + 5 slip/side = 50 bps round-trip (HOSE default)
    - `High_80bps_RT`: 20 buy + 30 sell + 15 slip/side = 80 bps round-trip
    """
    profiles = cost_profiles or [
        ("Low_30bps_RT", 10.0, 20.0, 0.0),
        ("Base_50bps_RT", 15.0, 25.0, 5.0),
        ("High_80bps_RT", 20.0, 30.0, 15.0),
    ]
    rows: List[Dict[str, Any]] = []
    for strat_name, sig_df in strategy_signals.items():
        for label, buy_bps, sell_bps, slip_bps in profiles:
            rt_bps = buy_bps + sell_bps + 2.0 * slip_bps
            cfg = BacktestConfig(
                buy_fee_bps=buy_bps,
                sell_fee_bps=sell_bps,
                slippage_bps=slip_bps,
                allow_unverified_fundamentals=False,
            )
            res = run_backtest(market_df, sig_df, cfg)
            m = res.metrics
            rows.append({
                "strategy": strat_name,
                "cost_profile": label,
                "round_trip_bps": rt_bps,
                "total_return": m["total_return"],
                "cagr": m["cagr"],
                "sharpe_ratio": m["sharpe_ratio"],
                "max_drawdown": m["max_drawdown"],
                "calmar_ratio": m["calmar_ratio"],
                "total_costs_pct": m["total_costs_pct"],
                "n_executed_trades": m["n_executed_trades"],
            })
    return pd.DataFrame(rows)


def compute_topk_sensitivity(
    market_df: pd.DataFrame,
    m5_dec: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    ks: Tuple[int, ...] = (2, 3, 4),
) -> pd.DataFrame:
    """Evaluate M5_Hybrid_ML_MultiAgent concentration sensitivity across `top_k` values."""
    from src.agents.orchestrator import allocate_weights_with_hysteresis

    cfg = BacktestConfig(allow_unverified_fundamentals=False)
    rows: List[Dict[str, Any]] = []
    for k in ks:
        sig = allocate_weights_with_hysteresis(
            m5_dec,
            rebalance_dates=rebalance_dates,
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=int(k),
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.22,
        )
        m = run_backtest(market_df, sig, cfg).metrics
        rows.append({
            "strategy": "M5_Hybrid_ML_MultiAgent",
            "top_k": int(k),
            "total_return": m["total_return"],
            "cagr": m["cagr"],
            "sharpe_ratio": m["sharpe_ratio"],
            "sortino_ratio": m["sortino_ratio"],
            "max_drawdown": m["max_drawdown"],
            "calmar_ratio": m["calmar_ratio"],
            "n_executed_trades": m["n_executed_trades"],
            "total_costs_pct": m["total_costs_pct"],
        })
    return pd.DataFrame(rows)


def run_full_statistical_report() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate Newey-West, Block Bootstrap, Regime Attribution, and Cost Sensitivity tables."""
    from src.agents.orchestrator import allocate_weights_with_hysteresis
    from src.regime.detector import detect_market_regimes
    from src.utils.config import load_config

    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))

    tech_df = pd.read_parquet(RESEARCH_DATA_DIR / "technical_features_v1_1.parquet")
    tech_df["date"] = pd.to_datetime(tech_df["date"]).dt.normalize()
    oos_preds = pd.read_parquet(TABLES_DIR / "track_a_oos_predictions.parquet")
    oos_preds["date"] = pd.to_datetime(oos_preds["date"]).dt.normalize()
    m5_dec = pd.read_csv(TABLES_DIR / "multi_agent_decisions_m5.csv")
    m5_dec["date"] = pd.to_datetime(m5_dec["date"]).dt.normalize()

    pred_cols = [c for c in oos_preds.columns if c.startswith("pred_")]
    merged = tech_df.merge(
        oos_preds[["date", "ticker"] + pred_cols],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )
    merged = detect_market_regimes(merged).sort_values(["date", "ticker"]).reset_index(drop=True)

    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    rebalance_dates = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    oos_market = merged[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    all_tickers = sorted(oos_market["ticker"].unique().tolist())
    ew_w = 1.0 / len(all_tickers)

    strategy_signals: Dict[str, pd.DataFrame] = {
        "M1_BuyHold_7Banks": pd.DataFrame([
            {"date": rebalance_dates[0], "ticker": t, "target_weight": ew_w}
            for t in all_tickers
        ]),
    }

    if "pred_ML_Logistic" in merged.columns:
        strategy_signals["M2_ML_Logistic_PosFilter"] = allocate_weights_with_hysteresis(
            merged.assign(_no_cap=1.0),
            rebalance_dates=rebalance_dates,
            score_col="pred_ML_Logistic",
            exposure_col="_no_cap",
            top_k=eff_top_k,
            entry_threshold=0.0,
            hold_threshold=0.0,
            switch_margin=0.0,
        )
        strategy_signals["M3_ML_Regime_Hysteresis"] = allocate_weights_with_hysteresis(
            merged,
            rebalance_dates=rebalance_dates,
            score_col="pred_ML_Logistic",
            exposure_col="max_equity_exposure",
            top_k=eff_top_k,
            entry_threshold=0.01,
            hold_threshold=-0.015,
            switch_margin=0.04,
        )

    strategy_signals["M5_Hybrid_ML_MultiAgent"] = allocate_weights_with_hysteresis(
        m5_dec,
        rebalance_dates=rebalance_dates,
        score_col="judge_score",
        exposure_col="max_equity_exposure",
        top_k=eff_top_k,
        entry_threshold=0.06,
        hold_threshold=-0.10,
        switch_margin=0.22,
    )

    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
    results = {name: run_backtest(oos_market, sig, bt_cfg) for name, sig in strategy_signals.items()}

    bmk_nav = results["M1_BuyHold_7Banks"].daily_nav
    r_bmk_bh = bmk_nav["portfolio_ret"].to_numpy(dtype=float)
    r_bmk_vni = bmk_nav["vni_ret"].to_numpy(dtype=float)

    sig_rows: List[Dict[str, Any]] = []
    attr_pieces: List[pd.DataFrame] = []

    for name, res in results.items():
        r_s = res.daily_nav["portfolio_ret"].to_numpy(dtype=float)
        nw_vni = newey_west_active_return_test(r_s, r_bmk_vni, max_lags=5)
        nw_bh = newey_west_active_return_test(r_s, r_bmk_bh, max_lags=5)
        boot_vni = block_bootstrap_sharpe_test(r_s, r_bmk_vni, block_size=5, n_boot=1500, seed=42)
        sig_rows.append({
            "strategy": name,
            "n_sessions": nw_vni["n_obs"],
            "sharpe_strategy": boot_vni["sharpe_strategy"],
            "sharpe_vnindex": boot_vni["sharpe_benchmark"],
            "delta_sharpe_vs_vni": boot_vni["delta_sharpe"],
            "delta_sharpe_ci95_low": boot_vni["ci95_low"],
            "delta_sharpe_ci95_high": boot_vni["ci95_high"],
            "boot_pvalue_vs_vni": boot_vni["boot_p_value_one_sided"],
            "ann_active_ret_vs_vni": nw_vni["ann_active_return"],
            "nw_t_stat_vs_vni": nw_vni["nw_t_stat"],
            "nw_pvalue_vs_vni": nw_vni["nw_p_value_two_sided"],
            "ann_active_ret_vs_buyhold": nw_bh["ann_active_return"],
            "nw_t_stat_vs_buyhold": nw_bh["nw_t_stat"],
        })
        attr_pieces.append(compute_regime_attribution(res.daily_nav, merged, name))

    sig_df = pd.DataFrame(sig_rows)
    attr_df = pd.concat(attr_pieces, ignore_index=True)
    cost_df = run_cost_sensitivity_grid(oos_market, strategy_signals)
    topk_df = compute_topk_sensitivity(oos_market, m5_dec, rebalance_dates)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    QUALITY_DIR.mkdir(parents=True, exist_ok=True)
    sig_df.to_csv(TABLES_DIR / "statistical_significance_summary.csv", index=False, encoding="utf-8-sig")
    attr_df.to_csv(TABLES_DIR / "regime_attribution_summary.csv", index=False, encoding="utf-8-sig")
    cost_df.to_csv(TABLES_DIR / "cost_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    topk_df.to_csv(TABLES_DIR / "topk_sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    md = [
        "# Econometric Validation, Regime Attribution & Cost Sensitivity Report",
        "",
        "## 1. Newey-West HAC (5 lags) & Block Bootstrap Sharpe Tests",
        "```text",
        sig_df.to_string(index=False),
        "```",
        "",
        "## 2. Four-State VN-Index Regime Attribution",
        "```text",
        attr_df.to_string(index=False),
        "```",
        "",
        "## 3. HOSE Transaction-Cost & Slippage Sensitivity Grid (30 / 50 / 80 bps RT)",
        "```text",
        cost_df.to_string(index=False),
        "```",
        "",
        "## 4. Portfolio Concentration Sensitivity (`top_k` = 2, 3, 4 on M5)",
        "```text",
        topk_df.to_string(index=False),
        "```",
    ]
    (QUALITY_DIR / "statistical_validation_report.md").write_text("\n".join(md), encoding="utf-8")
    logger.info("Saved econometric significance, regime attribution, and cost sensitivity tables.")
    return sig_df, attr_df, cost_df


if __name__ == "__main__":
    s_df, a_df, c_df = run_full_statistical_report()
    print("\n=== STATISTICAL SIGNIFICANCE (NEWEY-WEST & BLOCK BOOTSTRAP) ===")
    print(s_df.to_string(index=False))
    print("\n=== COST SENSITIVITY GRID ===")
    print(c_df.to_string(index=False))
