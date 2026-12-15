"""BM02 Proposal Alignment Closures: 3-Class Accuracy/F1, Val(2025) vs Test(2026), & Causal Event Study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

from src.agents.orchestrator import MultiAgentOrchestrator, allocate_weights_with_hysteresis
from src.backtest.engine import BacktestConfig, run_backtest
from src.eventstudy.car import run_market_model_event_study
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.regime.detector import detect_market_regimes
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("bm02_alignment")

CLASS_ORDER = ["DOWN", "SIDEWAYS", "UP"]


def _label_true_3class(rets: pd.Series, band: float = 0.01) -> pd.Series:
    arr = pd.to_numeric(rets, errors="coerce")
    return pd.Series(
        np.where(arr > band, "UP", np.where(arr < -band, "DOWN", "SIDEWAYS")),
        index=rets.index,
    )


def _label_pred_numeric_3class(preds: pd.Series, thr: float) -> pd.Series:
    arr = pd.to_numeric(preds, errors="coerce")
    return pd.Series(
        np.where(arr > thr, "UP", np.where(arr < -thr, "DOWN", "SIDEWAYS")),
        index=preds.index,
    )


def _label_pred_action_3class(actions: pd.Series) -> pd.Series:
    s = actions.astype(str).str.upper().str.strip()
    return s.map({"BUY": "UP", "B": "UP", "REDUCE": "DOWN", "R": "DOWN", "SELL": "DOWN"}).fillna("SIDEWAYS")


def _score_3class(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, Any]:
    yt = y_true.astype(str)
    yp = y_pred.astype(str)
    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=CLASS_ORDER, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=CLASS_ORDER, average="weighted", zero_division=0))
    per_cls = f1_score(yt, yp, labels=CLASS_ORDER, average=None, zero_division=0)
    bin_up_acc = float(((yt == "UP") == (yp == "UP")).mean())
    return {
        "n_samples": int(len(yt)),
        "accuracy_3class": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "f1_down": round(float(per_cls[0]), 4),
        "f1_sideways": round(float(per_cls[1]), 4),
        "f1_up": round(float(per_cls[2]), 4),
        "binary_up_accuracy": round(bin_up_acc, 4),
    }


def compute_3class_classification_metrics(
    oos_preds: pd.DataFrame,
    tables_dir: Optional[Path] = None,
    band: float = 0.01,
) -> pd.DataFrame:
    """Compute BM02 3-class trend metrics (`UP / SIDEWAYS / DOWN`: Accuracy, Macro-F1)."""
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR
    oos = oos_preds.copy()
    oos["date"] = pd.to_datetime(oos["date"]).dt.normalize()
    oos_valid = oos.dropna(subset=["fwd_ret_exec_5d"]).copy()
    oos_valid["y_true_3c"] = _label_true_3class(oos_valid["fwd_ret_exec_5d"], band=band)

    rows: List[Dict[str, Any]] = []

    ml_specs = [
        ("ML_Ridge", "pred_ML_Ridge", 0.005),
        ("ML_Logistic", "pred_ML_Logistic", 0.03),
        ("ML_HistGB", "pred_ML_HistGB", 0.005),
        ("ML_XGBoost", "pred_ML_XGBoost", 0.005),
        ("ML_MLP", "pred_ML_MLP", 0.03),
    ]
    for m_name, pcol, thr in ml_specs:
        if pcol not in oos_valid.columns:
            continue
        for w_label, sub in [
            ("Full_OOS_2022_2026", oos_valid),
            ("Test_2026", oos_valid[oos_valid["date"] >= pd.Timestamp("2026-01-01")]),
        ]:
            s = sub.dropna(subset=[pcol])
            if s.empty:
                continue
            yp = _label_pred_numeric_3class(s[pcol], thr=thr)
            rows.append({
                "window": w_label,
                "model": m_name,
                **_score_3class(s["y_true_3c"], yp),
            })

    agent_files = [
        ("M5_rule", t_dir / "multi_agent_decisions_m5.csv"),
        ("M5_llm_v1", t_dir / "multi_agent_decisions_m5_llm.csv"),
        ("M5_llm_v2", t_dir / "multi_agent_decisions_m5_llm_v2.csv"),
        ("M5_llm_v2_pit31", t_dir / "multi_agent_decisions_m5_llm_v2_pit31.csv"),
        ("M6_SelfLearning_LLM_Compact", t_dir / "multi_agent_decisions_m6_self_learning.csv"),
    ]
    truth_panel = oos_valid[["date", "ticker", "y_true_3c"]].copy()

    for m_name, csv_p in agent_files:
        if not csv_p.is_file():
            continue
        dec = pd.read_csv(csv_p, parse_dates=["date"])
        dec["date"] = pd.to_datetime(dec["date"]).dt.normalize()
        merged = dec.merge(truth_panel, on=["date", "ticker"], how="inner")
        if merged.empty or "judge_action" not in merged.columns:
            continue

        windows: List[Tuple[str, pd.DataFrame]] = [
            ("Full_OOS_2022_2026" if m_name == "M5_rule" else "Live_60Dates_2025_2026", merged),
            ("Test_2026", merged[merged["date"] >= pd.Timestamp("2026-01-01")]),
        ]
        for w_label, sub in windows:
            if sub.empty:
                continue
            yp = _label_pred_action_3class(sub["judge_action"])
            rows.append({
                "window": w_label,
                "model": m_name,
                **_score_3class(sub["y_true_3c"], yp),
            })

    out_df = pd.DataFrame(rows)
    out_csv = t_dir / "bm02_3class_classification_metrics.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved 3-class Accuracy/F1 table -> {out_csv} ({len(out_df)} rows)")
    return out_df


def _eval_backtest_window(
    mkt_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    bt_cfg: BacktestConfig,
    dec_df: Optional[pd.DataFrame],
    truth_panel: pd.DataFrame,
) -> Dict[str, Any]:
    s_ts = pd.to_datetime(start_date).normalize()
    e_ts = pd.to_datetime(end_date).normalize()
    mkt_sub = mkt_df[(mkt_df["date"] >= s_ts) & (mkt_df["date"] <= e_ts)].copy()
    sig_sub = sig_df[(sig_df["date"] >= s_ts) & (sig_df["date"] <= e_ts)].copy()
    if sig_sub.empty and not mkt_sub.empty:
        # Handle Buy & Hold initiated before `s_ts`: initialize equal weight on first date of window
        first_d = pd.to_datetime(mkt_sub["date"].min()).normalize()
        tickers = sorted(mkt_sub["ticker"].unique().tolist())
        sig_sub = pd.DataFrame([{"date": first_d, "ticker": t, "target_weight": 1.0 / len(tickers)} for t in tickers])

    res = run_backtest(mkt_sub[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]], sig_sub, bt_cfg)
    m = res.metrics

    acc3 = np.nan
    mf1 = np.nan
    if dec_df is not None and "judge_action" in dec_df.columns:
        d_sub = dec_df[(dec_df["date"] >= s_ts) & (dec_df["date"] <= e_ts)].merge(
            truth_panel, on=["date", "ticker"], how="inner"
        )
        if not d_sub.empty:
            sc = _score_3class(d_sub["y_true_3c"], _label_pred_action_3class(d_sub["judge_action"]))
            acc3 = sc["accuracy_3class"]
            mf1 = sc["macro_f1"]

    return {
        "n_sessions": m["n_sessions"],
        "total_return": m["total_return"],
        "cagr": m["cagr"],
        "sharpe_ratio": m["sharpe_ratio"],
        "max_drawdown": m["max_drawdown"],
        "excess_return": m["excess_return"],
        "n_executed_trades": m["n_executed_trades"],
        "accuracy_3class": acc3,
        "macro_f1": mf1,
    }


def compute_val2025_vs_test2026_split(
    tech_df: pd.DataFrame,
    oos_preds: pd.DataFrame,
    tables_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Compute exact BM02 temporal split: Val (2025) vs Test (01/2026–09/2026)."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR

    tech = tech_df.copy()
    tech["date"] = pd.to_datetime(tech["date"]).dt.normalize()
    oos = oos_preds.copy()
    oos["date"] = pd.to_datetime(oos["date"]).dt.normalize()

    pred_cols = [c for c in oos.columns if c.startswith("pred_")]
    merged = tech.merge(oos[["date", "ticker"] + pred_cols], on=["date", "ticker"], how="inner", validate="one_to_one")
    merged = detect_market_regimes(merged)
    merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)

    truth_panel = oos.dropna(subset=["fwd_ret_exec_5d"])[["date", "ticker", "fwd_ret_exec_5d"]].copy()
    truth_panel["y_true_3c"] = _label_true_3class(truth_panel["fwd_ret_exec_5d"], band=0.01)

    oos_dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    full_rebal = [oos_dates[i] for i in range(0, len(oos_dates), rebal_n)]
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)
    all_tickers = sorted(merged["ticker"].unique().tolist())

    sig_m1 = pd.DataFrame([{"date": full_rebal[0], "ticker": t, "target_weight": 1.0 / len(all_tickers)} for t in all_tickers])
    sig_m2 = allocate_weights_with_hysteresis(
        merged.assign(_no_cap=1.0), full_rebal, score_col="pred_ML_Logistic", exposure_col="_no_cap",
        top_k=eff_top_k, entry_threshold=0.0, hold_threshold=0.0, switch_margin=0.0,
    )
    sig_m3 = allocate_weights_with_hysteresis(
        merged, full_rebal, score_col="pred_ML_Logistic", exposure_col="max_equity_exposure",
        top_k=eff_top_k, entry_threshold=0.01, hold_threshold=-0.015, switch_margin=0.04,
    )

    rows: List[Dict[str, Any]] = []
    full_strats: List[Tuple[str, pd.DataFrame, Optional[pd.DataFrame]]] = [
        ("M1_BuyHold_7Banks", sig_m1, None),
        ("M2_ML_Logistic_PosFilter", sig_m2, None),
        ("M3_ML_Regime_Hysteresis", sig_m3, None),
    ]
    m5_p = t_dir / "multi_agent_decisions_m5.csv"
    if m5_p.is_file():
        d_m5 = pd.read_csv(m5_p, parse_dates=["date"])
        d_m5["date"] = pd.to_datetime(d_m5["date"]).dt.normalize()
        sig_m5 = allocate_weights_with_hysteresis(
            d_m5, full_rebal, score_col="judge_score", exposure_col="max_equity_exposure",
            top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
        )
        full_strats.append(("M5_Hybrid_ML_MultiAgent_rule", sig_m5, d_m5))

    for label, sig_df, dec_df in full_strats:
        for split_name, s_d, e_d in [
            ("Val_2025", pd.Timestamp("2025-01-02"), pd.Timestamp("2025-12-31")),
            ("Test_2026", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")),
        ]:
            metrics = _eval_backtest_window(merged, sig_df, s_d, e_d, bt_cfg, dec_df, truth_panel)
            rows.append({"split": split_name, "strategy": label, **metrics})

    # Live LLM strategies covering 2025-07-22 .. 2026-09-30
    live_specs = [
        ("M5_llm_v1", t_dir / "multi_agent_decisions_m5_llm.csv"),
        ("M5_llm_v2", t_dir / "multi_agent_decisions_m5_llm_v2.csv"),
        ("M5_llm_v2_pit31", t_dir / "multi_agent_decisions_m5_llm_v2_pit31.csv"),
        ("M6_SelfLearning_LLM_Compact", t_dir / "multi_agent_decisions_m6_self_learning.csv"),
    ]
    for label, csv_p in live_specs:
        if not csv_p.is_file():
            continue
        dec = pd.read_csv(csv_p, parse_dates=["date"])
        dec["date"] = pd.to_datetime(dec["date"]).dt.normalize()
        reb = list(pd.DatetimeIndex(sorted(dec["date"].unique())))
        sig = allocate_weights_with_hysteresis(
            dec, reb, score_col="judge_score", exposure_col="max_equity_exposure",
            top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
        )
        for split_name, s_d, e_d in [
            ("Val_2025_H2", reb[0], pd.Timestamp("2025-12-31")),
            ("Test_2026", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-09-30")),
        ]:
            metrics = _eval_backtest_window(merged, sig, s_d, e_d, bt_cfg, dec, truth_panel)
            rows.append({"split": split_name, "strategy": label, **metrics})

    out_df = pd.DataFrame(rows)
    out_csv = t_dir / "bm02_val2025_vs_test2026_split.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved Val(2025) vs Test(2026) split -> {out_csv} ({len(out_df)} rows)")
    return out_df


def run_causal_event_study_integration_ablation(
    tech_df: pd.DataFrame,
    oos_preds: pd.DataFrame,
    news_df: Optional[pd.DataFrame],
    tables_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Calibrate Event Study CAR priors strictly on `<= 2025-12-31`, test OOS on `Test 2026`."""
    cfg = load_config()
    rebal_n = int(cfg.get("trading", {}).get("decision_every_n_days", 5))
    eff_top_k = int(cfg.get("trading", {}).get("top_k", 3))
    t_dir = Path(tables_dir) if tables_dir else TABLES_DIR

    if news_df is None or news_df.empty:
        return pd.DataFrame()

    ndf = news_df.copy()
    ndf["effective_date"] = pd.to_datetime(ndf["effective_date"], errors="coerce").dt.normalize()
    val_cutoff = pd.Timestamp("2025-12-31")
    cal_events = ndf[
        (ndf["extraction_status"] == "LLM_EXTRACTED")
        & (ndf["materiality"].isin(["high", "medium"]))
        & (ndf["event_type"] != "routine_admin")
        & (ndf["effective_date"] <= val_cutoff)
    ].drop_duplicates(subset=["ticker", "effective_date", "event_type"]).copy()

    # Run Market-Model Event Study strictly on Val <= 2025-12-31 events
    _, cal_sum = run_market_model_event_study(
        market_df=tech_df,
        events_df=cal_events,
        event_date_col="effective_date",
        event_type_col="event_type",
        pre_days=3,
        post_days=5,
    )
    event_priors: Dict[str, float] = {}
    if not cal_sum.empty:
        for _, r in cal_sum.iterrows():
            if int(r["n_events"]) >= 3 and pd.notna(r.get("mean_car_0_to_5")):
                event_priors[str(r["event_type"])] = round(float(r["mean_car_0_to_5"]), 5)

    tech = tech_df.copy()
    tech["date"] = pd.to_datetime(tech["date"]).dt.normalize()
    tech = tech.sort_values(["ticker", "date"])
    g = tech.groupby("ticker")["Open"]
    tech["fwd5"] = g.shift(-6) / g.shift(-1) - 1.0

    oos = oos_preds.copy()
    oos["date"] = pd.to_datetime(oos["date"]).dt.normalize()
    pred_cols = [c for c in oos.columns if c.startswith("pred_")]
    merged = tech.merge(oos[["date", "ticker"] + pred_cols], on=["date", "ticker"], how="inner", validate="one_to_one")
    merged = detect_market_regimes(merged)
    test_2026 = merged[merged["date"] >= pd.Timestamp("2026-01-01")].sort_values(["date", "ticker"]).reset_index(drop=True)

    cal = pd.DatetimeIndex(sorted(tech["date"].unique()))
    strict_fund, _ = build_track_b_pit_fundamental_tables(market_calendar=cal)

    t26_dates = pd.DatetimeIndex(sorted(test_2026["date"].unique()))
    rebal_26 = [t26_dates[i] for i in range(0, len(t26_dates), rebal_n)]
    mkt_26 = test_2026[["date", "ticker", "Open", "Close", "Volume", "VNI_Close"]].copy()
    bt_cfg = BacktestConfig(allow_unverified_fundamentals=False)

    truth_26 = oos[oos["date"] >= pd.Timestamp("2026-01-01")].dropna(subset=["fwd_ret_exec_5d"])[
        ["date", "ticker", "fwd_ret_exec_5d"]
    ].copy()
    truth_26["y_true_3c"] = _label_true_3class(truth_26["fwd_ret_exec_5d"], band=0.01)

    rows: List[Dict[str, Any]] = []
    for label, priors in [
        ("Test2026_NoEventStudyPrior", None),
        ("Test2026_WithCausalEventStudyPrior", event_priors),
    ]:
        orch = MultiAgentOrchestrator(mode="rule", event_study_priors=priors)
        score_rows = []
        n_adjusted = 0
        for d in rebal_26:
            day_p = test_2026[test_2026["date"] == d]
            snaps = orch.evaluate_day(day_p, fundamental_df=strict_fund, news_df=ndf, ml_prior_col="pred_ML_Logistic")
            for s in snaps:
                if "(EventStudy prior active)" in s.news.rationale:
                    n_adjusted += 1
                score_rows.append({
                    "date": pd.to_datetime(s.as_of).normalize(),
                    "ticker": s.ticker,
                    "judge_score": s.judge.target_score,
                    "judge_action": s.judge.action,
                    "max_equity_exposure": s.regime.max_equity_exposure,
                })
        dec_df = pd.DataFrame(score_rows)
        sig_df = allocate_weights_with_hysteresis(
            dec_df, rebal_26, score_col="judge_score", exposure_col="max_equity_exposure",
            top_k=eff_top_k, entry_threshold=0.06, hold_threshold=-0.10, switch_margin=0.22,
        )
        res = run_backtest(mkt_26, sig_df, bt_cfg)

        ev_ic = dec_df.merge(test_2026[["date", "ticker", "fwd5"]], on=["date", "ticker"], how="left").dropna(subset=["fwd5"])
        ics = [float(spearmanr(grp["judge_score"], grp["fwd5"]).correlation) for _, grp in ev_ic.groupby("date") if grp["judge_score"].nunique() > 1]
        d_cls = dec_df.merge(truth_26, on=["date", "ticker"], how="inner")
        sc_cls = _score_3class(d_cls["y_true_3c"], _label_pred_action_3class(d_cls["judge_action"])) if not d_cls.empty else {"accuracy_3class": np.nan, "macro_f1": np.nan}

        m = res.metrics
        rows.append({
            "variant": label,
            "n_sessions": m["n_sessions"],
            "n_news_adjusted": int(n_adjusted),
            "total_return": m["total_return"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "excess_return": m["excess_return"],
            "mean_rank_ic": round(float(np.mean(ics)) if ics else 0.0, 4),
            "accuracy_3class": sc_cls["accuracy_3class"],
            "macro_f1": sc_cls["macro_f1"],
            "n_executed_trades": m["n_executed_trades"],
            "event_priors_json": json.dumps(priors or {}, ensure_ascii=False),
        })

    out_df = pd.DataFrame(rows)
    out_csv = t_dir / "bm02_event_study_integration_ablation.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved Causal Event Study integration ablation -> {out_csv}")
    return out_df


def run_all_bm02_alignments() -> None:
    tech_df = pd.read_parquet(RESEARCH_DATA_DIR / "technical_features_v1_1.parquet")
    oos_preds = pd.read_parquet(TABLES_DIR / "track_a_oos_predictions.parquet")
    news_p = RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    news_df = pd.read_parquet(news_p) if news_p.is_file() else None

    c3 = compute_3class_classification_metrics(oos_preds)
    sp = compute_val2025_vs_test2026_split(tech_df, oos_preds)
    ev = run_causal_event_study_integration_ablation(tech_df, oos_preds, news_df)

    print("\n=== BM02 3-CLASS CLASSIFICATION (UP / SIDEWAYS / DOWN) ===")
    print(c3.to_string(index=False))
    print("\n=== BM02 VAL(2025) VS TEST(01/2026-09/2026) TEMPORAL SPLIT ===")
    print(sp.to_string(index=False))
    print("\n=== CAUSAL EVENT STUDY INTEGRATION ON TEST 2026 ===")
    print(ev.drop(columns=["event_priors_json"], errors="ignore").to_string(index=False))


if __name__ == "__main__":
    run_all_bm02_alignments()
