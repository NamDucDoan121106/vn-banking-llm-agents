"""Autonomous Real-Time Data-Updating & Investment Evaluation Bot (`outputs/live_bot/`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.agents.schemas import MultiAgentSnapshot
from src.agents.self_learning_bot import SelfLearningHOSEBot
from src.exchange.order_book import round_to_hose_lot
from src.experiments.baselines import TECH_FEATURE_COLS, _build_model_registry, prepare_track_a_features
from src.features.labels import build_forward_labels
from src.live.data_updater import DEFAULT_BANK_TICKERS, sync_all_live_data
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.models.ensemble_3class import (
    CalibratedEnsemble3Class,
    build_multimodal_feature_panel,
    classify_conviction_tier,
    walk_forward_predict,
)
from src.regime.detector import detect_market_regimes
from src.reporting.bm02_alignment import _score_3class
from src.reporting.llm_audit import REF_INPUT_USD_PER_1M, REF_OUTPUT_USD_PER_1M, VND_PER_USD
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import DATA_DIR, OUTPUTS_DIR, TABLES_DIR

logger = setup_logger("live_realtime_bot")

PRICE_SCALE_TO_VND = 1000.0

_EVENT_TYPE_VI: Dict[str, str] = {
    "earnings": "KQKD / Lợi nhuận",
    "dividend_capital": "Cổ tức / Tăng vốn",
    "governance_management": "Quản trị / HĐQT",
    "credit_macro_policy": "Tín dụng / Vĩ mô",
    "risk_legal": "Rủi ro / Pháp lý",
    "market_commentary": "Nhận định thị trường",
    "routine_admin": "Hành chính",
}

_SENTIMENT_VI: Dict[str, str] = {
    "positive": "Tích cực",
    "neutral": "Trung tính",
    "negative": "Tiêu cực",
}

_MATERIALITY_VI: Dict[str, str] = {
    "high": "Cao",
    "medium": "Trung bình",
    "low": "Thấp",
}


def _translate_playbook_rule_vi(rule: str) -> str:
    """Translate standard English self-learning playbook rules into Vietnamese."""
    r = str(rule or "").strip()
    low = r.lower()
    if "z5 is below -1.2" in low or "mean reversion" in low:
        return "Chỉ vào lệnh bắt nhịp hồi (pullback) khi chỉ số lệch chuẩn 5 phiên z5 < -1.2 để tránh bắt đáy sớm."
    if "negative z5 momentum" in low or "avoid high-conviction" in low:
        return "Hạn chế mở vị thế tỷ trọng lớn khi động lượng ngắn hạn z5 đang suy yếu âm sâu."
    if "fundamental carry" in low:
        return "Ưu tiên cổ phiếu có nền tảng cơ bản BCTC PIT vững (ROE/tăng trưởng cao), bỏ qua nhiễu tin ngắn hạn."
    if "anchor on qprior" in low or "75% anchor" in low:
        return "Giữ 75% neo định lượng theo ML Prior, chỉ điều chỉnh tối đa ±0.25 từ hội đồng tác tử để ổn định."
    return r


def _format_live_rationale_vi(snap: MultiAgentSnapshot, rsi_val: float, mom5_pct: float) -> str:
    """Produce concise Vietnamese rationale aligned with action and agent scores."""
    act = snap.judge.action
    js = float(snap.judge.target_score)
    tech = float(snap.technical.score)
    fund = float(snap.fundamental.score)
    news = float(snap.news.score)
    reg_name = snap.regime.regime

    drivers: List[str] = []
    if fund >= 0.25:
        drivers.append(f"BCTC PIT tích cực ({fund:+.2f})")
    elif fund <= -0.15:
        drivers.append(f"BCTC PIT kém tích cực ({fund:+.2f})")
    if tech >= 0.08:
        drivers.append(f"kỹ thuật hỗ trợ hồi ({tech:+.2f}, RSI14={rsi_val:.1f})")
    elif tech <= -0.10:
        drivers.append(f"kỹ thuật yếu ({tech:+.2f}, Mom5d={mom5_pct:+.1f}%)")
    if news >= 0.10:
        drivers.append(f"tin tức thuận lợi ({news:+.2f})")
    elif news <= -0.10:
        drivers.append(f"tin tức kém thuận lợi ({news:+.2f})")

    detail = "; ".join(drivers) if drivers else f"RSI14={rsi_val:.1f}, Mom5d={mom5_pct:+.1f}%"
    if act == "BUY":
        return f"Ưu tiên giải ngân có kiểm soát trong {reg_name} (Judge {js:+.3f}): {detail}."
    if act == "REDUCE":
        return f"Giữ thế phòng thủ / giảm tỷ trọng trong {reg_name} (Judge {js:+.3f}): {detail}."
    return f"Quan sát nắm giữ cân bằng (Judge {js:+.3f}): {detail}."


def _score_latest_day_with_ml(
    tech_df: pd.DataFrame,
    fundamental_df: Optional[pd.DataFrame] = None,
    news_df: Optional[pd.DataFrame] = None,
    horizon_h: int = 5,
) -> pd.DataFrame:
    """Train legacy ML baselines and Multi-Modal 3-Class Ensemble strictly on matured labels."""
    feat = prepare_track_a_features(tech_df)
    panel = build_forward_labels(feat, horizon_h=horizon_h)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    latest_date = pd.to_datetime(panel["date"].max()).normalize()

    matured = panel[
        (panel["label_available_date"].notna())
        & (pd.to_datetime(panel["label_available_date"]).dt.normalize() <= latest_date)
        & (panel["target_outperform_5d"].notna())
    ].copy()

    latest_panel = detect_market_regimes(panel)[panel["date"] == latest_date].copy()
    latest_panel = latest_panel.sort_values("ticker").reset_index(drop=True)

    registry = _build_model_registry(seed=42)
    valid_cols = [c for c in TECH_FEATURE_COLS if matured[c].notna().any()]
    X_train = matured[valid_cols]
    y_train = matured["target_outperform_5d"].to_numpy(dtype=int)
    X_latest = latest_panel[valid_cols]

    for m_name in ("ML_Logistic", "ML_MLP"):
        if m_name in registry and len(matured) >= 50 and valid_cols:
            _, est = registry[m_name]
            est.fit(X_train, y_train)
            prob = est.predict_proba(X_latest)[:, 1]
            latest_panel[f"pred_{m_name}"] = prob - 0.5
        else:
            latest_panel[f"pred_{m_name}"] = 0.0

    # Multi-Modal 3-Class Calibrated Ensemble (`DOWN / SIDEWAYS / UP`, ±1% band)
    try:
        mm_panel = build_multimodal_feature_panel(
            tech_df,
            fundamental_df=fundamental_df,
            news_df=news_df,
            horizon_h=horizon_h,
            band=0.01,
        )
        mm_avail = pd.to_datetime(mm_panel["label_available_date"], errors="coerce").dt.normalize()
        mm_matured = mm_panel[
            mm_avail.notna() & (mm_avail <= latest_date) & mm_panel["fwd_ret_exec_5d"].notna()
        ].copy()
        mm_latest = mm_panel[mm_panel["date"] == latest_date].sort_values("ticker").copy()
        ens = CalibratedEnsemble3Class(decay=0.25, seed=42)
        ens.fit(mm_matured, ref_date=latest_date)
        ens_pred = ens.predict_proba_df(mm_latest)
        ens_pred["ticker"] = mm_latest["ticker"].to_numpy()
        drop_old = [
            c
            for c in ("prob_down", "prob_sideways", "prob_up", "pred_ML_Ensemble3C", "pred_3c_label")
            if c in latest_panel.columns
        ]
        if drop_old:
            latest_panel = latest_panel.drop(columns=drop_old)
        latest_panel = latest_panel.merge(ens_pred, on="ticker", how="left")
    except Exception as exc:
        logger.warning(f"3-class ensemble scoring fallback to uniform priors: {exc}")
        latest_panel["prob_down"] = 1.0 / 3.0
        latest_panel["prob_sideways"] = 1.0 / 3.0
        latest_panel["prob_up"] = 1.0 / 3.0
        latest_panel["pred_ML_Ensemble3C"] = 0.0
        latest_panel["pred_3c_label"] = "SIDEWAYS"

    return latest_panel


def compute_rolling_live_self_eval(
    tech_df: pd.DataFrame,
    fundamental_df: Optional[pd.DataFrame] = None,
    news_df: Optional[pd.DataFrame] = None,
    cache_path: Optional[Path] = None,
    audit_csv_path: Optional[Path] = None,
    lookback_sessions: int = 90,
    horizon_h: int = 5,
) -> Dict[str, Any]:
    """Compute (or return cached) rolling OOS self-evaluation + frozen benchmark table."""
    schema_version = 2
    latest_date = (
        pd.to_datetime(tech_df["date"]).max().strftime("%Y-%m-%d")
        if (tech_df is not None and not tech_df.empty)
        else ""
    )

    oos_benchmark: List[Dict[str, Any]] = []
    aud_path = Path(audit_csv_path) if audit_csv_path else (TABLES_DIR / "accuracy_post_fix_audit.csv")
    if aud_path.is_file():
        try:
            adf = pd.read_csv(aud_path)
            oos_benchmark = json.loads(adf.to_json(orient="records"))
        except Exception as exc:
            logger.warning(f"Could not read OOS audit CSV {aud_path}: {exc}")

    c_path = Path(cache_path) if cache_path else None
    if c_path is not None and c_path.is_file() and latest_date:
        try:
            cached = json.loads(c_path.read_text(encoding="utf-8"))
            if cached.get("schema_version") == schema_version and cached.get("as_of") == latest_date:
                cached["oos_benchmark"] = oos_benchmark
                return cached
        except Exception:
            pass

    rolling_live: Dict[str, Any] = {
        "lookback_sessions": int(lookback_sessions),
        "n_samples": 0,
        "date_from": "",
        "date_to": "",
        "accuracy_3class": None,
        "macro_f1": None,
        "buy_hit_rate": None,
        "sell_hit_rate": None,
        "mean_rank_ic": None,
        "hc_buy_hit_rate": None,
        "hc_signals": 0,
    }
    try:
        from scipy.stats import spearmanr

        mm_panel = build_multimodal_feature_panel(
            tech_df,
            fundamental_df=fundamental_df,
            news_df=news_df,
            horizon_h=horizon_h,
            band=0.01,
        )
        matured = mm_panel[mm_panel["fwd_ret_exec_5d"].notna() & mm_panel["label_available_date"].notna()].copy()
        mat_dates = sorted(matured["date"].unique())
        recent_dates = mat_dates[-max(15, int(lookback_sessions)):]
        eval_grid = recent_dates[::5]
        if len(eval_grid) >= 2:
            preds = walk_forward_predict(
                mm_panel,
                eval_dates=eval_grid,
                refit_every_days=90,
                decay=0.25,
                seed=42,
            )
            if not preds.empty:
                sc = _score_3class(preds["y_true_3c"], preds["pred_3c_label"])
                ret = pd.to_numeric(preds["fwd_ret_exec_5d"], errors="coerce")
                up_m = (preds["pred_3c_label"] == "UP") & ret.notna()
                dn_m = (preds["pred_3c_label"] == "DOWN") & ret.notna()
                buy_hit = round(float((ret[up_m] > 0).mean()), 4) if up_m.any() else None
                sell_hit = round(float((ret[dn_m] < 0).mean()), 4) if dn_m.any() else None

                tiers = [
                    classify_conviction_tier(pu, ps, pdn, veto_severity="NONE")[0]
                    for pu, ps, pdn in zip(preds["prob_up"], preds["prob_sideways"], preds["prob_down"])
                ]
                preds["_tier"] = tiers
                hc_up = (preds["_tier"] == "HIGH") & up_m
                hc_buy = round(float((ret[hc_up] > 0).mean()), 4) if hc_up.any() else None

                ics: List[float] = []
                for _, grp in preds.groupby("date"):
                    s = pd.to_numeric(grp["pred_ML_Ensemble3C"], errors="coerce")
                    y = pd.to_numeric(grp["fwd_ret_exec_5d"], errors="coerce")
                    ok = s.notna() & y.notna()
                    if ok.sum() >= 5 and s[ok].nunique() > 1 and y[ok].nunique() > 1:
                        rho, _ = spearmanr(s[ok], y[ok])
                        if np.isfinite(rho):
                            ics.append(float(rho))

                rolling_live = {
                    "lookback_sessions": int(lookback_sessions),
                    "n_samples": int(sc["n_samples"]),
                    "date_from": pd.to_datetime(preds["date"].min()).strftime("%Y-%m-%d"),
                    "date_to": pd.to_datetime(preds["date"].max()).strftime("%Y-%m-%d"),
                    "accuracy_3class": sc["accuracy_3class"],
                    "macro_f1": sc["macro_f1"],
                    "buy_hit_rate": buy_hit,
                    "sell_hit_rate": sell_hit,
                    "mean_rank_ic": round(float(np.mean(ics)), 4) if ics else None,
                    "hc_buy_hit_rate": hc_buy,
                    "hc_signals": int((preds["_tier"] == "HIGH").sum()),
                }
    except Exception as exc:
        logger.warning(f"Rolling live self-eval failed gracefully: {exc}")

    payload = {
        "schema_version": schema_version,
        "as_of": latest_date,
        "computed_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
        "rolling_live": rolling_live,
        "oos_benchmark": oos_benchmark,
    }
    if c_path is not None and latest_date:
        try:
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"Could not cache live model eval to {c_path}: {exc}")
    return payload


def _load_self_learning_state(bot: SelfLearningHOSEBot, mem_path: Path) -> None:
    if not mem_path.is_file():
        return
    try:
        raw = json.loads(mem_path.read_text(encoding="utf-8"))
        if isinstance(raw.get("weights_by_regime"), dict):
            for reg, wmap in raw["weights_by_regime"].items():
                if isinstance(wmap, dict):
                    bot.hedge_learner.weights_by_regime[reg] = {k: float(v) for k, v in wmap.items()}
        if isinstance(raw.get("playbook_rules"), list) and raw["playbook_rules"]:
            bot.memory.playbook_rules = [str(r) for r in raw["playbook_rules"][:4]]
    except Exception as exc:
        logger.warning(f"Could not restore self-learning memory from {mem_path}: {exc}")


def _load_frozen_event_priors(ablation_csv: Path) -> Dict[str, float]:
    if not ablation_csv.is_file():
        return {}
    try:
        df = pd.read_csv(ablation_csv)
        sub = df[df["variant"] == "Test2026_WithCausalEventStudyPrior"]
        if not sub.empty and pd.notna(sub["event_priors_json"].iloc[0]):
            return {k: float(v) for k, v in json.loads(str(sub["event_priors_json"].iloc[0])).items()}
    except Exception:
        pass
    return {}


def _build_recommended_orders(
    snaps: List[MultiAgentSnapshot],
    latest_panel: pd.DataFrame,
    portfolio_path: Path,
    initial_capital_vnd: float = 500_000_000.0,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Compute actionable HOSE Lot-100 recommendations against persistent portfolio state."""
    if portfolio_path.is_file():
        state = json.loads(portfolio_path.read_text(encoding="utf-8"))
    else:
        state = {
            "initial_capital_vnd": float(initial_capital_vnd),
            "cash_vnd": float(initial_capital_vnd),
            "positions": {},  # ticker -> {shares, avg_cost_vnd}
            "last_eval_date": "",
        }

    close_by_t = {
        str(r["ticker"]): float(r["Close"]) * PRICE_SCALE_TO_VND
        for _, r in latest_panel.iterrows()
    }
    cash = float(state.get("cash_vnd", initial_capital_vnd))
    positions = dict(state.get("positions", {}))

    stock_val = sum(float(p["shares"]) * close_by_t.get(t, float(p["avg_cost_vnd"])) for t, p in positions.items())
    nav = cash + stock_val

    dec_df = pd.DataFrame([
        {
            "date": pd.to_datetime(s.as_of).normalize(),
            "ticker": s.ticker,
            "judge_score": s.judge.target_score,
            "max_equity_exposure": s.regime.max_equity_exposure,
        }
        for s in snaps
    ])
    d_cur = dec_df["date"].iloc[0]
    sig_df = allocate_weights_with_hysteresis(
        dec_df,
        rebalance_dates=[d_cur],
        score_col="judge_score",
        exposure_col="max_equity_exposure",
        top_k=top_k,
        entry_threshold=0.06,
        hold_threshold=-0.10,
        switch_margin=0.22,
    )
    target_w = dict(zip(sig_df["ticker"], sig_df["target_weight"]))

    orders: List[Dict[str, Any]] = []
    for s in sorted(snaps, key=lambda x: x.judge.target_score, reverse=True):
        t = s.ticker
        px = close_by_t.get(t, 0.0)
        cur_sh = int(positions.get(t, {}).get("shares", 0))
        w = float(target_w.get(t, 0.0))
        tgt_sh = round_to_hose_lot((nav * w) / px) if (px > 0 and w > 1e-9) else 0
        delta_sh = tgt_sh - cur_sh
        side = "BUY" if delta_sh >= 100 else ("SELL" if delta_sh <= -100 else "HOLD")
        orders.append({
            "ticker": t,
            "ref_close_vnd": round(px, 0),
            "target_weight_pct": round(w * 100.0, 2),
            "current_shares": cur_sh,
            "target_shares": tgt_sh,
            "delta_shares": int(delta_sh if abs(delta_sh) >= 100 else 0),
            "action_order": side,
            "est_order_vnd": round(abs(delta_sh) * px, 0) if abs(delta_sh) >= 100 else 0.0,
        })

    state["last_eval_date"] = snaps[0].as_of
    state["last_nav_vnd"] = round(nav, 2)
    portfolio_path.parent.mkdir(parents=True, exist_ok=True)
    portfolio_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"nav_vnd": nav, "cash_vnd": cash, "stock_val_vnd": stock_val, "orders": orders, "target_weights": target_w}


def _save_live_outputs(
    out_dir: Path,
    manifest: Dict[str, Any],
    snaps: List[MultiAgentSnapshot],
    latest_panel: pd.DataFrame,
    news_df: Optional[pd.DataFrame],
    fund_df: Optional[pd.DataFrame],
    port_info: Dict[str, Any],
    bot: SelfLearningHOSEBot,
    token_usage: Dict[str, Any],
    mode: str,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    synced_at = str(manifest.get("synced_at", pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat()))
    as_of = snaps[0].as_of if snaps else "N/A"
    reg = snaps[0].regime if snaps else None

    close_by_t = {str(r["ticker"]): float(r["Close"]) * PRICE_SCALE_TO_VND for _, r in latest_panel.iterrows()}
    rsi_by_t = {str(r["ticker"]): float(r.get("rsi_14", 50.0)) for _, r in latest_panel.iterrows()}
    mom5_by_t = {str(r["ticker"]): float(r.get("momentum_5d", 0.0)) * 100.0 for _, r in latest_panel.iterrows()}

    sorted_snaps = sorted(snaps, key=lambda x: x.judge.target_score, reverse=True)
    orders_by_t = {o["ticker"]: o for o in port_info["orders"]}
    vi_rat_by_t = {
        s.ticker: _format_live_rationale_vi(
            s,
            rsi_val=rsi_by_t.get(s.ticker, 50.0),
            mom5_pct=mom5_by_t.get(s.ticker, 0.0),
        )
        for s in sorted_snaps
    }
    vi_rules = [_translate_playbook_rule_vi(r) for r in bot.memory.playbook_rules]

    # Recent breaking news snapshot (newest 8 across 7 banks)
    recent_news: List[Dict[str, Any]] = []
    if news_df is not None and not news_df.empty:
        nd = news_df[news_df["extraction_status"] != "RULE_ROUTINE_ADMIN"].copy()
        nd["pub_sort"] = pd.to_datetime(nd["published_at"], utc=True, errors="coerce")
        nd = nd.sort_values("pub_sort", ascending=False).head(8)
        for _, r in nd.iterrows():
            cat_raw = str(r.get("event_type", ""))
            sent_raw = str(r.get("sentiment", "")).lower()
            mat_raw = str(r.get("materiality", "")).lower()
            recent_news.append({
                "pub": str(r.get("pub_date", ""))[:10],
                "eff": str(r.get("effective_date", ""))[:10],
                "ticker": str(r.get("ticker", "")),
                "cat": _EVENT_TYPE_VI.get(cat_raw, cat_raw),
                "sent": _SENTIMENT_VI.get(sent_raw, sent_raw),
                "score": float(r.get("sentiment_score") or 0.0),
                "mat": _MATERIALITY_VI.get(mat_raw, mat_raw),
                "title": str(r.get("title", ""))[:120],
                "summary": str(r.get("summary_en", ""))[:160],
            })

    # Markdown brief
    ohlcv_m = manifest.get("ohlcv", {})
    news_m = manifest.get("news", {})
    fund_m = manifest.get("fundamentals", {})
    est_cost_vnd = (
        token_usage.get("est_input_tokens", 0) / 1e6 * REF_INPUT_USD_PER_1M
        + token_usage.get("est_output_tokens", 0) / 1e6 * REF_OUTPUT_USD_PER_1M
    ) * VND_PER_USD

    lines: List[str] = [
        "# BÁO CÁO ĐÁNH GIÁ ĐẦU TƯ THỜI GIAN THỰC (LIVE REAL-TIME AI BOT)",
        "",
        f"- **Thời điểm đồng bộ:** `{synced_at}` | **Phiên dữ liệu mới nhất:** `{as_of}` | **Chế độ:** `{mode}`",
        f"- **VN-Index Regime:** `{reg.regime if reg else 'N/A'}` (Trần tỷ trọng cổ phiếu: `{reg.max_equity_exposure * 100:.0f}%`, VNI mom20=`{reg.vni_momentum_20d:+.2%}`, vol20=`{reg.vni_volatility_20d_ann:.1%}`)" if reg else "",
        f"- **Chi phí token chu kỳ này:** `{token_usage.get('est_total_tokens', 0):,}` tokens (`~{est_cost_vnd:.1f} VND`)",
        "",
        "## 1. Trạng thái Đồng bộ Dữ liệu Thời gian thực (`data/live/`)",
        f"- **OHLCV (vnstock):** Đến ngày `{ohlcv_m.get('latest_date', as_of)}` (cộng thêm `{ohlcv_m.get('new_rows_added', 0)}` dòng mới, tổng `{ohlcv_m.get('total_rows', 0):,}` dòng).",
        f"- **Tin tức & CBTT (CafeF):** Thu `{news_m.get('fetched_raw_count', 0)}` bài trang 1, thêm `{news_m.get('new_unique_rows_added', 0)}` tin mới (`LLM={news_m.get('llm_extracted_now', 0)}`, `Admin={news_m.get('rule_admin_now', 0)}`), mới nhất `{news_m.get('latest_published_at', 'N/A')}`.",
        f"- **BCTC Quý (`vnstock Fundamental`):** Quý mới phát hiện: `{fund_m.get('new_quarters_found') or 'Chưa có kỳ mới hơn V12'}` | Độ phủ hiện tại: `{fund_m.get('latest_quarter_by_ticker', {})}`.",
        "",
        "## 2. Xếp hạng Cơ hội Đầu tư 7 Ngân hàng HOSE & Lệnh Tham khảo (Lô 100)",
        "| Hạng | Mã | Giá ĐC (VND) | 5d Mom | RSI14 | Tech | Fund PIT | News PIT | Judge Score | Tín hiệu | Tỷ trọng Mục tiêu | Lệnh Đề xuất | Lý luận AI |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
    ]
    for rank, s in enumerate(sorted_snaps, start=1):
        t = s.ticker
        o = orders_by_t.get(t, {})
        ord_txt = f"{o.get('action_order', 'HOLD')} {abs(o.get('delta_shares', 0)):,}".strip() if o.get("delta_shares", 0) != 0 else "HOLD"
        f_txt = f"{s.fundamental.score:+.2f}" if s.fundamental.pit_status.startswith("VERIFIED") else "N/A"
        lines.append(
            f"| {rank} | **{t}** | {close_by_t.get(t, 0):,.0f} | {mom5_by_t.get(t, 0):+.2f}% | {rsi_by_t.get(t, 50):.1f} | "
            f"{s.technical.score:+.2f} | {f_txt} | {s.news.score:+.2f} | **{s.judge.target_score:+.3f}** | "
            f"{s.judge.action} | {o.get('target_weight_pct', 0):.1f}% | {ord_txt} | {vi_rat_by_t[t]} |"
        )

    lines.extend([
        "",
        "## 3. Tin tức & Công bố Thông tin Mới nhất đã Cấu trúc hóa",
        "| Ngày đăng | Hiệu lực | Mã | Phân loại | Cảm xúc | Trọng yếu | Tiêu đề |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for n in recent_news:
        lines.append(
            f"| {n['pub']} | {n['eff']} | {n['ticker']} | {n['cat']} | {n['sent']} ({n['score']:+.2f}) | {n['mat']} | {n['title']} |"
        )

    lines.extend([
        "",
        "## 4. Playbook Tự học Nhân quả Đang Áp dụng",
    ])
    for idx_r, r in enumerate(vi_rules, start=1):
        lines.append(f"- **R{idx_r}:** {r}")
    lines.append("\n> *Lưu ý học thuật (BM02): Các đánh giá và đề xuất tỷ trọng trên hoàn toàn mang tính tham khảo cho nghiên cứu và mô phỏng, không phải khuyến nghị mua bán chứng khoán thực tế.*")

    brief_p = out_dir / "live_investment_brief.md"
    brief_p.write_text("\n".join(lines), encoding="utf-8")

    # Standalone HTML5 Live Dashboard (auto-refreshes every 60s)
    rows_html = "\n".join(
        f"<tr><td>{i}</td><td><b>{s.ticker}</b></td><td class='num'>{close_by_t.get(s.ticker,0):,.0f}</td>"
        f"<td class='num'>{mom5_by_t.get(s.ticker,0):+.2f}%</td><td class='num'>{rsi_by_t.get(s.ticker,50):.1f}</td>"
        f"<td class='num'>{s.technical.score:+.2f}</td>"
        f"<td class='num'>{f'{s.fundamental.score:+.2f}' if s.fundamental.pit_status.startswith('VERIFIED') else 'N/A'}</td>"
        f"<td class='num'>{s.news.score:+.2f}</td>"
        f"<td class='num'><b>{s.judge.target_score:+.3f}</b></td>"
        f"<td><span class='badge b-{s.judge.action}'>{s.judge.action}</span></td>"
        f"<td class='num'>{orders_by_t.get(s.ticker,{}).get('target_weight_pct',0):.1f}%</td>"
        f"<td><b>{orders_by_t.get(s.ticker,{}).get('action_order','HOLD')} {abs(orders_by_t.get(s.ticker,{}).get('delta_shares',0)):,}</b></td>"
        f"<td class='rat'>{vi_rat_by_t[s.ticker]}</td></tr>"
        for i, s in enumerate(sorted_snaps, start=1)
    )
    news_html = "\n".join(
        f"<tr><td>{n['pub']}</td><td>{n['eff']}</td><td><b>{n['ticker']}</b></td><td>{n['cat']}</td>"
        f"<td>{n['sent']} ({n['score']:+.2f})</td><td>{n['mat']}</td><td>{n['title']}</td></tr>"
        for n in recent_news
    )
    rules_html = "".join(f"<div class='rule'><b>R{i}:</b> {r}</div>" for i, r in enumerate(vi_rules, start=1))

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta http-equiv="refresh" content="60"/>
<title>Live Real-Time HOSE AI Investment Bot</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --green:#2ea043; --red:#f85149; --amber:#d29922; --blue:#58a6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px; font-family:ui-sans-serif,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--text); }}
  .wrap {{ max-width:1420px; margin:0 auto; display:flex; flex-direction:column; gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 18px; }}
  h1 {{ margin:0; font-size:18px; }} h2 {{ margin:0 0 10px 0; font-size:13.5px; color:var(--blue); text-transform:uppercase; }}
  .kpis {{ display:grid; grid-template-columns:repeat(5, minmax(170px,1fr)); gap:10px; }}
  .kpi .lbl {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:16px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:7px; border-bottom:1px solid #21262d; text-align:left; vertical-align:top; }}
  th {{ color:var(--muted); font-size:11px; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .rat {{ font-size:11.5px; color:#c9d1d9; max-width:340px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:700; }}
  .b-BUY {{ background:rgba(46,160,67,.2); color:#3fb950; border:1px solid #2ea043; }}
  .b-REDUCE {{ background:rgba(248,81,73,.2); color:#f85149; border:1px solid #f85149; }}
  .b-HOLD {{ background:rgba(139,148,158,.15); color:#8b949e; border:1px solid #484f58; }}
  .rule {{ background:#0d1117; border-left:3px solid var(--amber); padding:6px 10px; margin:5px 0; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>Trung Tâm Điều Hành Bot Đầu Tư AI HOSE (Tự Động Thu Thập &amp; Đánh Giá)</h1>
    <div style="font-size:12px;color:#8b949e;margin-top:4px;">Đồng bộ lần cuối: {synced_at} | Tự động làm mới trang mỗi 60 giây | Chi phí token lượt này: {token_usage.get('est_total_tokens',0):,} tokens (~{est_cost_vnd:.1f} VND)</div>
  </div>
  <div class="kpis">
    <div class="card kpi"><div class="lbl">Phiên Giá Mới Nhất</div><div class="val">{ohlcv_m.get('latest_date', as_of)} (+{ohlcv_m.get('new_rows_added',0)} dòng)</div></div>
    <div class="card kpi"><div class="lbl">Chế Độ Thị Trường</div><div class="val">{reg.regime if reg else 'N/A'} (Trần {reg.max_equity_exposure*100:.0f}%)</div></div>
    <div class="card kpi"><div class="lbl">Tin Tức Đa Nguồn Mới</div><div class="val">+{news_m.get('new_unique_rows_added',0)} tin (LLM: {news_m.get('llm_extracted_now',0)})</div></div>
    <div class="card kpi"><div class="lbl">BCTC Quý Mới Nhất</div><div class="val">{fund_m.get('latest_quarter_by_ticker',{}).get('VCB','2026-Q3')} ({len(fund_m.get('new_quarters_found',[]))} quý mới)</div></div>
    <div class="card kpi"><div class="lbl">NAV Danh Mục Tham Chiếu</div><div class="val">{port_info['nav_vnd']:,.0f} VND</div></div>
  </div>
  <div class="card">
    <h2>Bảng Điểm Cơ Hội Đầu Tư 7 Ngân Hàng HOSE ({as_of})</h2>
    <table>
      <thead><tr><th>#</th><th>Mã</th><th class="num">Giá ĐC</th><th class="num">Mom5d</th><th class="num">RSI14</th><th class="num">Kỹ thuật</th><th class="num">BCTC</th><th class="num">Tin tức</th><th class="num">Judge</th><th>Tín hiệu</th><th class="num">Mục tiêu</th><th>Lệnh Đề xuất</th><th>Lý luận AI</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Tin Tức &amp; CBTT Trọng Yếu Gần Nhất (Point-in-Time)</h2>
    <table>
      <thead><tr><th>Ngày đăng</th><th>Hiệu lực</th><th>Mã</th><th>Loại</th><th>Cảm xúc</th><th>Trọng yếu</th><th>Tiêu đề</th></tr></thead>
      <tbody>{news_html}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Playbook Bot Tự Học Đang Kích Hoạt</h2>
    {rules_html}
  </div>
</div>
</body>
</html>"""
    dash_p = out_dir / "live_dashboard.html"
    dash_p.write_text(html_doc, encoding="utf-8")

    # Append live audit log
    hist_p = out_dir / "live_run_history.jsonl"
    hist_entry = {
        "synced_at": synced_at,
        "as_of": as_of,
        "regime": reg.regime if reg else "UNKNOWN",
        "mode": mode,
        "tokens": token_usage.get("est_total_tokens", 0),
        "cost_vnd": round(est_cost_vnd, 2),
        "top_picks": [{"ticker": s.ticker, "score": s.judge.target_score, "action": s.judge.action} for s in sorted_snaps[:3]],
    }
    with hist_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(hist_entry, ensure_ascii=False) + "\n")

    snaps_p = out_dir / "live_latest_snapshots.json"
    snaps_payload = {
        "as_of": as_of,
        "synced_at": synced_at,
        "mode": mode,
        "snapshots": [
            {
                "ticker": s.ticker,
                "judge_score": float(s.judge.target_score),
                "action": s.judge.action,
                "conviction": float(s.judge.conviction),
                "rationale": vi_rat_by_t[s.ticker],
                "tech_score": float(s.technical.score),
                "fund_score": float(s.fundamental.score),
                "news_score": float(s.news.score),
            }
            for s in sorted_snaps
        ],
    }
    snaps_p.write_text(json.dumps(snaps_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"brief": brief_p, "dashboard": dash_p, "history": hist_p, "snapshots": snaps_p}


def run_live_bot_cycle(
    provider: str = "gemini",
    model_name: str = "gemini-3.1-flash-lite",
    mode: str = "llm_compact",
    max_new_news: int = 15,
    initial_capital_vnd: float = 500_000_000.0,
    skip_sync: bool = False,
    live_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    memory_path: Optional[Path] = None,
    llm_client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Run one complete real-time data sync + ML scoring + Self-Learning Bot evaluation cycle."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    o_dir = Path(out_dir) if out_dir else (OUTPUTS_DIR / "live_bot")
    m_path = Path(memory_path) if memory_path else (OUTPUTS_DIR / "memory" / "self_learning_bot_memory.json")

    if not skip_sync:
        tech_df, news_df, fund_df, manifest = sync_all_live_data(
            tickers=DEFAULT_BANK_TICKERS,
            live_dir=l_dir,
            llm_provider=provider,
            llm_model=model_name,
            max_new_llm_news=max_new_news,
            extract_news_with_llm=(mode == "llm_compact"),
        )
    else:
        tech_df = pd.read_parquet(l_dir / "live_technical_features.parquet")
        news_df = pd.read_parquet(l_dir / "live_news_structured.parquet") if (l_dir / "live_news_structured.parquet").is_file() else pd.DataFrame()
        fund_df = pd.read_parquet(l_dir / "live_fundamentals_pit.parquet") if (l_dir / "live_fundamentals_pit.parquet").is_file() else pd.DataFrame()
        man_p = l_dir / "live_sync_manifest.json"
        manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {
            "synced_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
            "ohlcv": {"latest_date": str(pd.to_datetime(tech_df["date"]).max())[:10]},
            "news": {"new_unique_rows_added": 0},
            "fundamentals": {},
        }

    latest_panel = _score_latest_day_with_ml(tech_df, fundamental_df=fund_df, news_df=news_df)
    model_eval = compute_rolling_live_self_eval(
        tech_df,
        fundamental_df=fund_df,
        news_df=news_df,
        cache_path=o_dir / "live_model_eval.json",
        audit_csv_path=TABLES_DIR / "accuracy_post_fix_audit.csv",
    )
    client: Optional[LLMClient] = None
    if mode == "llm_compact":
        client = llm_client or LLMClient(
            provider=provider,
            model_name=model_name,
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            num_predict=None,
        )
        client.reset_usage_stats()

    bot = SelfLearningHOSEBot(
        mode="llm_compact" if mode == "llm_compact" else "online_hedge",
        llm_client=client,
        anonymize_tickers=True,
    )
    _load_self_learning_state(bot, m_path)
    ev_priors = _load_frozen_event_priors(TABLES_DIR / "bm02_event_study_integration_ablation.csv")
    if ev_priors:
        bot.news_agent.event_study_priors = ev_priors

    snaps = bot.evaluate_day(
        day_panel=latest_panel,
        fundamental_df=fund_df,
        news_df=news_df,
    )
    token_usage = client.get_usage_summary() if client is not None else {"est_total_tokens": 0, "est_input_tokens": 0, "est_output_tokens": 0}
    port_info = _build_recommended_orders(
        snaps=snaps,
        latest_panel=latest_panel,
        portfolio_path=o_dir / "live_portfolio_state.json",
        initial_capital_vnd=initial_capital_vnd,
    )
    paths = _save_live_outputs(
        out_dir=o_dir,
        manifest=manifest,
        snaps=snaps,
        latest_panel=latest_panel,
        news_df=news_df,
        fund_df=fund_df,
        port_info=port_info,
        bot=bot,
        token_usage=token_usage,
        mode=mode,
    )
    return {
        "as_of": snaps[0].as_of if snaps else "",
        "manifest": manifest,
        "snapshots": snaps,
        "token_usage": token_usage,
        "portfolio": port_info,
        "model_eval": model_eval,
        "paths": paths,
    }


def run_live_daemon(interval_minutes: int = 60, max_cycles: Optional[int] = None, **cycle_kwargs: Any) -> None:
    """Continuously run live sync + evaluation every `interval_minutes`."""
    cycle = 0
    while max_cycles is None or cycle < max_cycles:
        cycle += 1
        try:
            logger.info(f"Starting Live Bot Daemon cycle #{cycle}...")
            res = run_live_bot_cycle(**cycle_kwargs)
            logger.info(f"Cycle #{cycle} finished (as_of={res['as_of']}, tokens={res['token_usage'].get('est_total_tokens', 0)})")
        except Exception as exc:
            logger.error(f"Cycle #{cycle} encountered error (will retry next interval): {exc}")
        if max_cycles is not None and cycle >= max_cycles:
            break
        time.sleep(max(60, int(interval_minutes) * 60))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Real-Time Data-Updating & Investment Bot.")
    parser.add_argument("--once", action="store_true", help="Run a single sync + evaluation cycle and exit")
    parser.add_argument("--daemon", action="store_true", help="Run continuously on interval")
    parser.add_argument("--interval-minutes", type=int, default=60)
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--offline-hedge", action="store_true", help="Use 0-token OnlineHedge decision mode")
    parser.add_argument("--skip-sync", action="store_true", help="Reuse cached data/live/ without network calls")
    parser.add_argument("--max-new-news", type=int, default=15)
    parser.add_argument("--capital", type=float, default=500_000_000.0)
    args = parser.parse_args()

    mode = "online_hedge" if args.offline_hedge else "llm_compact"
    try:
        if args.daemon and not args.once:
            run_live_daemon(
                interval_minutes=args.interval_minutes,
                provider=args.provider,
                model_name=args.model,
                mode=mode,
                max_new_news=args.max_new_news,
                initial_capital_vnd=args.capital,
                skip_sync=args.skip_sync,
            )
        else:
            res = run_live_bot_cycle(
                provider=args.provider,
                model_name=args.model,
                mode=mode,
                max_new_news=args.max_new_news,
                initial_capital_vnd=args.capital,
                skip_sync=args.skip_sync,
            )
            print(Path(res["paths"]["brief"]).read_text(encoding="utf-8"))
    except LLMQuotaExhaustedError as exc:
        logger.warning(f"Gemini quota exhausted ({exc}); retrying with 0-token offline-hedge...")
        res = run_live_bot_cycle(
            mode="online_hedge",
            initial_capital_vnd=args.capital,
            skip_sync=True,
        )
        print(Path(res["paths"]["brief"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
