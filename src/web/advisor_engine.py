"""Grounded Investment Advisor & Chatbot Backend Engine (`src/web/`).

Serves real-time web-crawled HOSE market data, CafeF news/CBTT, and PIT
quarterly BCTC alongside the BM02 Multi-Agent + Self-Learning recommender and a
data-grounded AI investment chatbot (LLM with automatic 0-token fallback).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.agents.schemas import MultiAgentSnapshot
from src.agents.self_learning_bot import SelfLearningHOSEBot
from src.exchange.order_book import round_to_hose_lot
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.live.data_updater import DEFAULT_BANK_TICKERS
from src.live.realtime_bot import (
    PRICE_SCALE_TO_VND,
    _load_frozen_event_priors,
    _load_self_learning_state,
    _score_latest_day_with_ml,
    run_live_bot_cycle,
)
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.regime.detector import compute_volatility_targeted_exposure
from src.reporting.llm_audit import REF_INPUT_USD_PER_1M, REF_OUTPUT_USD_PER_1M, VND_PER_USD
from src.utils.logger import setup_logger
from src.utils.paths import DATA_DIR, OUTPUTS_DIR, RESEARCH_DATA_DIR, TABLES_DIR

logger = setup_logger("web_advisor_engine")

RISK_PROFILES: Dict[str, Dict[str, Any]] = {
    "conservative": {
        "key": "conservative",
        "label": "Thận trọng (Ưu tiên giữ tiền)",
        "exposure_mult": 0.70,
        "top_k": 3,
        "description": "Hạ 30% trần tỷ trọng cổ phiếu của RegimeAgent; phù hợp phòng thủ vốn.",
    },
    "balanced": {
        "key": "balanced",
        "label": "Cân bằng (Chuẩn BM02)",
        "exposure_mult": 1.00,
        "top_k": 3,
        "description": "Tuân thủ nguyên bản trần RegimeAgent và Top-3 đa dạng hóa từ nghiên cứu BM02.",
    },
    "growth": {
        "key": "growth",
        "label": "Tăng trưởng (Tập trung Top-2)",
        "exposure_mult": 1.20,
        "top_k": 2,
        "description": "Tập trung Top-2 cổ phiếu điểm cao nhất và mở rộng nhẹ trần Regime (tối đa 100%).",
    },
}

TICKER_RE = re.compile(r"\b(VCB|BID|CTG|MBB|ACB|TCB|VPB)\b", re.IGNORECASE)


def json_safe(obj: Any) -> Any:
    """Recursively convert pandas/numpy/NaN types into strict JSON-serializable primitives."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if pd.isna(obj) if not isinstance(obj, (str, bytes)) else False:
        return None
    return obj


def _clamp_capital(capital_vnd: Any) -> float:
    try:
        val = float(capital_vnd)
    except (TypeError, ValueError):
        return 500_000_000.0
    if not math.isfinite(val):
        return 500_000_000.0
    return float(np.clip(val, 10_000_000.0, 100_000_000_000.0))


def _normalize_risk_profile(risk_profile: Optional[str]) -> str:
    key = str(risk_profile or "balanced").strip().lower()
    return key if key in RISK_PROFILES else "balanced"


def _fmt_pct(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100:.{digits}f}%"


def _fmt_signed_pct(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100:+.{digits}f}%"


def _fmt_vnd(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:,.0f} VND"


def _extract_brief_rationales(brief_path: Path, as_of: str) -> Dict[str, str]:
    """Parse latest per-ticker rationales from `live_investment_brief.md` when date matches."""
    if not brief_path.is_file():
        return {}
    try:
        txt = brief_path.read_text(encoding="utf-8")
        if f"`{as_of}`" not in txt:
            return {}
        out: Dict[str, str] = {}
        for line in txt.splitlines():
            if not line.startswith("| "):
                continue
            parts = [p.strip() for p in line.split("|")[1:-1]]
            if len(parts) >= 13:
                ticker = parts[1].replace("*", "").strip().upper()
                if ticker in DEFAULT_BANK_TICKERS:
                    out[ticker] = parts[12]
        return out
    except Exception:
        return {}


class InvestmentAdvisorService:
    """Thread-safe service exposing grounded HOSE investment advice and chatbot Q&A."""

    def __init__(
        self,
        live_data_dir: Optional[Path] = None,
        research_data_dir: Optional[Path] = None,
        live_out_dir: Optional[Path] = None,
        memory_path: Optional[Path] = None,
        tables_dir: Optional[Path] = None,
    ) -> None:
        self.live_data_dir = Path(live_data_dir) if live_data_dir else (DATA_DIR / "live")
        self.research_data_dir = Path(research_data_dir) if research_data_dir else RESEARCH_DATA_DIR
        self.live_out_dir = Path(live_out_dir) if live_out_dir else (OUTPUTS_DIR / "live_bot")
        self.memory_path = Path(memory_path) if memory_path else (OUTPUTS_DIR / "memory" / "self_learning_bot_memory.json")
        self.tables_dir = Path(tables_dir) if tables_dir else TABLES_DIR

        self._lock = threading.RLock()
        self._sync_lock = threading.Lock()

        self.tech_df: pd.DataFrame = pd.DataFrame()
        self.news_df: pd.DataFrame = pd.DataFrame()
        self.fund_df: pd.DataFrame = pd.DataFrame()
        self.manifest: Dict[str, Any] = {}
        self.data_source_mode: str = "live"
        self.latest_panel: pd.DataFrame = pd.DataFrame()
        self.base_snapshots: List[MultiAgentSnapshot] = []
        self.playbook_rules: List[str] = []
        self.live_rationales: Dict[str, str] = {}
        self.as_of: str = ""

        self.reload_data()

    @property
    def is_syncing(self) -> bool:
        return self._sync_lock.locked()

    def reload_data(self) -> None:
        """Load latest live (or fallback research) data and recompute Multi-Agent snapshots."""
        with self._lock:
            live_tech = self.live_data_dir / "live_technical_features.parquet"
            live_news = self.live_data_dir / "live_news_structured.parquet"
            live_fund = self.live_data_dir / "live_fundamentals_pit.parquet"
            live_manifest = self.live_data_dir / "live_sync_manifest.json"

            if live_tech.is_file():
                self.data_source_mode = "live"
                self.tech_df = pd.read_parquet(live_tech)
                self.news_df = pd.read_parquet(live_news) if live_news.is_file() else pd.DataFrame()
                self.fund_df = pd.read_parquet(live_fund) if live_fund.is_file() else pd.DataFrame()
                self.manifest = (
                    json.loads(live_manifest.read_text(encoding="utf-8"))
                    if live_manifest.is_file()
                    else {}
                )
            else:
                self.data_source_mode = "research_fallback"
                res_tech = self.research_data_dir / "technical_features_v1_1.parquet"
                res_news = self.research_data_dir / "news_structured_pit.parquet"
                self.tech_df = pd.read_parquet(res_tech)
                self.news_df = pd.read_parquet(res_news) if res_news.is_file() else pd.DataFrame()
                cal = pd.DatetimeIndex(sorted(pd.to_datetime(self.tech_df["date"]).dt.normalize().unique()))
                strict_fund, _ = build_track_b_pit_fundamental_tables(market_calendar=cal)
                self.fund_df = strict_fund
                self.manifest = {
                    "synced_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
                    "ohlcv": {
                        "latest_date": str(pd.to_datetime(self.tech_df["date"]).max())[:10],
                        "total_rows": int(len(self.tech_df)),
                        "new_rows_added": 0,
                    },
                    "news": {
                        "total_live_news_rows": int(len(self.news_df)),
                        "new_unique_rows_added": 0,
                    },
                    "fundamentals": {"total_rows": int(len(self.fund_df))},
                }

            self.tech_df["date"] = pd.to_datetime(self.tech_df["date"]).dt.normalize()
            if not self.news_df.empty:
                self.news_df["pub_sort"] = pd.to_datetime(self.news_df["published_at"], utc=True, errors="coerce")

            self.latest_panel = _score_latest_day_with_ml(self.tech_df)
            bot = SelfLearningHOSEBot(mode="online_hedge", llm_client=None, anonymize_tickers=True)
            _load_self_learning_state(bot, self.memory_path)
            ev_priors = _load_frozen_event_priors(self.tables_dir / "bm02_event_study_integration_ablation.csv")
            if ev_priors:
                bot.news_agent.event_study_priors = ev_priors

            self.base_snapshots = bot.evaluate_day(
                day_panel=self.latest_panel,
                fundamental_df=self.fund_df,
                news_df=self.news_df,
            )
            self.playbook_rules = list(bot.memory.playbook_rules)
            self.as_of = self.base_snapshots[0].as_of if self.base_snapshots else ""
            self.live_rationales = _extract_brief_rationales(
                self.live_out_dir / "live_investment_brief.md",
                self.as_of,
            )

    def _latest_fundamental_by_ticker(self) -> Dict[str, Dict[str, Any]]:
        if self.fund_df is None or self.fund_df.empty or not self.as_of:
            return {}
        df = self.fund_df.copy()
        as_ts = pd.to_datetime(self.as_of).normalize()
        avail = pd.to_datetime(df["available_date"], errors="coerce").dt.normalize()
        elig = df[avail.notna() & (avail <= as_ts)].copy()
        if elig.empty:
            return {}
        elig = elig.sort_values(["ticker", "available_date", "fiscal_period_end"])
        latest = elig.groupby("ticker", as_index=False).last()
        out: Dict[str, Dict[str, Any]] = {}
        for _, r in latest.iterrows():
            out[str(r["ticker"])] = {
                "fiscal_period": str(r.get("fiscal_period", "")),
                "announce_date": str(r.get("announce_date", ""))[:10],
                "available_date": str(r.get("available_date", ""))[:10],
                "report_basis": str(r.get("report_basis", "")),
                "pit_status": str(r.get("pit_status", "")),
                "roe_ttm": json_safe(r.get("roe_ttm")),
                "roa_ttm": json_safe(r.get("roa_ttm")),
                "nim_ttm": json_safe(r.get("nim_ttm")),
                "cir_proxy": json_safe(r.get("cir_proxy")),
                "ldr_proxy": json_safe(r.get("ldr_proxy")),
                "provision_to_loans": json_safe(r.get("provision_to_loans")),
                "profit_growth_yoy": json_safe(r.get("profit_growth_yoy")),
                "credit_growth_yoy": json_safe(r.get("credit_growth_yoy")),
                "profit_after_tax_bil": json_safe(r.get("profit_after_tax_bil")),
                "total_assets_bil": json_safe(r.get("total_assets_bil")),
            }
        return out

    def get_dashboard_state(
        self,
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
    ) -> Dict[str, Any]:
        """Compute full portfolio recommendation & market state for web UI."""
        cap = _clamp_capital(capital_vnd)
        prof_key = _normalize_risk_profile(risk_profile)
        prof = RISK_PROFILES[prof_key]

        with self._lock:
            snaps = list(self.base_snapshots)
            latest_panel = self.latest_panel.copy()
            fund_map = self._latest_fundamental_by_ticker()
            manifest = dict(self.manifest)
            rules = list(self.playbook_rules)
            as_of = self.as_of
            data_mode = self.data_source_mode
            rat_map = dict(self.live_rationales)
            news_df = self.news_df

        if not snaps or latest_panel.empty:
            return {"as_of": "", "banks": [], "regime": {}, "allocation_summary": {}}

        base_regime = snaps[0].regime
        p0_series = compute_volatility_targeted_exposure(latest_panel.iloc[:1])
        p0_base_cap = float(p0_series.iloc[0]) if not p0_series.empty else base_regime.max_equity_exposure
        effective_base_cap = p0_base_cap if p0_guard else base_regime.max_equity_exposure
        adj_exposure = float(np.clip(effective_base_cap * prof["exposure_mult"], 0.0, 1.0))

        dec_df = pd.DataFrame([
            {
                "date": pd.to_datetime(s.as_of).normalize(),
                "ticker": s.ticker,
                "judge_score": s.judge.target_score,
                "max_equity_exposure": adj_exposure,
            }
            for s in snaps
        ])
        d_cur = dec_df["date"].iloc[0]
        sig_df = allocate_weights_with_hysteresis(
            dec_df,
            rebalance_dates=[d_cur],
            score_col="judge_score",
            exposure_col="max_equity_exposure",
            top_k=int(prof["top_k"]),
            entry_threshold=0.06,
            hold_threshold=-0.10,
            switch_margin=0.32 if p0_guard else 0.22,
            no_trade_band=0.05 if p0_guard else 0.0,
        )
        weight_by_t = dict(zip(sig_df["ticker"], sig_df["target_weight"]))
        panel_by_t = {str(r["ticker"]): r for _, r in latest_panel.iterrows()}

        # Recent 7-day news count per ticker
        news_cnt_by_t: Dict[str, int] = {}
        if news_df is not None and not news_df.empty:
            as_dt = pd.to_datetime(as_of).normalize()
            cut_dt = as_dt - pd.Timedelta(days=14)
            eff_dt = pd.to_datetime(news_df["effective_date"], errors="coerce").dt.normalize()
            sub_n = news_df[eff_dt.notna() & (eff_dt >= cut_dt) & (eff_dt <= as_dt) & (news_df["extraction_status"] != "RULE_ROUTINE_ADMIN")]
            news_cnt_by_t = {str(k): int(v) for k, v in sub_n["ticker"].value_counts().items()}

        banks: List[Dict[str, Any]] = []
        total_invested_vnd = 0.0
        for s in sorted(snaps, key=lambda x: x.judge.target_score, reverse=True):
            t = s.ticker
            row = panel_by_t.get(t)
            close_vnd = float(row["Close"]) * PRICE_SCALE_TO_VND if row is not None else 0.0
            w = float(weight_by_t.get(t, 0.0))
            raw_shares = (cap * w) / close_vnd if (close_vnd > 0 and w > 1e-9) else 0.0
            lot_shares = int(round_to_hose_lot(raw_shares)) if raw_shares >= 100 else 0
            est_val = float(lot_shares * close_vnd)
            total_invested_vnd += est_val
            actual_w_pct = (est_val / cap * 100.0) if cap > 0 else 0.0

            f_info = fund_map.get(t, {})
            rat = rat_map.get(t) or s.judge.rationale

            banks.append({
                "ticker": t,
                "close_vnd": round(close_vnd, 0),
                "ret_1d": json_safe(row["ret_1d"]) if row is not None else None,
                "momentum_5d": json_safe(row["momentum_5d"]) if row is not None else None,
                "momentum_20d": json_safe(row["momentum_20d"]) if row is not None else None,
                "rsi_14": json_safe(row["rsi_14"]) if row is not None else None,
                "macd_hist": json_safe(row["macd_hist"]) if row is not None else None,
                "volatility_20d_ann": json_safe(row["volatility_20d_ann"]) if row is not None else None,
                "volume": int(float(row["Volume"])) if row is not None and pd.notna(row["Volume"]) else 0,
                "ml_logistic_prior": round(float(row.get("pred_ML_Logistic", 0.0)), 4) if row is not None else 0.0,
                "ml_mlp_prior": round(float(row.get("pred_ML_MLP", 0.0)), 4) if row is not None else 0.0,
                "tech_score": round(float(s.technical.score), 4),
                "fund_score": round(float(s.fundamental.score), 4),
                "fund_pit_status": s.fundamental.pit_status,
                "news_score": round(float(s.news.score), 4),
                "judge_score": round(float(s.judge.target_score), 4),
                "action": s.judge.action,
                "confidence": round(float(s.judge.conviction), 3),
                "target_weight_pct": round(w * 100.0, 2),
                "actual_weight_pct": round(actual_w_pct, 2),
                "target_shares": lot_shares,
                "est_order_vnd": round(est_val, 0),
                "recent_news_14d": news_cnt_by_t.get(t, 0),
                "fundamental": f_info,
                "rationale": rat,
            })

        for idx, b in enumerate(banks, start=1):
            b["rank"] = idx

        vni_close = float(latest_panel["VNI_Close"].iloc[0]) if "VNI_Close" in latest_panel.columns else None
        cash_reserve = max(0.0, cap - total_invested_vnd)
        invested_pct = (total_invested_vnd / cap * 100.0) if cap > 0 else 0.0

        return json_safe({
            "as_of": as_of,
            "synced_at": manifest.get("synced_at", ""),
            "data_source_mode": data_mode,
            "syncing": self.is_syncing,
            "capital_vnd": cap,
            "risk_profile": prof_key,
            "risk_profiles": list(RISK_PROFILES.values()),
            "regime": {
                "name": base_regime.regime,
                "base_max_exposure_pct": round(base_regime.max_equity_exposure * 100.0, 1),
                "p0_vol_target_cap_pct": round(p0_base_cap * 100.0, 1),
                "p0_guard_enabled": bool(p0_guard),
                "adjusted_max_exposure_pct": round(adj_exposure * 100.0, 1),
                "vni_close": round(vni_close, 2) if vni_close is not None else None,
                "vni_momentum_20d": base_regime.vni_momentum_20d,
                "vni_volatility_20d_ann": base_regime.vni_volatility_20d_ann,
                "rationale": base_regime.rationale,
            },
            "allocation_summary": {
                "invested_vnd": round(total_invested_vnd, 0),
                "cash_reserve_vnd": round(cash_reserve, 0),
                "invested_pct": round(invested_pct, 2),
                "cash_pct": round(100.0 - invested_pct, 2),
                "n_selected_positions": sum(1 for b in banks if b["target_shares"] > 0),
                "top_k": int(prof["top_k"]),
            },
            "manifest": manifest,
            "banks": banks,
            "playbook_rules": rules,
            "disclaimer": (
                "Cảnh báo học thuật (BM02): Đề xuất đầu tư và phân bổ lô 100 hoàn toàn dựa trên dữ liệu "
                "thu thập thực tế (CafeF OHLCV/Tin tức & BCTC PIT) và mô hình Multi-Agent phục vụ tham khảo, "
                "không phải khuyến nghị giao dịch tài chính chính thức."
            ),
        })

    def get_ticker_detail(self, ticker: str, days: int = 90) -> Optional[Dict[str, Any]]:
        """Return historical price/SMA chart series, PIT BCTC quarters, and latest crawled news for one bank."""
        t = str(ticker or "").strip().upper()
        if t not in DEFAULT_BANK_TICKERS:
            return None
        n_days = int(np.clip(int(days or 90), 20, 250))

        with self._lock:
            sub = self.tech_df[self.tech_df["ticker"] == t].sort_values("date").tail(n_days).copy()
            fund_rows = pd.DataFrame()
            if self.fund_df is not None and not self.fund_df.empty:
                as_ts = pd.to_datetime(self.as_of).normalize()
                avail = pd.to_datetime(self.fund_df["available_date"], errors="coerce").dt.normalize()
                fund_rows = self.fund_df[
                    (self.fund_df["ticker"] == t) & avail.notna() & (avail <= as_ts)
                ].sort_values("fiscal_period_end", ascending=False)
            news_rows = self.get_news_feed(ticker=t, limit=15)["items"]

        sub["sma20_vnd"] = sub["Close"].rolling(20, min_periods=1).mean() * PRICE_SCALE_TO_VND
        sub["sma50_vnd"] = sub["Close"].rolling(50, min_periods=1).mean() * PRICE_SCALE_TO_VND
        series = [
            {
                "date": pd.to_datetime(r["date"]).strftime("%Y-%m-%d"),
                "open": round(float(r["Open"]) * PRICE_SCALE_TO_VND, 0),
                "high": round(float(r["High"]) * PRICE_SCALE_TO_VND, 0),
                "low": round(float(r["Low"]) * PRICE_SCALE_TO_VND, 0),
                "close": round(float(r["Close"]) * PRICE_SCALE_TO_VND, 0),
                "sma20": round(float(r["sma20_vnd"]), 0),
                "sma50": round(float(r["sma50_vnd"]), 0),
                "volume": int(float(r["Volume"])) if pd.notna(r["Volume"]) else 0,
                "rsi_14": json_safe(r.get("rsi_14")),
            }
            for _, r in sub.iterrows()
        ]

        quarters = [
            {
                "fiscal_period": str(r.get("fiscal_period", "")),
                "announce_date": str(r.get("announce_date", ""))[:10],
                "available_date": str(r.get("available_date", ""))[:10],
                "report_basis": str(r.get("report_basis", "")),
                "pit_status": str(r.get("pit_status", "")),
                "roe_ttm": json_safe(r.get("roe_ttm")),
                "roa_ttm": json_safe(r.get("roa_ttm")),
                "nim_ttm": json_safe(r.get("nim_ttm")),
                "cir_proxy": json_safe(r.get("cir_proxy")),
                "ldr_proxy": json_safe(r.get("ldr_proxy")),
                "provision_to_loans": json_safe(r.get("provision_to_loans")),
                "profit_growth_yoy": json_safe(r.get("profit_growth_yoy")),
                "credit_growth_yoy": json_safe(r.get("credit_growth_yoy")),
            }
            for _, r in fund_rows.head(8).iterrows()
        ]

        return json_safe({
            "ticker": t,
            "days": len(series),
            "series": series,
            "quarters": quarters,
            "news": news_rows,
        })

    def get_news_feed(
        self,
        ticker: str = "ALL",
        query: str = "",
        materiality: str = "ALL",
        limit: int = 30,
    ) -> Dict[str, Any]:
        """Return filtered, newest-first web-crawled CafeF news items."""
        t_filter = str(ticker or "ALL").strip().upper()
        m_filter = str(materiality or "ALL").strip().lower()
        q_text = str(query or "").strip().lower()
        n_lim = int(np.clip(int(limit or 30), 1, 100))

        with self._lock:
            if self.news_df is None or self.news_df.empty:
                return {"total": 0, "items": []}
            nd = self.news_df.copy()

        nd = nd[nd["extraction_status"] != "RULE_ROUTINE_ADMIN"].copy()
        if t_filter in DEFAULT_BANK_TICKERS:
            nd = nd[nd["ticker"] == t_filter]
        if m_filter in {"high", "medium", "low"}:
            nd = nd[nd["materiality"].astype(str).str.lower() == m_filter]
        if q_text:
            mask = (
                nd["title"].astype(str).str.lower().str.contains(q_text, regex=False)
                | nd["summary_en"].astype(str).str.lower().str.contains(q_text, regex=False)
                | nd["event_type"].astype(str).str.lower().str.contains(q_text, regex=False)
            )
            nd = nd[mask]

        if "pub_sort" not in nd.columns:
            nd["pub_sort"] = pd.to_datetime(nd["published_at"], utc=True, errors="coerce")
        nd = nd.sort_values("pub_sort", ascending=False)
        total_matched = int(len(nd))
        nd = nd.head(n_lim)

        items: List[Dict[str, Any]] = []
        for _, r in nd.iterrows():
            items.append({
                "article_id": str(r.get("article_id", "")),
                "ticker": str(r.get("ticker", "")),
                "pub_date": str(r.get("pub_date", ""))[:10],
                "effective_date": str(r.get("effective_date", ""))[:10],
                "source": str(r.get("source", "cafef")),
                "event_type": str(r.get("event_type", "")),
                "sentiment": str(r.get("sentiment", "neutral")),
                "sentiment_score": json_safe(r.get("sentiment_score")),
                "materiality": str(r.get("materiality", "low")),
                "title": str(r.get("title", "")),
                "summary_en": str(r.get("summary_en", "")),
                "url": str(r.get("url", "")),
                "extraction_status": str(r.get("extraction_status", "")),
            })

        return json_safe({"total": total_matched, "items": items})

    def sync_from_internet(
        self,
        mode: str = "online_hedge",
        max_new_news: int = 15,
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
    ) -> Tuple[int, Dict[str, Any]]:
        """Trigger real-time CafeF OHLCV + News + BCTC sync and reload state."""
        if not self._sync_lock.acquire(blocking=False):
            return 409, {"status": "busy", "message": "Đang có tiến trình cập nhật dữ liệu khác chạy."}

        try:
            eff_mode = "llm_compact" if mode == "llm_compact" else "online_hedge"
            cap = _clamp_capital(capital_vnd)
            fallback_msg = ""
            try:
                res = run_live_bot_cycle(
                    provider=provider,
                    model_name=model,
                    mode=eff_mode,
                    max_new_news=int(np.clip(int(max_new_news), 0, 30)),
                    initial_capital_vnd=cap,
                    skip_sync=False,
                    live_dir=self.live_data_dir,
                    out_dir=self.live_out_dir,
                    memory_path=self.memory_path,
                )
            except (LLMQuotaExhaustedError, ValueError) as exc:
                fallback_msg = f"API LLM bận/chưa có khóa ({exc}); đã hoàn tất cập nhật 0-token."
                res = run_live_bot_cycle(
                    mode="online_hedge",
                    initial_capital_vnd=cap,
                    skip_sync=True,
                    live_dir=self.live_data_dir,
                    out_dir=self.live_out_dir,
                    memory_path=self.memory_path,
                )

            self.reload_data()
            state = self.get_dashboard_state(capital_vnd=cap, risk_profile=risk_profile, p0_guard=p0_guard)
            return 200, json_safe({
                "status": "ok",
                "message": fallback_msg or "Đã đồng bộ dữ liệu OHLCV, Tin tức CafeF & BCTC mới nhất.",
                "manifest": res.get("manifest", {}),
                "token_usage": res.get("token_usage", {}),
                "state": state,
            })
        finally:
            self._sync_lock.release()

    def _select_relevant_news(self, mentioned_tickers: Sequence[str], limit: int = 8) -> List[Dict[str, Any]]:
        all_items = self.get_news_feed(ticker="ALL", limit=40)["items"]
        if not mentioned_tickers:
            return all_items[:limit]
        prio = [it for it in all_items if it["ticker"] in mentioned_tickers]
        rest = [it for it in all_items if it["ticker"] not in mentioned_tickers]
        return (prio + rest)[:limit]

    def _build_grounded_context(
        self,
        state: Dict[str, Any],
        mentioned_tickers: Sequence[str],
    ) -> Tuple[str, List[Dict[str, str]]]:
        """Build compact, strictly fact-grounded prompt table from live crawled data."""
        reg = state["regime"]
        alloc = state["allocation_summary"]
        news_items = self._select_relevant_news(mentioned_tickers, limit=8)

        lines = [
            f"NGAY DU LIEU (as_of): {state['as_of']} | NGUON: {state['data_source_mode']}",
            (
                f"THI TRUONG VN-INDEX: Regime={reg['name']}, Tran co phieu={reg['adjusted_max_exposure_pct']:.1f}%, "
                f"VNI={reg.get('vni_close')}, VNI_Mom20d={_fmt_signed_pct(reg.get('vni_momentum_20d'))}, "
                f"VNI_Vol20d={_fmt_pct(reg.get('vni_volatility_20d_ann'), 1)}"
            ),
            (
                f"VON DAU TU CUA NGUOI DUNG: {_fmt_vnd(state['capital_vnd'])} | "
                f"Khau vi rui ro: {state['risk_profile']} | Da phan bo: {alloc['invested_pct']:.1f}% | Tien mat: {alloc['cash_pct']:.1f}%"
            ),
            "",
            "BANG XEP HANG 7 NGAN HANG HOSE (TU DU LIEU LIVE):",
            "Rank|Ticker|Close_VND|Ret1d|Mom5d|Mom20d|RSI14|JudgeScore|Action|TargetW%|Lot100_Shares|Order_VND|ROE_TTM|NIM_TTM|CIR|ProfitYoY|BCTC_Period|Rationale",
        ]
        for b in state["banks"]:
            f = b.get("fundamental") or {}
            lines.append(
                f"{b['rank']}|{b['ticker']}|{b['close_vnd']:.0f}|{_fmt_signed_pct(b.get('ret_1d'))}|"
                f"{_fmt_signed_pct(b.get('momentum_5d'))}|{_fmt_signed_pct(b.get('momentum_20d'))}|"
                f"{b.get('rsi_14') if b.get('rsi_14') is not None else 'N/A'}|{b['judge_score']:+.3f}|"
                f"{b['action']}|{b['actual_weight_pct']:.1f}%|{b['target_shares']:,}|{b['est_order_vnd']:.0f}|"
                f"{_fmt_pct(f.get('roe_ttm'), 1)}|{_fmt_pct(f.get('nim_ttm'), 2)}|{_fmt_pct(f.get('cir_proxy'), 1)}|"
                f"{_fmt_signed_pct(f.get('profit_growth_yoy'), 1)}|{f.get('fiscal_period', 'N/A')}|{b['rationale']}"
            )

        lines.extend(["", "TIN TUC CAFEF MOI NHAT DA CAU TRUC HOA:"])
        citations: List[Dict[str, str]] = []
        for idx, n in enumerate(news_items, start=1):
            lines.append(
                f"[N{idx}] {n['pub_date']} | {n['ticker']} | {n['event_type']} | "
                f"{n['sentiment']} ({n['sentiment_score']}) | {n['materiality']} | {n['title']} | {n['summary_en']}"
            )
            citations.append({
                "id": f"N{idx}",
                "ticker": n["ticker"],
                "pub_date": n["pub_date"],
                "title": n["title"],
                "url": n["url"],
            })

        return "\n".join(lines), citations

    def _offline_quantitative_reply(
        self,
        message: str,
        state: Dict[str, Any],
        mentioned_tickers: Sequence[str],
    ) -> str:
        """Deterministic 0-token Vietnamese advisor grounded strictly on live state & crawled news."""
        q_low = message.lower()
        banks = state["banks"]
        by_t = {b["ticker"]: b for b in banks}
        reg = state["regime"]
        alloc = state["allocation_summary"]

        parts: List[str] = []

        # 1. Mentioned ticker(s) deep-dive
        if mentioned_tickers:
            for t in mentioned_tickers[:3]:
                b = by_t.get(t)
                if not b:
                    continue
                f = b.get("fundamental") or {}
                t_news = self.get_news_feed(ticker=t, limit=2)["items"]
                parts.append(
                    f"**{t} — Hạng #{b['rank']} ({b['action']}, Điểm Judge `{b['judge_score']:+.3f}`)**\n"
                    f"- Giá đóng cửa ({state['as_of']}): **{_fmt_vnd(b['close_vnd'])}** | 1d: `{_fmt_signed_pct(b.get('ret_1d'))}` | 5d: `{_fmt_signed_pct(b.get('momentum_5d'))}` | 20d: `{_fmt_signed_pct(b.get('momentum_20d'))}` | RSI14: `{b.get('rsi_14', 'N/A')}`.\n"
                    f"- Đề xuất cho vốn **{_fmt_vnd(state['capital_vnd'])}** (`{state['risk_profile']}`): tỷ trọng mục tiêu **{b['actual_weight_pct']:.1f}%** (~**{b['target_shares']:,} cổ phiếu** lô 100, ước tính **{_fmt_vnd(b['est_order_vnd'])}**).\n"
                    f"- BCTC PIT ({f.get('fiscal_period', 'N/A')}, công bố `{f.get('announce_date', 'N/A')}`): ROE TTM `{_fmt_pct(f.get('roe_ttm'), 1)}`, NIM `{_fmt_pct(f.get('nim_ttm'), 2)}`, CIR `{_fmt_pct(f.get('cir_proxy'), 1)}`, Tăng trưởng LNST YoY `{_fmt_signed_pct(f.get('profit_growth_yoy'), 1)}`.\n"
                    f"- Lý luận mô hình: {b['rationale']}"
                )
                if t_news:
                    parts.append(
                        "- Tin CafeF mới nhất của " + t + ": "
                        + " | ".join(f"[{n['pub_date']}] {n['title']} ({n['sentiment']})" for n in t_news)
                    )
            return "\n\n".join(parts)

        # 2. News-focused question
        if any(k in q_low for k in ("tin tức", "tin ", "news", "cafef", "cbtt", "sự kiện")):
            items = self.get_news_feed(ticker="ALL", limit=5)["items"]
            lines = [f"**5 tin tức / CBTT mới nhất bot thu thập từ CafeF (tính đến `{state['as_of']}`):**"]
            for it in items:
                lines.append(f"- **[{it['ticker']} | {it['pub_date']}]** {it['title']} — *{it['event_type']}, {it['sentiment']}*")
            return "\n".join(lines)

        # 3. Fundamentals / BCTC comparison
        if any(k in q_low for k in ("bctc", "tài chính", "roe", "nim", "cơ bản", "nợ xấu")):
            sorted_roe = sorted(
                banks,
                key=lambda x: float((x.get("fundamental") or {}).get("roe_ttm") or -1.0),
                reverse=True,
            )
            lines = [f"**So sánh BCTC hợp nhất PIT mới nhất (công bố chuẩn đến `{state['as_of']}`):**"]
            for b in sorted_roe:
                f = b.get("fundamental") or {}
                lines.append(
                    f"- **{b['ticker']} ({f.get('fiscal_period', 'N/A')})**: ROE `{_fmt_pct(f.get('roe_ttm'), 1)}`, "
                    f"NIM `{_fmt_pct(f.get('nim_ttm'), 2)}`, CIR `{_fmt_pct(f.get('cir_proxy'), 1)}`, "
                    f"LN YoY `{_fmt_signed_pct(f.get('profit_growth_yoy'), 1)}` (Judge `{b['judge_score']:+.3f}`)"
                )
            return "\n".join(lines)

        # 4. General recommendation / portfolio / capital / regime
        picks = [b for b in banks if b["target_shares"] > 0]
        lines = [
            f"**Đề xuất danh mục tham khảo ngày `{state['as_of']}` (Vốn `{_fmt_vnd(state['capital_vnd'])}`, Chế độ `{state['risk_profile']}`)**",
            (
                f"- **Bối cảnh thị trường (`VN-Index`):** Regime **{reg['name']}**, chỉ số `{reg.get('vni_close')}`, "
                f"biến động 20p `{_fmt_pct(reg.get('vni_volatility_20d_ann'), 1)}` → **Trần giải ngân tối đa `{reg['adjusted_max_exposure_pct']:.1f}%`**, "
                f"ưu tiên giữ **{alloc['cash_pct']:.1f}% tiền mặt ({_fmt_vnd(alloc['cash_reserve_vnd'])})** phòng thủ rủi ro."
            ),
        ]
        if picks:
            lines.append("- **Mã được chọn giải ngân (Lô 100 HOSE):**")
            for b in picks:
                lines.append(
                    f"  + **#{b['rank']} {b['ticker']}** (`{b['action']}`, Judge `{b['judge_score']:+.3f}`): "
                    f"**{b['target_shares']:,} cp** @ ~{_fmt_vnd(b['close_vnd'])} (**{_fmt_vnd(b['est_order_vnd'])}**, {b['actual_weight_pct']:.1f}% NAV) — *{b['rationale']}*"
                )
        else:
            top1 = banks[0]
            lines.append(
                f"- **Hiện tại không mở vị thế mới:** Chưa có mã nào vượt ngưỡng giải ngân sau khi trừ chi phí/hysteresis "
                f"(mã cao nhất hiện là **{top1['ticker']}** với Judge `{top1['judge_score']:+.3f}`)."
            )

        lines.append("\n*Mẹo: Bạn có thể hỏi cụ thể từng mã như `Phân tích MBB và VCB`, `So sánh BCTC NIM ROE`, hoặc `Tin tức CafeF mới nhất`.*")
        return "\n".join(lines)

    def chat(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        use_llm: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        llm_client: Optional[LLMClient] = None,
    ) -> Dict[str, Any]:
        """Answer user investment questions grounded strictly in live crawled market/news/BCTC data."""
        user_msg = str(message or "").strip()
        if not user_msg:
            raise ValueError("Câu hỏi không được để trống.")
        user_msg = user_msg[:2000]

        state = self.get_dashboard_state(capital_vnd=capital_vnd, risk_profile=risk_profile, p0_guard=p0_guard)
        mentioned = list(dict.fromkeys(m.upper() for m in TICKER_RE.findall(user_msg)))
        context_text, citations = self._build_grounded_context(state, mentioned)

        if use_llm:
            try:
                client = llm_client or LLMClient(
                    provider=provider,
                    model_name=model,
                    temperature=0.2,
                    seed=42,
                    num_ctx=4096,
                    num_predict=650,
                )
                client.reset_usage_stats()
                hist_lines: List[str] = []
                for h in (history or [])[-6:]:
                    role = "Người dùng" if h.get("role") == "user" else "Trợ lý"
                    txt = str(h.get("content", "")).strip()[:400]
                    if txt:
                        hist_lines.append(f"{role}: {txt}")

                system_prompt = (
                    "Bạn là Trợ lý Cố vấn Đầu tư Cổ phiếu Ngân hàng Việt Nam (HOSE) của hệ thống NCKH BM02. "
                    "NGUYÊN TẮC BẮT BUỘC: Chỉ sử dụng đúng các con số, trạng thái Regime, BCTC và tin tức CafeF được cung cấp "
                    "trong phần DỮ LIỆU THỰC TẾ bên dưới. Tuyệt đối KHÔNG bịa số liệu giá, chỉ số hay tin tức ngoài dữ liệu. "
                    "Trả lời bằng tiếng Việt rõ ràng, có cấu trúc gạch đầu dòng, nêu rõ số cổ phiếu lô 100, tỷ trọng %, rủi ro Regime, "
                    "và nhắc ngắn rằng đây là phân tích tham khảo (không phải cam kết lợi nhuận)."
                )
                prompt = (
                    f"=== DỮ LIỆU THỰC TẾ TỪ WEB CRAWLER & MULTI-AGENT ===\n{context_text}\n\n"
                    + ("=== LỊCH SỬ HỘI THOẠI GẦN ĐÂY ===\n" + "\n".join(hist_lines) + "\n\n" if hist_lines else "")
                    + f"=== CÂU HỎI CỦA NHÀ ĐẦU TƯ ===\n{user_msg}"
                )
                reply_text = client.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    json_mode=False,
                    use_cache=True,
                )
                usage = client.get_usage_summary()
                cost_vnd = (
                    usage.get("est_input_tokens", 0) / 1e6 * REF_INPUT_USD_PER_1M
                    + usage.get("est_output_tokens", 0) / 1e6 * REF_OUTPUT_USD_PER_1M
                ) * VND_PER_USD
                return json_safe({
                    "reply": reply_text.strip(),
                    "mode": "llm",
                    "model": client.model_name,
                    "tokens": int(usage.get("est_total_tokens", 0)),
                    "cost_vnd": round(cost_vnd, 2),
                    "fallback_used": False,
                    "as_of": state["as_of"],
                    "citations": citations[:5],
                })
            except Exception as exc:
                logger.warning(f"Web chatbot LLM unavailable ({exc}); falling back to 0-token advisor.")
                fallback_reply = self._offline_quantitative_reply(user_msg, state, mentioned)
                return json_safe({
                    "reply": fallback_reply,
                    "mode": "offline_fallback",
                    "model": "Rule + OnlineHedge (0-token)",
                    "tokens": 0,
                    "cost_vnd": 0.0,
                    "fallback_used": True,
                    "fallback_reason": str(exc),
                    "as_of": state["as_of"],
                    "citations": citations[:5],
                })

        offline_reply = self._offline_quantitative_reply(user_msg, state, mentioned)
        return json_safe({
            "reply": offline_reply,
            "mode": "offline",
            "model": "Rule + OnlineHedge (0-token)",
            "tokens": 0,
            "cost_vnd": 0.0,
            "fallback_used": False,
            "as_of": state["as_of"],
            "citations": citations[:5],
        })
