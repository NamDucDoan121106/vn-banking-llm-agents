"""Grounded Investment Advisor & Chatbot Backend Engine (`src/web/`).

Serves real-time web-crawled HOSE market data, CafeF news/CBTT, and PIT
quarterly BCTC alongside the BM02 Multi-Agent + Self-Learning recommender and a
data-grounded AI investment chatbot (LLM with automatic 0-token fallback).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd

from src.agents.debate_veto import DebateVetoOrchestrator
from src.agents.orchestrator import allocate_weights_with_hysteresis
from src.agents.schemas import DebateVetoTrace, MultiAgentSnapshot
from src.agents.self_learning_bot import SelfLearningHOSEBot
from src.exchange.order_book import round_to_hose_lot
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.live.data_updater import DEFAULT_BANK_TICKERS
from src.live.notification_digest import (
    MobilePushDispatcher,
    REGIME_FRIENDLY_VI,
    SmartNotificationDigestBuilder,
    _compute_price_levels,
    _format_proposal_line,
)
from src.live.realtime_bot import (
    PRICE_SCALE_TO_VND,
    _load_frozen_event_priors,
    _load_self_learning_state,
    _score_latest_day_with_ml,
    compute_rolling_live_self_eval,
    run_live_bot_cycle,
)
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.models.ensemble_3class import classify_conviction_tier
from src.regime.detector import compute_volatility_targeted_exposure
from src.reporting.llm_audit import REF_INPUT_USD_PER_1M, REF_OUTPUT_USD_PER_1M, VND_PER_USD
from src.utils.logger import setup_logger
from src.utils.paths import DATA_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR, RESEARCH_DATA_DIR, ROOT_DIR, TABLES_DIR

logger = setup_logger("web_advisor_engine")

def _normalize_ollama_url(url: Any) -> Optional[str]:
    s = str(url or "").strip().rstrip("/")
    if not s:
        return None
    if s.startswith(("https://", "http://")):
        return s
    return None


def _get_llm_env_defaults() -> Dict[str, Any]:
    prov = str(os.getenv("LLM_PROVIDER", "gemini") or "gemini").strip().lower()
    if prov not in {"gemini", "ollama", "openai", "anthropic"}:
        prov = "gemini"
    raw_url = _normalize_ollama_url(os.getenv("OLLAMA_BASE_URL", ""))
    raw_model = str(os.getenv("LLM_MODEL", "") or "").strip()
    if not raw_model:
        raw_model = "qwen2.5:14b" if prov == "ollama" else "gemini-3.1-flash-lite"
    return {
        "provider": prov,
        "model": raw_model,
        "ollama_url": raw_url or "",
        "ollama_configured": bool(raw_url),
    }


def _resolve_llm_route(
    provider: Optional[str],
    model: Optional[str],
    ollama_url: Any,
) -> Tuple[str, str, Optional[str]]:
    defaults = _get_llm_env_defaults()
    req_prov = str(provider or "").strip().lower()
    req_model = str(model or "").strip()
    req_url = _normalize_ollama_url(ollama_url)

    prov = req_prov or defaults["provider"]
    if req_url:
        clean_url: Optional[str] = req_url
        if prov in {"gemini", "ollama"}:
            prov = "ollama"
    elif prov == "ollama":
        clean_url = _normalize_ollama_url(defaults["ollama_url"])
    else:
        clean_url = None

    mdl = req_model or (
        defaults["model"]
        if prov == defaults["provider"]
        else ("qwen2.5:14b" if prov == "ollama" else "gemini-3.1-flash-lite")
    )
    return prov, mdl, clean_url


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
VN_TZ = timezone(timedelta(hours=7))

DEFAULT_ACTIVE_SOURCES: List[str] = [
    "CafeF OHLCV / vnstock",
    "CafeF BCTC",
    "CafeF Sự kiện",
    "CafeF CBTT",
    "CafeF RSS",
    "Vietstock RSS",
    "VnExpress RSS",
]

CORP_EVENT_TYPE_VI: Dict[str, str] = {
    "cash_dividend": "Cổ tức tiền mặt",
    "stock_dividend": "Cổ tức / Thưởng CP",
    "issuance": "Phát hành / Tăng vốn",
    "agm_egm": "ĐHĐCĐ",
    "earnings": "KQKD",
    "other": "Sự kiện khác",
}

PIT_STATUS_VI: Dict[str, str] = {
    "CONFIRMED_HOSE_DISCLOSURE": "Xác minh HOSE",
    "CONFIRMED_IR_PORTAL": "Xác minh IR",
    "CONFIRMED_OFFICIAL_PDF": "Xác minh PDF",
    "VERIFIED_CAFEF_CBTT": "Xác minh CBTT CafeF",
    "VERIFIED_PIT": "Xác minh CBTT CafeF",
    "VERIFIED_LIVE_CAFEF_DISCLOSURE": "Xác minh CBTT CafeF",
    "VERIFIED_LIVE_VNSTOCK": "Xác minh VNStock",
    "STATUTORY_DEADLINE_CONSERVATIVE_PIT": "Hạn luật định PIT",
}

EVENT_TYPE_VI: Dict[str, str] = {
    "earnings": "KQKD / Lợi nhuận",
    "dividend_capital": "Cổ tức / Tăng vốn",
    "governance_management": "Quản trị / HĐQT",
    "credit_macro_policy": "Tín dụng / Vĩ mô",
    "risk_legal": "Rủi ro / Pháp lý",
    "market_commentary": "Nhận định thị trường",
    "routine_admin": "Hành chính",
}

SENTIMENT_VI: Dict[str, str] = {
    "positive": "Tích cực",
    "neutral": "Trung tính",
    "negative": "Tiêu cực",
}

MATERIALITY_VI: Dict[str, str] = {
    "high": "Cao",
    "medium": "Trung bình",
    "low": "Thấp",
}


def _source_label(raw_source: str) -> str:
    s = str(raw_source or "").strip().lower()
    if "vietstock" in s:
        return "Vietstock"
    if "vnexpress" in s:
        return "VnExpress"
    if "rss" in s and "cafef" in s:
        return "CafeF RSS"
    if "cafef" in s:
        return "CafeF CBTT"
    return raw_source or "CafeF"


def _build_vietnamese_rationale(
    snap: MultiAgentSnapshot,
    row: Optional[pd.Series],
    fund: Dict[str, Any],
) -> str:
    """Generate consistent Vietnamese rationale directly from the snapshot's actual scores & action."""
    act = snap.judge.action
    js = float(snap.judge.target_score)
    tech = float(snap.technical.score)
    f_score = float(snap.fundamental.score)
    n_score = float(snap.news.score)
    reg_name = snap.regime.regime

    rsi_val = float(row["rsi_14"]) if (row is not None and pd.notna(row.get("rsi_14"))) else None
    mom5 = float(row["momentum_5d"]) if (row is not None and pd.notna(row.get("momentum_5d"))) else None
    roe = fund.get("roe_ttm")
    roe_txt = f"ROE {float(roe) * 100:.1f}%" if roe is not None and math.isfinite(float(roe)) else ""
    rsi_txt = f"RSI14={rsi_val:.1f}" if rsi_val is not None else ""
    mom_txt = f"Mom5d={mom5 * 100:+.1f}%" if mom5 is not None else ""

    drivers: List[str] = []
    if f_score >= 0.25:
        drivers.append(f"nền tảng BCTC PIT tích cực ({f_score:+.2f}" + (f", {roe_txt}" if roe_txt else "") + ")")
    elif f_score <= -0.15:
        drivers.append(f"BCTC PIT kém tích cực ({f_score:+.2f})")

    if tech >= 0.08:
        drivers.append(f"kỹ thuật hỗ trợ hồi phục ({tech:+.2f}" + (f", {rsi_txt}" if rsi_txt else "") + ")")
    elif tech <= -0.10:
        drivers.append(f"kỹ thuật ngắn hạn suy yếu ({tech:+.2f}" + (f", {mom_txt}" if mom_txt else "") + ")")

    if n_score >= 0.10:
        drivers.append(f"tin tức thuận lợi ({n_score:+.2f})")
    elif n_score <= -0.10:
        drivers.append(f"tin tức kém thuận lợi ({n_score:+.2f})")

    detail_str = "; ".join(drivers) if drivers else (f"{rsi_txt}, {mom_txt}".strip(", ") or f"điểm tổng hợp {js:+.3f}")

    if act == "BUY":
        return f"Ưu tiên giải ngân có kiểm soát trong {reg_name} (Judge {js:+.3f}): {detail_str}."
    if act == "REDUCE":
        return f"Giữ thế phòng thủ / giảm tỷ trọng trong {reg_name} (Judge {js:+.3f}): {detail_str}."
    return f"Quan sát nắm giữ cân bằng (Judge {js:+.3f}): {detail_str}."


def _translate_playbook_rule(rule: str) -> str:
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
        self._auto_sync_stop = threading.Event()
        self._auto_sync_thread: Optional[threading.Thread] = None
        self._auto_sync_enabled: bool = False
        self._auto_sync_interval_sec: int = 1800
        self._next_sync_at: Optional[str] = None
        self._last_auto_sync_status: str = "idle"
        self._last_auto_sync_message: str = "Sẵn sàng tự động đồng bộ đa nguồn"

        self.tech_df: pd.DataFrame = pd.DataFrame()
        self.news_df: pd.DataFrame = pd.DataFrame()
        self.fund_df: pd.DataFrame = pd.DataFrame()
        self.events_df: pd.DataFrame = pd.DataFrame()
        self.manifest: Dict[str, Any] = {}
        self.data_source_mode: str = "live"
        self.latest_panel: pd.DataFrame = pd.DataFrame()
        self.base_snapshots: List[MultiAgentSnapshot] = []
        self.debate_traces: Dict[str, DebateVetoTrace] = {}
        self.playbook_rules: List[str] = []
        self.live_rationales: Dict[str, str] = {}
        self.model_eval: Dict[str, Any] = {}
        self.as_of: str = ""
        self.digest_builder = SmartNotificationDigestBuilder()
        self.push_dispatcher = MobilePushDispatcher(config_dir=self.live_data_dir)

        self.reload_data()

    @property
    def is_syncing(self) -> bool:
        return self._sync_lock.locked()

    def is_data_stale(self, stale_after_seconds: int = 900) -> bool:
        """Check whether live data should be refreshed automatically on startup or schedule."""
        with self._lock:
            if self.data_source_mode != "live":
                return True
            synced_at = str(self.manifest.get("synced_at", "")).strip()
            as_of = str(self.as_of or "").strip()
        if not synced_at:
            return True
        try:
            synced_dt = datetime.fromisoformat(synced_at)
            if synced_dt.tzinfo is None:
                synced_dt = synced_dt.replace(tzinfo=VN_TZ)
            now_vn = datetime.now(VN_TZ)
            if (now_vn - synced_dt).total_seconds() >= stale_after_seconds:
                return True
            if as_of and now_vn.weekday() < 5 and as_of < now_vn.strftime("%Y-%m-%d"):
                return True
        except Exception:
            return True
        return False

    def get_auto_sync_status(self) -> Dict[str, Any]:
        """Return autonomous background collector state for UI status pill and /api/health."""
        with self._lock:
            sources = list(self.manifest.get("sources") or DEFAULT_ACTIVE_SOURCES)
            last_sync_at = str(self.manifest.get("synced_at", ""))
        return json_safe({
            "enabled": bool(self._auto_sync_enabled),
            "running": bool(self.is_syncing),
            "interval_minutes": max(1, int(round(self._auto_sync_interval_sec / 60))),
            "last_sync_at": last_sync_at,
            "next_sync_at": self._next_sync_at,
            "last_status": self._last_auto_sync_status,
            "last_message": self._last_auto_sync_message,
            "sources": sources,
        })

    def start_auto_sync(
        self,
        interval_minutes: int = 30,
        initial_delay_seconds: float = 2.0,
        stale_after_seconds: int = 900,
        mode: str = "online_hedge",
    ) -> None:
        """Start autonomous background data collector thread (safe to call once)."""
        if self._auto_sync_thread is not None and self._auto_sync_thread.is_alive():
            return
        self._auto_sync_stop.clear()
        self._auto_sync_enabled = True
        self._auto_sync_interval_sec = max(60, int(interval_minutes) * 60)

        def _worker() -> None:
            if initial_delay_seconds > 0 and self._auto_sync_stop.wait(initial_delay_seconds):
                return
            if self.is_data_stale(stale_after_seconds=stale_after_seconds):
                self._run_auto_sync_once(mode=mode)

            while not self._auto_sync_stop.is_set():
                nxt = datetime.now(VN_TZ) + timedelta(seconds=self._auto_sync_interval_sec)
                self._next_sync_at = nxt.isoformat()
                if self._auto_sync_stop.wait(self._auto_sync_interval_sec):
                    break
                self._run_auto_sync_once(mode=mode)

        self._auto_sync_thread = threading.Thread(
            target=_worker,
            name="advisor-auto-sync",
            daemon=True,
        )
        self._auto_sync_thread.start()

    def _run_auto_sync_once(self, mode: str = "online_hedge") -> None:
        try:
            self._last_auto_sync_status = "syncing"
            self._last_auto_sync_message = "Bot đang tự động thu thập CafeF, Vietstock, VnExpress & BCTC..."
            code, payload = self.sync_from_internet(mode=mode, max_new_news=15)
            if code == 200:
                self._last_auto_sync_status = "ok"
                self._last_auto_sync_message = str(payload.get("message", "Đã tự động đồng bộ dữ liệu."))
                if self.push_dispatcher.should_auto_push():
                    try:
                        push_res = self.push_digest_to_mobile(window_days=3, mode="auto", force=False)
                        if not push_res.get("skipped") and push_res.get("ok"):
                            logger.info("Auto-pushed CafeF AI Digest to mobile.")
                    except Exception as p_exc:
                        logger.warning(f"Auto-push mobile warning: {p_exc}")
            elif code == 409:
                self._last_auto_sync_status = "ok"
            else:
                self._last_auto_sync_status = "warning"
                self._last_auto_sync_message = str(payload.get("message", "Đồng bộ tự động gặp cảnh báo."))
        except Exception as exc:
            logger.warning(f"Background auto-sync error: {exc}")
            self._last_auto_sync_status = "warning"
            self._last_auto_sync_message = f"Lỗi thu thập tự động: {exc}"

    def stop_auto_sync(self) -> None:
        """Stop autonomous background collector cleanly."""
        self._auto_sync_enabled = False
        self._auto_sync_stop.set()
        if self._auto_sync_thread is not None and self._auto_sync_thread.is_alive():
            self._auto_sync_thread.join(timeout=2.0)
        self._auto_sync_thread = None

    def reload_data(self) -> None:
        """Load latest live (or fallback research) data and recompute Multi-Agent snapshots."""
        with self._lock:
            live_tech = self.live_data_dir / "live_technical_features.parquet"
            live_news = self.live_data_dir / "live_news_structured.parquet"
            live_fund = self.live_data_dir / "live_fundamentals_pit.parquet"
            live_events = self.live_data_dir / "live_corporate_events.parquet"
            proc_events = PROCESSED_DATA_DIR / "corporate_events.parquet"
            live_manifest = self.live_data_dir / "live_sync_manifest.json"

            if live_tech.is_file():
                self.data_source_mode = "live"
                self.tech_df = pd.read_parquet(live_tech)
                self.news_df = pd.read_parquet(live_news) if live_news.is_file() else pd.DataFrame()
                self.fund_df = pd.read_parquet(live_fund) if live_fund.is_file() else pd.DataFrame()
                self.events_df = (
                    pd.read_parquet(live_events)
                    if live_events.is_file()
                    else (pd.read_parquet(proc_events) if proc_events.is_file() else pd.DataFrame())
                )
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
                self.events_df = pd.read_parquet(proc_events) if proc_events.is_file() else pd.DataFrame()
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

            self.latest_panel = _score_latest_day_with_ml(
                self.tech_df,
                fundamental_df=self.fund_df,
                news_df=self.news_df,
            )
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
            debate_orch = DebateVetoOrchestrator(
                mode="rule",
                n_rounds=2,
                enable_veto=True,
                anonymize_tickers=True,
                event_study_priors=ev_priors or None,
            )
            _, d_traces = debate_orch.evaluate_day(
                day_panel=self.latest_panel,
                fundamental_df=self.fund_df,
                news_df=self.news_df,
                ml_prior_col="pred_ML_Ensemble3C",
            )
            self.debate_traces = {tr.ticker: tr for tr in d_traces}
            self.model_eval = compute_rolling_live_self_eval(
                self.tech_df,
                fundamental_df=self.fund_df,
                news_df=self.news_df,
                cache_path=self.live_out_dir / "live_model_eval.json",
                audit_csv_path=self.tables_dir / "accuracy_post_fix_audit.csv",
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
            pit_st = str(r.get("pit_status", ""))
            out[str(r["ticker"])] = {
                "fiscal_period": str(r.get("fiscal_period", "")),
                "announce_date": str(r.get("announce_date", ""))[:10],
                "available_date": str(r.get("available_date", ""))[:10],
                "report_basis": str(r.get("report_basis", "")),
                "pit_status": pit_st,
                "pit_status_vi": PIT_STATUS_VI.get(pit_st, pit_st or "PIT"),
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

    def get_model_eval(self) -> Dict[str, Any]:
        """Return cached rolling live self-evaluation and frozen OOS benchmark metrics."""
        with self._lock:
            return json_safe(dict(self.model_eval or {}))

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
            debate_map = dict(self.debate_traces)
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
            tr = debate_map.get(t)
            veto_sev = tr.risk_veto.severity if (tr is not None and tr.risk_veto.veto_triggered) else "NONE"
            j_final = tr.final_snapshot.judge if tr is not None else s.judge
            raw_pu = j_final.prob_up if j_final.prob_up is not None else (row.get("prob_up") if row is not None else None)
            raw_ps = j_final.prob_sideways if j_final.prob_sideways is not None else (row.get("prob_sideways") if row is not None else None)
            raw_pd = j_final.prob_down if j_final.prob_down is not None else (row.get("prob_down") if row is not None else None)
            try:
                p_up = float(raw_pu) if (raw_pu is not None and pd.notna(raw_pu)) else (1.0 / 3.0)
                p_sw = float(raw_ps) if (raw_ps is not None and pd.notna(raw_ps)) else (1.0 / 3.0)
                p_dn = float(raw_pd) if (raw_pd is not None and pd.notna(raw_pd)) else (1.0 / 3.0)
            except (TypeError, ValueError):
                p_up, p_sw, p_dn = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
            p_sum = p_up + p_sw + p_dn
            if p_sum > 1e-9:
                p_up, p_sw, p_dn = p_up / p_sum, p_sw / p_sum, p_dn / p_sum

            effective_action = s.judge.action
            if tr is not None and tr.risk_veto.veto_triggered:
                if tr.risk_veto.severity == "HARD_VETO" and s.judge.action == "BUY":
                    effective_action = tr.risk_veto.final_action
                    w = 0.0
                elif tr.risk_veto.severity == "SOFT_HAIRCUT" and w > 1e-9:
                    w = w * float(tr.risk_veto.exposure_multiplier)

            # Prevent allocating fresh weight when BEAR_STRESS + M8 calibrated REDUCE + downside >= 55%
            if (
                base_regime.regime == "BEAR_STRESS"
                and tr is not None
                and tr.final_snapshot.judge.action == "REDUCE"
                and p_dn >= 0.55
            ):
                if effective_action == "BUY":
                    effective_action = "HOLD"
                w = 0.0

            raw_shares = (cap * w) / close_vnd if (close_vnd > 0 and w > 1e-9) else 0.0
            lot_shares = int(round_to_hose_lot(raw_shares)) if raw_shares >= 100 else 0
            est_val = float(lot_shares * close_vnd)
            total_invested_vnd += est_val
            actual_w_pct = (est_val / cap * 100.0) if cap > 0 else 0.0

            f_info = fund_map.get(t, {})
            rat = _build_vietnamese_rationale(s, row, f_info)
            dv_payload: Optional[Dict[str, Any]] = None
            if tr is not None and tr.bull_arguments and tr.bear_arguments:
                b_last = tr.bull_arguments[-1]
                s_last = tr.bear_arguments[-1]
                dv_payload = {
                    "n_rounds": tr.n_rounds,
                    "bull_conviction": round(float(b_last.conviction), 3),
                    "bull_thesis": b_last.thesis,
                    "bull_points": list(b_last.key_points),
                    "bear_conviction": round(float(s_last.conviction), 3),
                    "bear_thesis": s_last.thesis,
                    "bear_points": list(s_last.key_points),
                    "debate_spread": round(float(tr.debate_spread), 3),
                    "veto_triggered": bool(tr.risk_veto.veto_triggered),
                    "veto_severity": tr.risk_veto.severity,
                    "veto_rules": list(tr.risk_veto.triggered_rules),
                    "veto_rationale": tr.risk_veto.rationale,
                    "original_action": tr.risk_veto.original_action,
                    "final_action": tr.risk_veto.final_action,
                    "exposure_multiplier": round(float(tr.risk_veto.exposure_multiplier), 2),
                }

            tier_code, tier_vi = classify_conviction_tier(
                p_up,
                p_sw,
                p_dn,
                veto_severity=veto_sev,
                action=effective_action,
            )

            bank_item: Dict[str, Any] = {
                "ticker": t,
                "close_vnd": round(close_vnd, 0),
                "ret_1d": json_safe(row["ret_1d"]) if row is not None else None,
                "momentum_5d": json_safe(row["momentum_5d"]) if row is not None else None,
                "momentum_20d": json_safe(row["momentum_20d"]) if row is not None else None,
                "close_to_sma_20d": json_safe(row.get("close_to_sma_20d")) if row is not None else None,
                "close_to_sma_50d": json_safe(row.get("close_to_sma_50d")) if row is not None else None,
                "rsi_14": json_safe(row["rsi_14"]) if row is not None else None,
                "macd_hist": json_safe(row["macd_hist"]) if row is not None else None,
                "volatility_20d_ann": json_safe(row["volatility_20d_ann"]) if row is not None else None,
                "volume": int(float(row["Volume"])) if row is not None and pd.notna(row["Volume"]) else 0,
                "ml_logistic_prior": round(float(row.get("pred_ML_Logistic", 0.0)), 4) if row is not None else 0.0,
                "ml_mlp_prior": round(float(row.get("pred_ML_MLP", 0.0)), 4) if row is not None else 0.0,
                "ml_ensemble_3c": round(float(row.get("pred_ML_Ensemble3C", p_up - p_dn)), 4) if row is not None else round(p_up - p_dn, 4),
                "prob_up_pct": round(p_up * 100.0, 1),
                "prob_sideways_pct": round(p_sw * 100.0, 1),
                "prob_down_pct": round(p_dn * 100.0, 1),
                "conviction_tier": tier_code,
                "conviction_tier_vi": tier_vi,
                "tech_score": round(float(s.technical.score), 4),
                "fund_score": round(float(s.fundamental.score), 4),
                "fund_pit_status": s.fundamental.pit_status,
                "news_score": round(float(s.news.score), 4),
                "judge_score": round(float(s.judge.target_score), 4),
                "action": effective_action,
                "raw_action": s.judge.action,
                "confidence": round(float(s.judge.conviction), 3),
                "target_weight_pct": round(w * 100.0, 2),
                "actual_weight_pct": round(actual_w_pct, 2),
                "target_shares": lot_shares,
                "est_order_vnd": round(est_val, 0),
                "recent_news_14d": news_cnt_by_t.get(t, 0),
                "fundamental": f_info,
                "debate_veto": dv_payload,
                "dissent_summary": (tr.dissent_summary if (tr is not None and tr.dissent_summary) else s.dissent_summary),
                "consistency_warnings": list(s.consistency_warnings),
                "rationale": rat,
            }
            bank_item["price_levels"] = _compute_price_levels(bank_item)
            bank_item["proposal_summary"] = _format_proposal_line(bank_item)
            banks.append(bank_item)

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
                "friendly_vi": REGIME_FRIENDLY_VI.get(base_regime.regime, base_regime.regime),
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
            "events_summary": {
                "total_events": int(len(self.events_df)) if self.events_df is not None else 0,
                "recent_events": self.get_corporate_events(ticker="ALL", limit=12)["items"],
            },
            "playbook_rules": [_translate_playbook_rule(r) for r in rules],
            "model_eval": self.get_model_eval(),
            "auto_sync": self.get_auto_sync_status(),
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
            event_rows = self.get_corporate_events(ticker=t, limit=12)["items"]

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
                "pit_status_vi": PIT_STATUS_VI.get(str(r.get("pit_status", "")), str(r.get("pit_status", ""))),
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
            for _, r in fund_rows.head(28).iterrows()
        ]

        return json_safe({
            "ticker": t,
            "days": len(series),
            "series": series,
            "quarters": quarters,
            "news": news_rows,
            "events": event_rows,
        })

    def get_corporate_events(
        self,
        ticker: str = "ALL",
        event_type: str = "ALL",
        limit: int = 40,
    ) -> Dict[str, Any]:
        """Return dividends, stock bonus & capital issuance history for 7 banks."""
        t_filter = str(ticker or "ALL").strip().upper()
        et_filter = str(event_type or "ALL").strip().lower()
        n_lim = int(np.clip(int(limit or 40), 1, 200))

        with self._lock:
            if self.events_df is None or self.events_df.empty:
                return {"total": 0, "items": []}
            ed = self.events_df.copy()

        if t_filter in DEFAULT_BANK_TICKERS:
            ed = ed[ed["ticker"].astype(str).str.upper() == t_filter]
        if et_filter not in {"all", ""}:
            ed = ed[ed["event_type"].astype(str).str.lower() == et_filter]

        ed["ex_sort"] = pd.to_datetime(ed["ex_date"], errors="coerce")
        ed = ed.sort_values(["ex_sort", "ticker"], ascending=[False, True])
        total_matched = int(len(ed))
        ed = ed.head(n_lim)

        items: List[Dict[str, Any]] = []
        for _, r in ed.iterrows():
            et_raw = str(r.get("event_type", "other"))
            ex_dt = pd.to_datetime(r.get("ex_date"), errors="coerce")
            items.append({
                "ticker": str(r.get("ticker", "")),
                "event_type": et_raw,
                "event_type_vi": CORP_EVENT_TYPE_VI.get(et_raw, et_raw),
                "ex_date": ex_dt.strftime("%Y-%m-%d") if pd.notna(ex_dt) else "",
                "value": json_safe(r.get("value")),
                "value_text": str(r.get("value_text", "")) if pd.notna(r.get("value_text")) else "",
                "raw_text": str(r.get("raw_text", "")),
                "source": str(r.get("source", "cafef_lichsukien")),
            })
        return json_safe({"total": total_matched, "items": items})

    def get_news_feed(
        self,
        ticker: str = "ALL",
        query: str = "",
        materiality: str = "ALL",
        source: str = "ALL",
        limit: int = 30,
    ) -> Dict[str, Any]:
        """Return filtered, newest-first web-crawled multi-source news items."""
        t_filter = str(ticker or "ALL").strip().upper()
        m_filter = str(materiality or "ALL").strip().lower()
        s_filter = str(source or "ALL").strip().lower()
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
        if s_filter in {"cafef", "vietstock", "vnexpress"}:
            nd = nd[nd["source"].astype(str).str.lower().str.contains(s_filter, regex=False)]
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
            raw_src = str(r.get("source", "cafef"))
            ev_raw = str(r.get("event_type", ""))
            sent_raw = str(r.get("sentiment", "neutral")).lower()
            mat_raw = str(r.get("materiality", "low")).lower()
            items.append({
                "article_id": str(r.get("article_id", "")),
                "ticker": str(r.get("ticker", "")),
                "pub_date": str(r.get("pub_date", ""))[:10],
                "effective_date": str(r.get("effective_date", ""))[:10],
                "source": raw_src,
                "source_label": _source_label(raw_src),
                "event_type": ev_raw,
                "event_type_vi": EVENT_TYPE_VI.get(ev_raw, ev_raw or "Tin thị trường"),
                "sentiment": sent_raw,
                "sentiment_vi": SENTIMENT_VI.get(sent_raw, sent_raw),
                "sentiment_score": json_safe(r.get("sentiment_score")),
                "materiality": mat_raw,
                "materiality_vi": MATERIALITY_VI.get(mat_raw, mat_raw),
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
                "message": fallback_msg or "Đã đồng bộ dữ liệu đa nguồn (CafeF, Vietstock, VnExpress & BCTC PIT).",
                "manifest": res.get("manifest", {}),
                "token_usage": res.get("token_usage", {}),
                "state": state,
            })
        except Exception as exc:
            logger.error(f"sync_from_internet unexpected error: {exc}")
            return 500, json_safe({
                "status": "error",
                "message": f"Không thể hoàn tất đồng bộ dữ liệu: {exc}",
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

        lines.extend(["", "SU KIEN CO TUC & TANG VON GAN NHAT:"])
        ev_items = self.get_corporate_events(
            ticker=mentioned_tickers[0] if len(mentioned_tickers) == 1 else "ALL",
            limit=6,
        )["items"]
        for ev in ev_items:
            lines.append(f"- {ev['ex_date']} | {ev['ticker']} | {ev['event_type_vi']} | {ev['raw_text']}")

        lines.extend(["", "TIN TUC DA NGUON MOI NHAT DA CAU TRUC HOA:"])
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

        # 1. Corporate events / dividend query (supports both specific ticker(s) and market-wide)
        if any(k in q_low for k in ("cổ tức", "chốt quyền", "gdkhq", "tăng vốn", "chia thưởng", "bán ưu đãi")):
            if mentioned_tickers:
                lines = [f"**Lịch sự kiện Cổ tức & Tăng vốn của {', '.join(mentioned_tickers[:3])}:**"]
                found = 0
                for t in mentioned_tickers[:3]:
                    for ev in self.get_corporate_events(ticker=t, limit=6)["items"]:
                        val_s = ev["value_text"] or (f"{ev['value']}%" if ev.get("value") is not None else "—")
                        lines.append(
                            f"- **[{ev['ticker']} | GDKHQ {ev['ex_date']}]** {ev['event_type_vi']} (`{val_s}`): {ev['raw_text']}"
                        )
                        found += 1
                if found == 0:
                    return f"Chưa ghi nhận sự kiện cổ tức/tăng vốn nào cho {', '.join(mentioned_tickers[:3])}."
                return "\n".join(lines)

            ev_items = self.get_corporate_events(ticker="ALL", limit=8)["items"]
            if not ev_items:
                return "Hiện chưa có dữ liệu sự kiện cổ tức/tăng vốn nào được đồng bộ."
            lines = ["**Lịch sự kiện Cổ tức & Tăng vốn gần nhất (7 ngân hàng HOSE):**"]
            for ev in ev_items:
                val_s = ev["value_text"] or (f"{ev['value']}%" if ev.get("value") is not None else "—")
                lines.append(f"- **[{ev['ticker']} | GDKHQ {ev['ex_date']}]** {ev['event_type_vi']} (`{val_s}`): {ev['raw_text']}")
            return "\n".join(lines)

        # 2. Mentioned ticker(s) deep-dive
        if mentioned_tickers:
            for t in mentioned_tickers[:3]:
                b = by_t.get(t)
                if not b:
                    continue
                f = b.get("fundamental") or {}
                t_news = self.get_news_feed(ticker=t, limit=2)["items"]
                rsi_str = f"{float(b['rsi_14']):.1f}" if b.get("rsi_14") is not None else "N/A"
                parts.append(
                    f"**{t} — Hạng #{b['rank']} ({b['action']}, Điểm Judge `{b['judge_score']:+.3f}`)**\n"
                    f"- Giá đóng cửa ({state['as_of']}): **{_fmt_vnd(b['close_vnd'])}** | 1d: `{_fmt_signed_pct(b.get('ret_1d'))}` | 5d: `{_fmt_signed_pct(b.get('momentum_5d'))}` | 20d: `{_fmt_signed_pct(b.get('momentum_20d'))}` | RSI14: `{rsi_str}`.\n"
                    f"- Đề xuất cho vốn **{_fmt_vnd(state['capital_vnd'])}** (`{state['risk_profile']}`): tỷ trọng mục tiêu **{b['actual_weight_pct']:.1f}%** (~**{b['target_shares']:,} cổ phiếu** lô 100, ước tính **{_fmt_vnd(b['est_order_vnd'])}**).\n"
                    f"- BCTC PIT ({f.get('fiscal_period', 'N/A')}, công bố `{f.get('announce_date', 'N/A')}`): ROE TTM `{_fmt_pct(f.get('roe_ttm'), 1)}`, NIM `{_fmt_pct(f.get('nim_ttm'), 2)}`, CIR `{_fmt_pct(f.get('cir_proxy'), 1)}`, Tăng trưởng LNST YoY `{_fmt_signed_pct(f.get('profit_growth_yoy'), 1)}`.\n"
                    f"- Lý luận mô hình: {b['rationale']}"
                )
                if t_news:
                    parts.append(
                        "- Tin CafeF mới nhất của " + t + ": "
                        + " | ".join(f"[{n['pub_date']}] {n['title']} ({n['sentiment']})" for n in t_news)
                    )
                t_events = self.get_corporate_events(ticker=t, limit=2)["items"]
                if t_events:
                    parts.append(
                        "- Sự kiện cổ tức / tăng vốn gần nhất của " + t + ": "
                        + " | ".join(f"[{ev['ex_date']}] {ev['raw_text']}" for ev in t_events)
                    )
            return "\n\n".join(parts)

        # 3. News-focused question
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
        ollama_url: Optional[str] = None,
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
                eff_prov, eff_model, eff_url = _resolve_llm_route(provider, model, ollama_url)
                client = llm_client or LLMClient(
                    provider=eff_prov,
                    model_name=eff_model,
                    base_url=eff_url,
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

    def get_notification_digest(
        self,
        window_days: int = 7,
        ticker: str = "ALL",
        mode: str = "auto",
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        ollama_url: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> Dict[str, Any]:
        """Build Apple-style grouped notification digest + grounded investment proposals."""
        eff_prov, eff_model, eff_url = _resolve_llm_route(provider, model, ollama_url)
        state = self.get_dashboard_state(capital_vnd=capital_vnd, risk_profile=risk_profile, p0_guard=p0_guard)
        news_items = self.get_news_feed(ticker=ticker, limit=100).get("items", [])
        events_items = self.get_corporate_events(ticker=ticker, limit=80).get("items", [])
        return json_safe(
            self.digest_builder.build_digest(
                dashboard_state=state,
                news_items=news_items,
                events_items=events_items,
                window_days=window_days,
                ticker=ticker,
                mode=mode,
                llm_client=llm_client,
                provider=eff_prov,
                model=eff_model,
                base_url=eff_url,
            )
        )

    def analyze_cafef_page(
        self,
        title: str = "",
        snippet: str = "",
        url: str = "",
        mode: str = "auto",
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        llm_client: Optional[LLMClient] = None,
    ) -> Dict[str, Any]:
        """Analyze an active CafeF page/article from the browser extension."""
        state = self.get_dashboard_state(capital_vnd=capital_vnd, risk_profile=risk_profile, p0_guard=p0_guard)
        news_items = self.get_news_feed(ticker="ALL", limit=60).get("items", [])
        return json_safe(
            self.digest_builder.analyze_page_article(
                title=title,
                snippet=snippet,
                url=url,
                dashboard_state=state,
                news_items=news_items,
                mode=mode,
                llm_client=llm_client,
                provider=provider,
                model=model,
            )
        )

    def get_push_config(self) -> Dict[str, Any]:
        """Return masked mobile push configuration (Telegram & ntfy)."""
        return json_safe(self.push_dispatcher.get_public_config())

    def get_llm_runtime_defaults(self) -> Dict[str, Any]:
        """Return non-secret LLM runtime defaults configured via Docker / .env."""
        return json_safe(_get_llm_env_defaults())

    def import_colab_output_zip(self, zip_bytes: bytes) -> Dict[str, Any]:
        """Safely extract whitelisted Colab outputs (.zip) into the workspace and reload state."""
        max_bytes = 50 * 1024 * 1024
        if not zip_bytes:
            raise ValueError("File zip rỗng.")
        if len(zip_bytes) > max_bytes:
            raise ValueError("File zip vượt quá giới hạn 50 MB.")

        allowed_prefixes = (
            "outputs/tables/",
            "outputs/figures/",
            "outputs/live_bot/",
            "outputs/logs/",
            "outputs/quality/",
            "data/live/",
        )
        allowed_exts = {".csv", ".json", ".jsonl", ".md", ".html", ".png", ".parquet", ".txt"}
        blocked_files = {"data/live/mobile_push_config.json", "data/live/mobile_push_state.json"}
        root_resolved = ROOT_DIR.resolve()
        extracted: List[str] = []

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = str(info.filename).replace("\\", "/").lstrip()
                while norm.startswith("./"):
                    norm = norm[2:]
                if (
                    not norm
                    or norm.startswith("/")
                    or ".." in norm.split("/")
                    or (len(norm) >= 2 and norm[1] == ":")
                ):
                    raise ValueError(f"Đường dẫn không an toàn trong zip: {info.filename}")
                if norm in blocked_files:
                    raise ValueError(f"Không cho phép ghi đè file cấu hình nhạy cảm: {norm}")
                if not norm.startswith(allowed_prefixes):
                    continue
                if Path(norm).suffix.lower() not in allowed_exts:
                    continue
                target = (root_resolved / norm).resolve()
                if not target.is_relative_to(root_resolved):
                    raise ValueError(f"Đường dẫn vượt khỏi thư mục dự án: {info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f:
                    target.write_bytes(src_f.read())
                extracted.append(norm)

        if not extracted:
            raise ValueError(
                "Không tìm thấy file output hợp lệ trong zip "
                "(chỉ nhận outputs/tables|figures|live_bot|logs|quality/ và data/live/)."
            )

        self.reload_data()
        return json_safe({
            "ok": True,
            "extracted_count": len(extracted),
            "extracted_files": extracted[:20],
            "as_of": self.as_of,
            "message": f"Đã nhập {len(extracted)} file output từ Google Colab và tải lại Web.",
        })

    def update_push_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Persist mobile push settings safely under data/live/."""
        return json_safe(self.push_dispatcher.update_config(payload))

    def get_push_preview(
        self,
        window_days: int = 7,
        mode: str = "auto",
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        ollama_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Preview exact friendly mobile notification text and clickable article links."""
        digest = self.get_notification_digest(
            window_days=window_days,
            mode=mode,
            capital_vnd=capital_vnd,
            risk_profile=risk_profile,
            p0_guard=p0_guard,
            provider=provider,
            model=model,
            ollama_url=ollama_url,
        )
        return json_safe(self.push_dispatcher.preview_digest(digest))

    def push_digest_to_mobile(
        self,
        window_days: int = 7,
        mode: str = "auto",
        force: bool = False,
        capital_vnd: float = 500_000_000.0,
        risk_profile: str = "balanced",
        p0_guard: bool = True,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        ollama_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate compact digest and push to configured mobile channels (ntfy / Telegram)."""
        digest = self.get_notification_digest(
            window_days=window_days,
            mode=mode,
            capital_vnd=capital_vnd,
            risk_profile=risk_profile,
            p0_guard=p0_guard,
            provider=provider,
            model=model,
            ollama_url=ollama_url,
        )
        res = self.push_dispatcher.send_digest(digest, force=force)
        return json_safe({
            **res,
            "mode_used": digest.get("mode_used"),
            "tokens_used": digest.get("tokens_used", 0),
            "push_config": self.get_push_config(),
        })
