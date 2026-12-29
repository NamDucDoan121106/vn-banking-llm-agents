"""Specialist and Judge Agents for Vietnamese Banking Stock Analysis.

Every agent enforces Point-in-Time (PIT) boundaries (`assert_no_future`,
`pit_eligible` checks) and supports both:
- `mode="llm"`: structured JSON inference via `LLMClient.generate_structured`
- `mode="rule"`: fast, deterministic rule-based scoring for full-history
  ablation and offline verification.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

from src.agents.prompts import render_prompt
from src.agents.schemas import (
    FundamentalSignal,
    JudgeDecision,
    NewsSentimentSignal,
    RegimeSignal,
    TechnicalSignal,
)
from src.llm.client import LLMClient
from src.regime.detector import build_regime_observation
from src.utils.assert_no_future import assert_no_future

AgentMode = Literal["rule", "llm"]

POSITIVE_KEYWORDS = (
    "báo lãi", "lãi ròng", "lãi sau thuế", "vượt kế hoạch", "kỷ lục",
    "phục hồi", "bứt phá", "tăng trưởng tín dụng", "nâng hạng", "chia cổ tức",
    "lành mạnh", "tích cực", "tăng vốn",
)
NEGATIVE_KEYWORDS = (
    "nợ xấu tăng", "sụt giảm", "thua lỗ", "lỗ ròng", "vi phạm", "bị phạt",
    "giảm lãi ròng", "lợi nhuận giảm", "lãi sau thuế giảm",
    "bốc hơi", "mất vốn hóa", "áp lực", "khởi tố", "khó khăn",
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _clip_unit(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


class TechnicalAgent:
    """Analyzes backward-looking technical indicators at close `as_of`."""

    SYSTEM_PROMPT = "Bạn là chuyên gia phân tích kỹ thuật cổ phiếu ngân hàng Việt Nam."

    def __init__(self, mode: AgentMode = "rule", llm_client: Optional[LLMClient] = None):
        self.mode = mode
        self.llm_client = llm_client

    def evaluate(self, row: pd.Series) -> TechnicalSignal:
        ticker = str(row["ticker"])
        as_of = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")

        metrics = {
            "ret_1d": round(_safe_float(row.get("ret_1d")), 5),
            "momentum_5d": round(_safe_float(row.get("momentum_5d")), 5),
            "momentum_20d": round(_safe_float(row.get("momentum_20d")), 5),
            "momentum_60d": round(_safe_float(row.get("momentum_60d")), 5),
            "close_to_sma_20d": round(_safe_float(row.get("close_to_sma_20d")), 5),
            "close_to_sma_50d": round(_safe_float(row.get("close_to_sma_50d")), 5),
            "rsi_14": round(_safe_float(row.get("rsi_14"), 50.0), 2),
            "relative_strength_20d": round(_safe_float(row.get("relative_strength_20d")), 5),
            "volatility_20d_ann": round(_safe_float(row.get("volatility_20d_ann"), 0.25), 4),
            "volume_zscore_20d": round(_safe_float(row.get("volume_zscore_20d")), 3),
        }

        if self.mode == "llm" and self.llm_client is not None:
            prompt = render_prompt(
                "technical_agent.txt",
                ticker=ticker,
                as_of=as_of,
                metrics_json=json.dumps(metrics, ensure_ascii=False, indent=2),
            )
            return self.llm_client.generate_structured(
                prompt=prompt,
                response_model=TechnicalSignal,
                system_prompt=self.SYSTEM_PROMPT,
            )

        mom5 = metrics["momentum_5d"]
        mom20 = metrics["momentum_20d"]
        rs20 = metrics["relative_strength_20d"]
        rsi = metrics["rsi_14"]
        c2sma20 = metrics["close_to_sma_20d"]
        c2sma50 = metrics["close_to_sma_50d"]
        ret1 = metrics["ret_1d"]
        vol20 = metrics["volatility_20d_ann"]

        cs_ret1 = _safe_float(row.get("_cs_ret_1d"), np.tanh(ret1 / 0.02))
        cs_mom5 = _safe_float(row.get("_cs_momentum_5d"), np.tanh(mom5 / 0.035))
        cs_c2sma20 = _safe_float(row.get("_cs_close_to_sma_20d"), np.tanh(c2sma20 / 0.04))
        regime_name = str(row.get("_market_regime") or "")
        if not regime_name:
            vni_m20 = _safe_float(row.get("vni_momentum_20d"), 0.0)
            vni_vol = _safe_float(row.get("vni_volatility_20d_ann"), 0.18)
            regime_name = "BULL_CALM" if (vni_m20 > 0.015 and vni_vol < 0.22) else "OTHER"

        # Structural 1d-5d pullback entry (anti-chasing on HOSE 5-day horizon) + regime-adaptive trend
        pullback_alpha = -0.22 * np.tanh(cs_ret1 / 1.2) - 0.18 * np.tanh(cs_mom5 / 1.2)
        if regime_name == "BULL_CALM":
            trend_component = (
                0.32 * np.tanh(rs20 / 0.04)
                + 0.25 * np.tanh(mom20 / 0.05)
                + 0.15 * np.tanh(c2sma50 / 0.06)
            )
        else:
            # In rotational/volatile/bear regimes, penalize over-extended breakouts and favor value mean-reversion
            trend_component = (
                -0.25 * np.tanh(cs_c2sma20 / 1.2)
                + 0.15 * np.tanh(c2sma50 / 0.08)
                - 0.10 * max(0.0, vol20 - 0.30) / 0.15
            )

        rsi_guard = -0.20 if rsi > 70.0 else (0.15 if (30.0 <= rsi <= 45.0) else 0.0)
        score = _clip_unit(trend_component + pullback_alpha + rsi_guard)
        if score > 0.15:
            label = "BULLISH"
        elif score < -0.15:
            label = "BEARISH"
        else:
            label = "NEUTRAL"

        conf = float(np.clip(abs(score) * 1.1, 0.15, 0.90))
        drivers = [
            f"Mom20d={mom20:+.2%}",
            f"RS_vs_VNI_20d={rs20:+.2%}",
            f"RSI14={rsi:.1f}",
        ]
        rationale = (
            f"{ticker} tại {as_of}: động lượng 20 phiên {mom20:+.2%}, "
            f"sức mạnh tương đối {rs20:+.2%}, RSI14={rsi:.1f} -> {label}."
        )
        return TechnicalSignal(
            ticker=ticker,
            as_of=as_of,
            signal=label,
            score=score,
            confidence=conf,
            key_drivers=drivers,
            rationale=rationale,
        )


class FundamentalAgent:
    """PIT-guarded fundamental analyst. Refuses unverified rows."""

    SYSTEM_PROMPT = "Bạn là chuyên gia phân tích cơ bản ngân hàng tuân thủ nghiêm ngặt Point-in-Time."

    def __init__(self, mode: AgentMode = "rule", llm_client: Optional[LLMClient] = None):
        self.mode = mode
        self.llm_client = llm_client

    def evaluate(
        self,
        ticker: str,
        as_of: str | pd.Timestamp,
        fundamental_df: Optional[pd.DataFrame] = None,
        ticker_alias: Optional[str] = None,
    ) -> FundamentalSignal:
        as_of_ts = pd.to_datetime(as_of).normalize()
        as_of_str = as_of_ts.strftime("%Y-%m-%d")

        if fundamental_df is None or fundamental_df.empty:
            return self._no_verified(ticker, as_of_str, "Không có bảng BCTC đầu vào.")

        sub = fundamental_df[fundamental_df["ticker"] == ticker].copy()
        if sub.empty or "available_date" not in sub.columns or "pit_eligible" not in sub.columns:
            return self._no_verified(ticker, as_of_str, "Thiếu cột available_date/pit_eligible.")

        sub["available_date"] = pd.to_datetime(sub["available_date"], errors="coerce").dt.normalize()
        pit_ok = sub[
            (sub["pit_eligible"].fillna(False).astype(bool))
            & (sub["available_date"].notna())
            & (sub["available_date"] <= as_of_ts)
        ].copy()

        if pit_ok.empty:
            return self._no_verified(
                ticker,
                as_of_str,
                "Chưa có BCTC đạt chuẩn PIT (Stage 5 PIT_STATUS=BLOCKED).",
            )

        assert_no_future(pit_ok, as_of=as_of_ts, date_col="available_date")
        latest = pit_ok.sort_values("available_date").iloc[-1]

        roe = _safe_float(latest.get("roe_ttm"), np.nan)
        roa = _safe_float(latest.get("roa_ttm"), np.nan)
        nim = _safe_float(latest.get("nim_ttm"), np.nan)
        cir = _safe_float(latest.get("cir_proxy"), np.nan)
        ldr = _safe_float(latest.get("ldr_proxy"), np.nan)
        prov_loans = _safe_float(latest.get("provision_to_loans"), np.nan)
        profit_g = _safe_float(latest.get("profit_growth_yoy"), np.nan)
        credit_g = _safe_float(latest.get("credit_growth_yoy"), np.nan)

        metrics = {
            "fiscal_period": str(latest.get("fiscal_period", "")),
            "available_date": latest["available_date"].strftime("%Y-%m-%d"),
            "roe_ttm": None if np.isnan(roe) else round(roe, 4),
            "roa_ttm": None if np.isnan(roa) else round(roa, 4),
            "nim_ttm": None if np.isnan(nim) else round(nim, 4),
            "cir_proxy": None if np.isnan(cir) else round(cir, 4),
            "ldr_proxy": None if np.isnan(ldr) else round(ldr, 4),
            "provision_to_loans": None if np.isnan(prov_loans) else round(prov_loans, 4),
            "profit_growth_yoy": None if np.isnan(profit_g) else round(profit_g, 4),
            "credit_growth_yoy": None if np.isnan(credit_g) else round(credit_g, 4),
        }

        if self.mode == "llm" and self.llm_client is not None:
            prompt_ticker = ticker_alias or ticker
            prompt = render_prompt(
                "fundamental_agent.txt",
                ticker=prompt_ticker,
                as_of=metrics["available_date"],
                pit_status="VERIFIED_PIT",
                metrics_json=json.dumps(metrics, ensure_ascii=False, indent=2),
            )
            parsed = self.llm_client.generate_structured(
                prompt=prompt,
                response_model=FundamentalSignal,
                system_prompt=self.SYSTEM_PROMPT,
            )
            return parsed.model_copy(
                update={
                    "ticker": ticker,
                    "as_of": as_of_str,
                    "pit_status": "VERIFIED_PIT",
                }
            )

        weighted_sum = 0.0
        active_weight = 0.0
        parts = []
        if np.isfinite(roe):
            weighted_sum += 0.30 * float(np.tanh((roe - 0.16) / 0.06))
            active_weight += 0.30
            parts.append(f"ROE={roe:.1%}")
        if np.isfinite(profit_g):
            weighted_sum += 0.22 * float(np.tanh(profit_g / 0.25))
            active_weight += 0.22
            parts.append(f"ProfitYoY={profit_g:+.1%}")
        if np.isfinite(nim):
            weighted_sum += 0.18 * float(np.tanh((nim - 0.032) / 0.01))
            active_weight += 0.18
            parts.append(f"NIM={nim:.2%}")
        if np.isfinite(roa):
            weighted_sum += 0.10 * float(np.tanh((roa - 0.015) / 0.008))
            active_weight += 0.10
            parts.append(f"ROA={roa:.2%}")
        if np.isfinite(cir):
            weighted_sum += 0.10 * float(np.tanh((0.38 - cir) / 0.12))
            active_weight += 0.10
            parts.append(f"CIR={cir:.1%}")
        if np.isfinite(credit_g):
            weighted_sum += 0.10 * float(np.tanh((credit_g - 0.12) / 0.12))
            active_weight += 0.10
            parts.append(f"CreditYoY={credit_g:+.1%}")

        score = _clip_unit(weighted_sum / active_weight) if active_weight > 0.0 else 0.0
        label = "BULLISH" if score > 0.15 else ("BEARISH" if score < -0.15 else "NEUTRAL")
        return FundamentalSignal(
            ticker=ticker,
            as_of=as_of_str,
            pit_status="VERIFIED_PIT",
            signal=label,
            score=score,
            confidence=float(np.clip(0.35 + abs(score) * 0.5, 0.2, 0.85)),
            key_metrics=parts,
            rationale=f"Dữ liệu PIT {metrics['fiscal_period']} (công bố {metrics['available_date']}): {', '.join(parts)}.",
        )

    @staticmethod
    def _no_verified(ticker: str, as_of_str: str, reason: str) -> FundamentalSignal:
        return FundamentalSignal(
            ticker=ticker,
            as_of=as_of_str,
            pit_status="NO_VERIFIED_FUNDAMENTAL",
            signal="NEUTRAL",
            score=0.0,
            confidence=0.0,
            key_metrics=[],
            rationale=reason,
        )


class NewsSentimentAgent:
    """PIT-safe news sentiment analyst using timezone-aware `published_at` (+07:00)."""

    SYSTEM_PROMPT = "Bạn là chuyên gia phân tích tâm lý tin tức tài chính ngân hàng Việt Nam."

    def __init__(
        self,
        mode: AgentMode = "rule",
        llm_client: Optional[LLMClient] = None,
        lookback_days: int = 7,
        event_study_priors: Optional[Dict[str, float]] = None,
    ):
        self.mode = mode
        self.llm_client = llm_client
        self.lookback_days = lookback_days
        self.event_study_priors = dict(event_study_priors) if event_study_priors else {}
        self._cache_lock = threading.Lock()
        self._cached_news_key: Optional[tuple[int, int]] = None
        self._cached_news_df: Optional[pd.DataFrame] = None
        self._cached_struct_key: Optional[tuple[int, int]] = None
        self._cached_struct_df: Optional[pd.DataFrame] = None

    @staticmethod
    def _is_structured_pit(news_df: pd.DataFrame) -> bool:
        return {"effective_date", "extraction_status"}.issubset(news_df.columns)

    def _get_prepared_structured_news(self, news_df: pd.DataFrame) -> pd.DataFrame:
        cache_key = (id(news_df), len(news_df))
        if self._cached_struct_key == cache_key and self._cached_struct_df is not None:
            return self._cached_struct_df

        with self._cache_lock:
            if self._cached_struct_key == cache_key and self._cached_struct_df is not None:
                return self._cached_struct_df
            df = news_df.copy()
            eff = pd.to_datetime(df["effective_date"], errors="coerce")
            if eff.dt.tz is not None:
                eff = eff.dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
            df["_eff_date"] = eff.dt.normalize()
            df = df[df["_eff_date"].notna()].sort_values("_eff_date").reset_index(drop=True)
            self._cached_struct_key = cache_key
            self._cached_struct_df = df
            return df

    def _get_prepared_news(self, news_df: pd.DataFrame) -> pd.DataFrame:
        cache_key = (id(news_df), len(news_df))
        if self._cached_news_key == cache_key and self._cached_news_df is not None:
            return self._cached_news_df

        with self._cache_lock:
            if self._cached_news_key == cache_key and self._cached_news_df is not None:
                return self._cached_news_df
            df = news_df.copy()
            pub = pd.to_datetime(df["published_at"], errors="coerce")
            if pub.dt.tz is None:
                pub = pub.dt.tz_localize("Asia/Ho_Chi_Minh")
            else:
                pub = pub.dt.tz_convert("Asia/Ho_Chi_Minh")
            df["_pub_vn"] = pub
            df = df[df["_pub_vn"].notna()].sort_values("_pub_vn").reset_index(drop=True)
            self._cached_news_key = cache_key
            self._cached_news_df = df
            return df

    def evaluate(
        self,
        ticker: str,
        as_of: str | pd.Timestamp,
        news_df: Optional[pd.DataFrame] = None,
    ) -> NewsSentimentSignal:
        as_of_ts = pd.to_datetime(as_of).normalize()
        as_of_str = as_of_ts.strftime("%Y-%m-%d")

        if news_df is None or news_df.empty:
            return self._no_news(ticker, as_of_str)

        if self._is_structured_pit(news_df):
            return self._evaluate_structured_pit(ticker=ticker, as_of_ts=as_of_ts, as_of_str=as_of_str, news_df=news_df)

        if "published_at" not in news_df.columns:
            return self._no_news(ticker, as_of_str)

        cutoff_ts = pd.Timestamp(f"{as_of_str} 16:00:00", tz="Asia/Ho_Chi_Minh")
        window_start = cutoff_ts - pd.Timedelta(days=self.lookback_days)

        df = self._get_prepared_news(news_df)

        # Filter strictly up to market close 16:00 VN time on `as_of`
        sub = df[
            (df["_pub_vn"] <= cutoff_ts)
            & (df["_pub_vn"] >= window_start)
        ].copy()

        if not sub.empty:
            assert_no_future(
                sub.assign(_pub_date=sub["_pub_vn"].dt.tz_localize(None).dt.normalize()),
                as_of=as_of_ts,
                date_col="_pub_date",
            )

        # Match ticker in ticker_candidates (list/str) or ticker column
        if not sub.empty:
            if "ticker" in sub.columns:
                sub = sub[sub["ticker"] == ticker]
            elif "ticker_candidates" in sub.columns:
                mask = sub["ticker_candidates"].apply(
                    lambda c: ticker in c if isinstance(c, (list, tuple, set, np.ndarray)) else (str(c) == ticker)
                )
                sub = sub[mask]

        if sub.empty:
            return self._no_news(ticker, as_of_str)

        sub = sub.sort_values("_pub_vn", ascending=False).head(10)
        n_articles = int(len(sub))

        if self.mode == "llm" and self.llm_client is not None:
            lines = []
            for _, art in sub.iterrows():
                lines.append(
                    f"- [{art['_pub_vn'].strftime('%Y-%m-%d %H:%M')}] "
                    f"{art.get('title', '')} | {art.get('lead', '')}"
                )
            prompt = render_prompt(
                "news_agent.txt",
                ticker=ticker,
                as_of=as_of_str,
                n_articles=n_articles,
                articles_text="\n".join(lines),
            )
            return self.llm_client.generate_structured(
                prompt=prompt,
                response_model=NewsSentimentSignal,
                system_prompt=self.SYSTEM_PROMPT,
            )

        # Deterministic lexicon scoring for rule/offline mode
        pos_hits = 0
        neg_hits = 0
        events: List[str] = []
        for _, art in sub.iterrows():
            txt = f"{art.get('title', '')} {art.get('lead', '')}".lower()
            pos_hits += sum(1 for kw in POSITIVE_KEYWORDS if kw in txt)
            neg_hits += sum(1 for kw in NEGATIVE_KEYWORDS if kw in txt)
            if len(events) < 3 and art.get("title"):
                events.append(str(art["title"])[:100])

        total_hits = pos_hits + neg_hits
        score = _clip_unit((pos_hits - neg_hits) / max(total_hits, 2))
        if score > 0.15:
            sent = "POSITIVE"
        elif score < -0.15:
            sent = "NEGATIVE"
        else:
            sent = "NEUTRAL"

        conf = float(np.clip(0.25 + 0.15 * min(n_articles, 4), 0.2, 0.85))
        return NewsSentimentSignal(
            ticker=ticker,
            as_of=as_of_str,
            n_articles=n_articles,
            sentiment=sent,
            score=score,
            confidence=conf,
            key_events=events,
            rationale=f"Có {n_articles} tin hợp lệ trước 16:00 {as_of_str} (pos={pos_hits}, neg={neg_hits}) -> {sent}.",
        )

    def _evaluate_structured_pit(
        self,
        ticker: str,
        as_of_ts: pd.Timestamp,
        as_of_str: str,
        news_df: pd.DataFrame,
    ) -> NewsSentimentSignal:
        """Evaluate pre-extracted Point-in-Time structured news/disclosures."""
        window_start = as_of_ts - pd.Timedelta(days=self.lookback_days)
        df = self._get_prepared_structured_news(news_df)

        sub = df[(df["_eff_date"] <= as_of_ts) & (df["_eff_date"] > window_start)].copy()
        if not sub.empty:
            assert_no_future(sub, as_of=as_of_ts, date_col="_eff_date")

        if not sub.empty:
            if "doc_category" in sub.columns:
                sub = sub[sub["doc_category"] != "DISCLOSURE_ADMIN"]
            sub = sub[sub["extraction_status"] != "RULE_ROUTINE_ADMIN"]

        if not sub.empty:
            if "ticker" in sub.columns:
                sub = sub[sub["ticker"].astype(str).str.upper() == ticker.upper()]
            elif "ticker_candidates" in sub.columns:
                mask = sub["ticker_candidates"].apply(
                    lambda c: ticker in c if isinstance(c, (list, tuple, set, np.ndarray)) else (str(c) == ticker)
                )
                sub = sub[mask]

        if sub.empty:
            return self._no_news(ticker, as_of_str)

        mat_rank = {"high": 3, "medium": 2, "low": 1}
        sub = sub.copy()
        sub["_mat_rank"] = sub["materiality"].map(mat_rank).fillna(0) if "materiality" in sub.columns else 0
        sub = sub.sort_values(["_mat_rank", "_eff_date"], ascending=[False, False]).head(10)
        n_articles = int(len(sub))

        if self.mode == "llm" and self.llm_client is not None:
            lines = []
            for _, art in sub.iterrows():
                eff_s = art["_eff_date"].strftime("%Y-%m-%d")
                if art.get("extraction_status") in {"LLM_EXTRACTED", "RULE_VN_LEXICON"}:
                    sc = _safe_float(art.get("sentiment_score"), 0.0)
                    txt_s = str(art.get("summary_en") or art.get("title") or "")
                    lines.append(
                        f"- [{eff_s} | {art.get('materiality', 'low')} | {art.get('event_type', 'market_commentary')} | "
                        f"{art.get('sentiment', 'neutral')} {sc:+.2f}] {txt_s}"
                    )
                else:
                    lines.append(f"- [{eff_s}] {art.get('title', '')} | {art.get('lead', '')}")
            prompt = render_prompt(
                "news_agent.txt",
                ticker=ticker,
                as_of=as_of_str,
                n_articles=n_articles,
                articles_text="\n".join(lines),
            )
            return self.llm_client.generate_structured(
                prompt=prompt,
                response_model=NewsSentimentSignal,
                system_prompt=self.SYSTEM_PROMPT,
            )

        ext = sub[sub["extraction_status"].isin(["LLM_EXTRACTED", "RULE_VN_LEXICON"])]
        if not ext.empty:
            weights_map = {"high": 1.0, "medium": 0.6, "low": 0.25}
            w = ext["materiality"].map(weights_map).fillna(0.25).astype(float)
            s = pd.to_numeric(ext["sentiment_score"], errors="coerce").fillna(0.0).astype(float)
            ev_active = False
            if self.event_study_priors and "event_type" in ext.columns:
                ev_alias = {
                    "cash_dividend": "dividend_capital",
                    "stock_dividend": "dividend_capital",
                    "issuance": "dividend_capital",
                    "agm_egm": "governance_management",
                }
                norm_ev = ext["event_type"].astype(str).map(lambda x: x if x in self.event_study_priors else ev_alias.get(x, x))
                ev_raw = norm_ev.map(self.event_study_priors)
                ev_mask = ev_raw.notna()
                if ev_mask.any():
                    ev_scaled = (ev_raw.fillna(0.0).astype(float) / 0.02).clip(-0.35, 0.35)
                    s = np.where(ev_mask, np.clip(0.75 * s + 0.25 * ev_scaled, -1.0, 1.0), s)
                    s = pd.Series(s, index=ext.index, dtype=float)
                    ev_active = True
            score = _clip_unit(float((w * s).sum() / max(float(w.sum()), 1e-9)))
            sent = "POSITIVE" if score > 0.15 else ("NEGATIVE" if score < -0.15 else "NEUTRAL")
            events = [
                f"[{r.get('event_type', 'news')}] {str(r.get('summary_en') or r.get('title') or '')[:100]}"
                for _, r in ext.head(3).iterrows()
            ]
            conf = float(np.clip(0.30 + 0.15 * min(len(ext), 4), 0.25, 0.90))
            ev_tag = " (EventStudy prior active)" if ev_active else ""
            return NewsSentimentSignal(
                ticker=ticker,
                as_of=as_of_str,
                n_articles=n_articles,
                sentiment=sent,
                score=score,
                confidence=conf,
                key_events=events,
                rationale=f"Tổng hợp {len(ext)}/{n_articles} tin PIT có cấu trúc đến {as_of_str} -> {sent} ({score:+.2f}){ev_tag}.",
            )

        # Fallback to deterministic lexicon scoring if rows are still PENDING_LLM_EXTRACTION
        pos_hits = 0
        neg_hits = 0
        events_fb: List[str] = []
        for _, art in sub.iterrows():
            txt = f"{art.get('title', '')} {art.get('lead', '')}".lower()
            pos_hits += sum(1 for kw in POSITIVE_KEYWORDS if kw in txt)
            neg_hits += sum(1 for kw in NEGATIVE_KEYWORDS if kw in txt)
            if len(events_fb) < 3 and art.get("title"):
                events_fb.append(str(art["title"])[:100])
        total_hits = pos_hits + neg_hits
        score_fb = _clip_unit((pos_hits - neg_hits) / max(total_hits, 2))
        sent_fb = "POSITIVE" if score_fb > 0.15 else ("NEGATIVE" if score_fb < -0.15 else "NEUTRAL")
        conf_fb = float(np.clip(0.25 + 0.15 * min(n_articles, 4), 0.2, 0.85))
        return NewsSentimentSignal(
            ticker=ticker,
            as_of=as_of_str,
            n_articles=n_articles,
            sentiment=sent_fb,
            score=score_fb,
            confidence=conf_fb,
            key_events=events_fb,
            rationale=f"Có {n_articles} tin PIT (pending LLM) đến {as_of_str} (pos={pos_hits}, neg={neg_hits}) -> {sent_fb}.",
        )

    @staticmethod
    def _no_news(ticker: str, as_of_str: str) -> NewsSentimentSignal:
        return NewsSentimentSignal(
            ticker=ticker,
            as_of=as_of_str,
            n_articles=0,
            sentiment="NO_NEWS",
            score=0.0,
            confidence=0.0,
            key_events=[],
            rationale=f"Không có tin tức hợp lệ trong cửa sổ quan sát đến {as_of_str}.",
        )


class RegimeAgent:
    """Wraps quantitative VN-Index regime observation into `RegimeSignal`."""

    def evaluate(self, row: pd.Series) -> RegimeSignal:
        obs = build_regime_observation(row)
        return RegimeSignal(
            as_of=obs.as_of,
            regime=obs.regime,  # type: ignore[arg-type]
            score=obs.score,
            max_equity_exposure=obs.max_equity_exposure,
            vni_momentum_20d=obs.vni_momentum_20d,
            vni_volatility_20d_ann=obs.vni_volatility_20d_ann,
            rationale=obs.rationale,
        )


class JudgeAgent:
    """Synthesizes specialist agent outputs + optional ML prior into final `JudgeDecision`."""

    SYSTEM_PROMPT = "Bạn là trưởng ban đầu tư tổng hợp đa tác tử cho cổ phiếu ngân hàng Việt Nam."

    def __init__(self, mode: AgentMode = "rule", llm_client: Optional[LLMClient] = None):
        self.mode = mode
        self.llm_client = llm_client

    def evaluate(
        self,
        technical: TechnicalSignal,
        fundamental: FundamentalSignal,
        news: NewsSentimentSignal,
        regime: RegimeSignal,
        ml_prior_score: Optional[float] = None,
        ml_3c_probs: Optional[Dict[str, float]] = None,
    ) -> JudgeDecision:
        if self.mode == "llm" and self.llm_client is not None:
            prompt = render_prompt(
                "judge_agent.txt",
                ticker=technical.ticker,
                as_of=technical.as_of,
                technical_json=technical.model_dump_json(),
                fundamental_json=fundamental.model_dump_json(),
                news_json=news.model_dump_json(),
                regime_json=regime.model_dump_json(),
                ml_prior_score="N/A" if ml_prior_score is None else f"{ml_prior_score:+.4f}",
            )
            return self.llm_client.generate_structured(
                prompt=prompt,
                response_model=JudgeDecision,
                system_prompt=self.SYSTEM_PROMPT,
            )

        # Validate optional 3-class ensemble probability vector
        p_up: Optional[float] = None
        p_sw: Optional[float] = None
        p_dn: Optional[float] = None
        if isinstance(ml_3c_probs, dict):
            raw_u = ml_3c_probs.get("UP")
            raw_s = ml_3c_probs.get("SIDEWAYS")
            raw_d = ml_3c_probs.get("DOWN")
            try:
                fu = float(raw_u) if raw_u is not None else float("nan")
                fs = float(raw_s) if raw_s is not None else float("nan")
                fd = float(raw_d) if raw_d is not None else float("nan")
            except (TypeError, ValueError):
                fu = fs = fd = float("nan")
            if np.isfinite(fu) and np.isfinite(fs) and np.isfinite(fd) and fu >= 0.0 and fs >= 0.0 and fd >= 0.0:
                psum = fu + fs + fd
                if psum > 1e-9:
                    p_up, p_sw, p_dn = fu / psum, fs / psum, fd / psum

        has_3c = p_up is not None and p_sw is not None and p_dn is not None
        has_ml = has_3c or (ml_prior_score is not None and np.isfinite(ml_prior_score))

        # Confidence-weighted combination across active signals (missing/unverified get weight 0)
        weighted_sum = 0.0
        total_w = 0.0

        w_tech = (0.12 if has_3c else (0.14 if has_ml else 0.55)) * max(technical.confidence, 0.30)
        weighted_sum += w_tech * technical.score
        total_w += w_tech

        if fundamental.pit_status == "VERIFIED_PIT" and fundamental.confidence > 0:
            w_fund = (0.18 if has_3c else 0.22) * fundamental.confidence
            weighted_sum += w_fund * fundamental.score
            total_w += w_fund

        # Unmuted news gate: allow meaningful news & Event Study priors (>= 0.08) to contribute
        if news.sentiment != "NO_NEWS" and news.confidence > 0 and abs(news.score) >= 0.08:
            w_news = 0.10 * news.confidence
            weighted_sum += w_news * news.score
            total_w += w_news

        if has_3c and p_up is not None and p_dn is not None:
            ml_edge = p_up - p_dn
            scaled_ml = float(np.tanh(ml_edge / 0.28))
            w_ml = 0.72
            weighted_sum += w_ml * scaled_ml
            total_w += w_ml
            if ml_prior_score is None or not np.isfinite(ml_prior_score):
                ml_prior_score = float(ml_edge)
        elif has_ml and ml_prior_score is not None:
            # Smooth linear-near-zero mapping of probability-centered ML prior into [-1, 1]
            scaled_ml = float(np.tanh(float(ml_prior_score) / 0.12))
            w_ml = 0.82
            weighted_sum += w_ml * scaled_ml
            total_w += w_ml

        # Keep `target_score` as a pure cross-sectional conviction score; macro exposure is
        # already controlled by `regime.max_equity_exposure` in the portfolio allocator.
        target_score = _clip_unit((weighted_sum / total_w) if total_w > 0 else 0.0)

        risk_flags: List[str] = []
        if fundamental.pit_status != "VERIFIED_PIT":
            risk_flags.append("NO_VERIFIED_FUNDAMENTAL_PIT")
        if regime.regime in {"BEAR_STRESS", "BULL_VOLATILE"}:
            risk_flags.append(f"REGIME_{regime.regime}")
        if news.sentiment == "NEGATIVE":
            risk_flags.append("NEGATIVE_NEWS_SENTIMENT")

        conv_tier: Literal["HIGH", "MEDIUM", "CAUTIOUS"] = "MEDIUM"
        if has_3c and p_up is not None and p_sw is not None and p_dn is not None:
            from src.models.ensemble_3class import classify_conviction_tier

            tier_code, _ = classify_conviction_tier(p_up, p_sw, p_dn, veto_severity="NONE")
            conv_tier = tier_code  # type: ignore[assignment]
            if p_sw >= max(p_up, p_dn) + 0.03 and abs(target_score) < 0.25:
                action = "HOLD"
            elif (target_score >= 0.05 and regime.regime != "BEAR_STRESS") or (
                target_score >= 0.12 and regime.regime == "BEAR_STRESS"
            ):
                action = "BUY"
            elif target_score <= -0.05 or (regime.regime == "BEAR_STRESS" and target_score < -0.01):
                action = "REDUCE"
            else:
                action = "HOLD"
        else:
            if target_score >= 0.08 and regime.regime != "BEAR_STRESS":
                action = "BUY"
            elif target_score >= 0.15 and regime.regime == "BEAR_STRESS":
                action = "BUY"
            elif target_score <= -0.08 or (regime.regime == "BEAR_STRESS" and target_score < 0.0):
                action = "REDUCE"
            else:
                action = "HOLD"

        conviction = float(np.clip(abs(target_score) * 1.25, 0.10, 0.95))
        prob_txt = (
            f", P3C=[U={p_up:.2f}/S={p_sw:.2f}/D={p_dn:.2f}]"
            if (has_3c and p_up is not None and p_sw is not None and p_dn is not None)
            else ""
        )
        rationale = (
            f"Tổng hợp {technical.ticker} ({technical.as_of}): Tech={technical.score:+.2f}, "
            f"Fund={fundamental.score:+.2f} ({fundamental.pit_status}), "
            f"News={news.score:+.2f}, Regime={regime.regime}{prob_txt} -> {action} (score={target_score:+.2f})."
        )
        return JudgeDecision(
            ticker=technical.ticker,
            as_of=technical.as_of,
            action=action,
            conviction=conviction,
            target_score=target_score,
            ml_prior_score=ml_prior_score,
            prob_up=round(p_up, 4) if p_up is not None else None,
            prob_sideways=round(p_sw, 4) if p_sw is not None else None,
            prob_down=round(p_dn, 4) if p_dn is not None else None,
            conviction_tier=conv_tier,
            rationale=rationale,
            risk_flags=risk_flags,
        )
