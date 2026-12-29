"""Multi-Agent Orchestrator & Regime-Gated Turnover-Controlled Portfolio Allocator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.agents.schemas import (
    DayJudgeBatch,
    DaySpecialistBatch,
    MultiAgentSnapshot,
    NewsSentimentSignal,
    RegimeSignal,
    TechnicalSignal,
)
from src.agents.specialists import (
    AgentMode,
    FundamentalAgent,
    JudgeAgent,
    NewsSentimentAgent,
    RegimeAgent,
    TechnicalAgent,
)
from src.llm.client import LLMClient


ANONYMIZATION_MAP: Dict[str, str] = {
    "ACB": "BANK_1",
    "BID": "BANK_2",
    "CTG": "BANK_3",
    "MBB": "BANK_4",
    "TCB": "BANK_5",
    "VCB": "BANK_6",
    "VPB": "BANK_7",
}


class MultiAgentOrchestrator:
    """Coordinates Technical, Fundamental (PIT), News, Regime, and Judge agents."""

    def __init__(
        self,
        mode: AgentMode = "rule",
        llm_client: Optional[LLMClient] = None,
        judge_llm_client: Optional[LLMClient] = None,
        max_workers: int = 1,
        batch_day_llm: bool = False,
        anonymize_tickers: bool = False,
        event_study_priors: Optional[Dict[str, float]] = None,
    ):
        self.mode = mode
        self.max_workers = max(1, int(max_workers))
        self.batch_day_llm = batch_day_llm
        self.anonymize_tickers = anonymize_tickers
        self.llm_client = llm_client
        self.judge_llm_client = judge_llm_client if judge_llm_client is not None else llm_client
        self.technical_agent = TechnicalAgent(mode=mode, llm_client=llm_client)
        self.fundamental_agent = FundamentalAgent(mode=mode, llm_client=llm_client)
        self.news_agent = NewsSentimentAgent(
            mode=mode, llm_client=llm_client, event_study_priors=event_study_priors
        )
        self.regime_agent = RegimeAgent()
        self.judge_agent = JudgeAgent(
            mode=mode,
            llm_client=self.judge_llm_client,
        )

    def evaluate_day(
        self,
        day_panel: pd.DataFrame,
        fundamental_df: Optional[pd.DataFrame] = None,
        news_df: Optional[pd.DataFrame] = None,
        ml_prior_col: Optional[str] = None,
    ) -> List[MultiAgentSnapshot]:
        """Run all specialist agents and the Judge for every ticker on one trading date."""
        if day_panel.empty:
            return []

        enriched = day_panel.copy()
        for col in ("ret_1d", "momentum_5d", "momentum_20d", "close_to_sma_20d", "close_to_sma_50d"):
            if col in enriched.columns and len(enriched) >= 2:
                vals = pd.to_numeric(enriched[col], errors="coerce")
                std_val = float(vals.std(ddof=0))
                enriched[f"_cs_{col}"] = (
                    ((vals - float(vals.mean())) / std_val).clip(-2.5, 2.5).fillna(0.0)
                    if std_val > 1e-12
                    else 0.0
                )

        regime_sig = self.regime_agent.evaluate(enriched.iloc[0])
        enriched["_market_regime"] = regime_sig.regime
        if news_df is not None and not news_df.empty:
            if self.news_agent._is_structured_pit(news_df):
                self.news_agent._get_prepared_structured_news(news_df)
            elif "published_at" in news_df.columns:
                self.news_agent._get_prepared_news(news_df)

        sorted_rows = [row for _, row in enriched.sort_values("ticker").iterrows()]

        if self.mode == "llm" and self.batch_day_llm and self.llm_client is not None:
            return self._evaluate_day_batched_llm(
                sorted_rows=sorted_rows,
                regime_sig=regime_sig,
                fundamental_df=fundamental_df,
                news_df=news_df,
                ml_prior_col=ml_prior_col,
            )

        def _eval_row(row: pd.Series) -> MultiAgentSnapshot:
            ticker = str(row["ticker"])
            as_of = pd.to_datetime(row["date"]).strftime("%Y-%m-%d")

            tech_sig = self.technical_agent.evaluate(row)
            fund_sig = self.fundamental_agent.evaluate(ticker, as_of, fundamental_df=fundamental_df)
            news_sig = self.news_agent.evaluate(ticker, as_of, news_df=news_df)

            ml_prior: Optional[float] = None
            if ml_prior_col and ml_prior_col in row.index and pd.notna(row[ml_prior_col]):
                ml_prior = float(row[ml_prior_col])

            ml_3c_probs: Optional[Dict[str, float]] = None
            if (
                {"prob_up", "prob_sideways", "prob_down"}.issubset(row.index)
                and pd.notna(row["prob_up"])
                and pd.notna(row["prob_sideways"])
                and pd.notna(row["prob_down"])
            ):
                ml_3c_probs = {
                    "UP": float(row["prob_up"]),
                    "SIDEWAYS": float(row["prob_sideways"]),
                    "DOWN": float(row["prob_down"]),
                }

            judge_dec = self.judge_agent.evaluate(
                technical=tech_sig,
                fundamental=fund_sig,
                news=news_sig,
                regime=regime_sig,
                ml_prior_score=ml_prior,
                ml_3c_probs=ml_3c_probs,
            )

            return MultiAgentSnapshot(
                ticker=ticker,
                as_of=as_of,
                pit_checked=True,
                technical=tech_sig,
                fundamental=fund_sig,
                news=news_sig,
                regime=regime_sig,
                judge=judge_dec,
            )

        if self.mode == "llm" and self.max_workers > 1 and len(sorted_rows) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                snapshots = list(pool.map(_eval_row, sorted_rows))
            snapshots.sort(key=lambda s: s.ticker)
            return snapshots

        return [_eval_row(r) for r in sorted_rows]

    def _evaluate_day_batched_llm(
        self,
        sorted_rows: List[pd.Series],
        regime_sig: RegimeSignal,
        fundamental_df: Optional[pd.DataFrame],
        news_df: Optional[pd.DataFrame],
        ml_prior_col: Optional[str],
    ) -> List[MultiAgentSnapshot]:
        """Cross-sectional batched LLM evaluation (2 calls/day instead of 24, enabling direct 7-bank comparison)."""
        assert self.llm_client is not None
        judge_client = self.judge_llm_client or self.llm_client
        as_of_ts = pd.to_datetime(sorted_rows[0]["date"]).normalize()
        as_of = as_of_ts.strftime("%Y-%m-%d")

        # Prepare PIT-safe inputs per ticker (preferring structured PIT news when available)
        is_structured_news = (
            news_df is not None
            and not news_df.empty
            and self.news_agent._is_structured_pit(news_df)
        )
        if is_structured_news and news_df is not None:
            prep_struct = self.news_agent._get_prepared_structured_news(news_df)
            win_start = as_of_ts - pd.Timedelta(days=self.news_agent.lookback_days)
            day_news_window = prep_struct[
                (prep_struct["_eff_date"] <= as_of_ts) & (prep_struct["_eff_date"] > win_start)
            ].copy()
            if not day_news_window.empty:
                if "doc_category" in day_news_window.columns:
                    day_news_window = day_news_window[day_news_window["doc_category"] != "DISCLOSURE_ADMIN"]
                day_news_window = day_news_window[day_news_window["extraction_status"] != "RULE_ROUTINE_ADMIN"]
        elif news_df is not None and not news_df.empty and "published_at" in news_df.columns:
            prep_news_df = self.news_agent._get_prepared_news(news_df)
            cutoff_ts = pd.Timestamp(f"{as_of} 16:00:00", tz="Asia/Ho_Chi_Minh")
            window_start = cutoff_ts - pd.Timedelta(days=self.news_agent.lookback_days)
            day_news_window = prep_news_df[
                (prep_news_df["_pub_vn"] <= cutoff_ts) & (prep_news_df["_pub_vn"] >= window_start)
            ]
        else:
            day_news_window = pd.DataFrame()

        alias_by_ticker: Dict[str, str] = {}
        ticker_by_alias: Dict[str, str] = {}
        for idx_r, row in enumerate(sorted_rows, start=1):
            t_real = str(row["ticker"])
            alias = ANONYMIZATION_MAP.get(t_real, f"BANK_{idx_r}") if self.anonymize_tickers else t_real
            alias_by_ticker[t_real] = alias
            ticker_by_alias[alias] = t_real

        specialist_payload = []
        fund_map = {}
        prior_map: Dict[str, Optional[float]] = {}
        rule_tech_fallback = TechnicalAgent(mode="rule")

        for row in sorted_rows:
            t = str(row["ticker"])
            alias = alias_by_ticker[t]
            fund_map[t] = self.fundamental_agent.evaluate(
                t,
                as_of,
                fundamental_df=fundamental_df,
                ticker_alias=alias,
            )
            ml_val: Optional[float] = None
            if ml_prior_col and ml_prior_col in row.index and pd.notna(row[ml_prior_col]):
                ml_val = float(row[ml_prior_col])
            prior_map[t] = ml_val

            t_articles: List[str] = []
            if not day_news_window.empty:
                sub = day_news_window
                if "ticker" in sub.columns:
                    sub = sub[sub["ticker"].astype(str).str.upper() == t.upper()]
                elif "ticker_candidates" in sub.columns:
                    sub = sub[sub["ticker_candidates"].apply(
                        lambda c: t in c if isinstance(c, (list, tuple, set, np.ndarray)) else (str(c) == t)
                    )]
                if not sub.empty:
                    if is_structured_news:
                        mat_rank = {"high": 3, "medium": 2, "low": 1}
                        sub = sub.copy()
                        sub["_mat_rank"] = sub["materiality"].map(mat_rank).fillna(0)
                        sub = sub.sort_values(["_mat_rank", "_eff_date"], ascending=[False, False]).head(5)
                        for _, art in sub.iterrows():
                            eff_s = art["_eff_date"].strftime("%Y-%m-%d")
                            if art.get("extraction_status") == "LLM_EXTRACTED":
                                sc = float(art.get("sentiment_score") or 0.0)
                                txt = (
                                    f"[{eff_s} | {art.get('materiality', 'low')} | "
                                    f"{art.get('event_type', 'market_commentary')} | "
                                    f"{art.get('sentiment', 'neutral')} {sc:+.2f}] {art.get('summary_en', '')}"
                                )
                            else:
                                txt = f"[{eff_s}] {art.get('title', '')}"
                            if self.anonymize_tickers:
                                txt = re.sub(rf"\b{re.escape(t)}\b", alias, txt, flags=re.IGNORECASE)
                            t_articles.append(txt)
                    else:
                        for _, art in sub.sort_values("_pub_vn", ascending=False).head(5).iterrows():
                            txt = f"[{art['_pub_vn'].strftime('%Y-%m-%d %H:%M')}] {art.get('title', '')}"
                            if self.anonymize_tickers:
                                txt = re.sub(rf"\b{re.escape(t)}\b", alias, txt, flags=re.IGNORECASE)
                            t_articles.append(txt)

            specialist_payload.append({
                "ticker": alias,
                "tech_metrics": {
                    "ret_1d": round(float(row.get("ret_1d", 0.0)), 4),
                    "momentum_5d": round(float(row.get("momentum_5d", 0.0)), 4),
                    "momentum_20d": round(float(row.get("momentum_20d", 0.0)), 4),
                    "close_to_sma_20d": round(float(row.get("close_to_sma_20d", 0.0)), 4),
                    "close_to_sma_50d": round(float(row.get("close_to_sma_50d", 0.0)), 4),
                    "rsi_14": round(float(row.get("rsi_14", 50.0)), 1),
                    "relative_strength_20d": round(float(row.get("relative_strength_20d", 0.0)), 4),
                    "volatility_20d_ann": round(float(row.get("volatility_20d_ann", 0.22)), 3),
                    "cs_ret_1d": round(float(row.get("_cs_ret_1d", 0.0)), 2),
                    "cs_momentum_5d": round(float(row.get("_cs_momentum_5d", 0.0)), 2),
                    "cs_close_to_sma_20d": round(float(row.get("_cs_close_to_sma_20d", 0.0)), 2),
                },
                "n_news_articles_7d": len(t_articles),
                "recent_news_pit": t_articles,
            })

        session_header = (
            f"Phiên tái cân bằng (mã hóa tài sản): chế độ VN-Index={regime_sig.regime} "
            if self.anonymize_tickers
            else f"Ngày đóng cửa phiên: {as_of} | Chế độ VN-Index: {regime_sig.regime} "
        )
        spec_prompt = (
            session_header
            + f"(VNI mom20={regime_sig.vni_momentum_20d:+.2%}, vol20={regime_sig.vni_volatility_20d_ann:.1%}).\n"
            f"Hãy phân tích đồng thời {len(sorted_rows)} cổ phiếu ngân hàng HOSE dưới đây cho chu kỳ nắm giữ 5 phiên tới (luật T+2.5), dùng ĐÚNG chuỗi `ticker` được cung cấp:\n"
            "- Với `technical_signals` (đủ tất cả mã, phân hóa rõ điểm `score` từ âm đến dương quanh 0):\n"
            "  + Thị trường ngân hàng HOSE khung 5 phiên có xu hướng đảo chiều ngắn hạn (mean-reversion): các mã tăng nóng ngắn hạn (`cs_momentum_5d > +0.8` hoặc `cs_ret_1d > +0.8` hoặc `rsi_14 > 68`) chịu rủi ro chốt lời -> cho `score` THẤP/ÂM.\n"
            "  + Các mã điều chỉnh lành mạnh (`cs_momentum_5d < -0.5` hoặc `cs_close_to_sma_20d < -0.5`) nhưng nền trung hạn ổn (`close_to_sma_50d >= -0.04`) có dư địa hồi phục -> cho `score` CAO/DƯƠNG.\n"
            "- Với `news_signals` (đủ tất cả mã): Nếu `n_news_articles_7d == 0`, BẮT BUỘC đặt `sentiment='NO_NEWS'`, `score=0.0`, `confidence=0.0`, `n_articles=0`. Ưu tiên trọng số cho tin `high` materiality; không nhầm tin giảm lãi suất hỗ trợ kinh tế với tin giảm lợi nhuận.\n"
            "- Mọi trường `score` PHẢI nằm trong [-1.0, +1.0] (không chép nguyên giá trị z-score vượt ngoài [-1, 1]). Giữ mỗi `rationale` thật ngắn gọn (tối đa 1 câu <=15 từ) và `key_drivers`/`key_events` tối đa 2 cụm từ ngắn.\n\n"
            f"Dữ liệu cổ phiếu:\n{json.dumps(specialist_payload, ensure_ascii=False, separators=(',', ':'))}"
        )
        spec_batch = self.llm_client.generate_structured(
            prompt=spec_prompt,
            response_model=DaySpecialistBatch,
            system_prompt="Bạn là Hội đồng Phân tích Chuyên gia Kỹ thuật và Tin tức Ngân hàng Việt Nam.",
            max_retries=2,
        )

        raw_tech_by_id = {s.ticker: s for s in spec_batch.technical_signals}
        raw_news_by_id = {s.ticker: s for s in spec_batch.news_signals}

        tech_by_t: Dict[str, TechnicalSignal] = {}
        news_by_t: Dict[str, NewsSentimentSignal] = {}
        articles_count_by_t = {
            ticker_by_alias.get(x["ticker"], x["ticker"]): x["n_news_articles_7d"]
            for x in specialist_payload
        }

        judge_items = []
        for row in sorted_rows:
            t = str(row["ticker"])
            alias = alias_by_ticker[t]
            t_sig = raw_tech_by_id.get(alias) or raw_tech_by_id.get(t)
            if t_sig is None:
                t_sig = rule_tech_fallback.evaluate(row)
            tech_by_t[t] = t_sig.model_copy(update={"ticker": t, "as_of": as_of})

            n_sig = raw_news_by_id.get(alias) or raw_news_by_id.get(t)
            n_art_cnt = articles_count_by_t.get(t, 0)
            if n_sig is None or n_art_cnt == 0 or n_sig.n_articles == 0:
                n_sig = NewsSentimentSignal(
                    ticker=t,
                    as_of=as_of,
                    n_articles=0,
                    sentiment="NO_NEWS",
                    score=0.0,
                    confidence=0.0,
                    key_events=[],
                    rationale=f"Không có tin tức trọng yếu trong 7 ngày đến {as_of}.",
                )
            news_by_t[t] = n_sig.model_copy(update={"ticker": t, "as_of": as_of})

            ml_scaled = None if prior_map[t] is None else round(float(np.tanh(float(prior_map[t]) / 0.12)), 3)
            judge_items.append({
                "ticker": alias,
                "ml_prior_raw": None if prior_map[t] is None else round(float(prior_map[t]), 4),
                "ml_prior_scaled": ml_scaled,
                "technical_score": round(tech_by_t[t].score, 3),
                "technical_signal": tech_by_t[t].signal,
                "fundamental_pit_status": fund_map[t].pit_status,
                "fundamental_score": round(fund_map[t].score, 3),
                "news_sentiment": news_by_t[t].sentiment,
                "news_score": round(news_by_t[t].score, 3),
            })

        has_any_prior = any(v is not None for v in prior_map.values())
        prior_guide = (
            "Lấy `ml_prior_scaled` (đã quy chuẩn về [-1, +1]) làm mỏ neo định lượng chính (~75-80% trọng số), sau đó chỉ điều chỉnh tối đa ±0.20 theo Kỹ thuật, Cơ bản (`VERIFIED_PIT`) và Tin tức trọng yếu. Giữ thứ bậc xếp hạng chéo chuẩn xác theo sức mạnh tương đối giữa các mã!"
            if has_any_prior
            else "Xếp hạng chéo giữa các ngân hàng theo Tín hiệu Kỹ thuật, Cơ bản (`VERIFIED_PIT`) và Tin tức: phân hóa rõ quanh 0 (Top 2-3 mã mạnh nhất đặt `target_score` dương rõ từ +0.15 đến +0.60, nhóm yếu nhất đặt âm từ -0.60 đến -0.15)."
        )
        judge_header = (
            f"Họp Hội đồng Đầu tư Danh mục (mã hóa) cho {len(sorted_rows)} ngân hàng HOSE.\n"
            if self.anonymize_tickers
            else f"Họp Hội đồng Đầu tư Danh mục ngày {as_of} (sau đóng cửa phiên) cho {len(sorted_rows)} ngân hàng HOSE.\n"
        )
        judge_prompt = (
            judge_header
            + f"Chế độ thị trường: {regime_sig.regime} (trần tỷ trọng cổ phiếu đã được khóa tự động ở `max_equity_exposure={regime_sig.max_equity_exposure:.2f}`).\n"
            + f"Nguyên tắc ra quyết định: {prior_guide} Khi `fundamental_pit_status == 'VERIFIED_PIT'`, hãy kết hợp thêm `fundamental_score`; khi `NO_VERIFIED_FUNDAMENTAL`, bỏ qua kênh cơ bản (không phạt điểm). Không dồn toàn bộ `target_score` về âm chỉ vì `regime={regime_sig.regime}`, tuyệt đối không phạt kép chế độ thị trường; dùng ĐÚNG chuỗi `ticker` trong bảng và giữ `ml_prior_score` bằng `ml_prior_raw`. Giữ `rationale` ngắn gọn 1 câu.\n\n"
            + f"Bảng tổng hợp:\n{json.dumps(judge_items, ensure_ascii=False, separators=(',', ':'))}"
        )
        judge_batch = judge_client.generate_structured(
            prompt=judge_prompt,
            response_model=DayJudgeBatch,
            system_prompt="Bạn là Trưởng ban Đầu tư Danh mục Đa tác tử Ngân hàng Việt Nam.",
            max_retries=2,
        )
        raw_judge_by_id = {d.ticker: d for d in judge_batch.decisions}
        rule_judge_fallback = JudgeAgent(mode="rule")

        snapshots: List[MultiAgentSnapshot] = []
        for row in sorted_rows:
            t = str(row["ticker"])
            alias = alias_by_ticker[t]
            j_dec = raw_judge_by_id.get(alias) or raw_judge_by_id.get(t)
            if j_dec is None:
                j_dec = rule_judge_fallback.evaluate(
                    technical=tech_by_t[t],
                    fundamental=fund_map[t],
                    news=news_by_t[t],
                    regime=regime_sig,
                    ml_prior_score=prior_map[t],
                )
            else:
                j_dec = j_dec.model_copy(update={"ticker": t, "as_of": as_of, "ml_prior_score": prior_map[t]})

            snapshots.append(
                MultiAgentSnapshot(
                    ticker=t,
                    as_of=as_of,
                    pit_checked=True,
                    technical=tech_by_t[t],
                    fundamental=fund_map[t],
                    news=news_by_t[t],
                    regime=regime_sig,
                    judge=j_dec,
                )
            )
        return snapshots


def save_snapshots_jsonl(snapshots: List[MultiAgentSnapshot], output_path: Path) -> Path:
    """Persist auditable Multi-Agent decision traces as JSON Lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for snap in snapshots:
            f.write(snap.model_dump_json() + "\n")
    return output_path


def allocate_weights_with_hysteresis(
    decisions_df: pd.DataFrame,
    rebalance_dates: List[pd.Timestamp],
    score_col: str = "score",
    exposure_col: str = "max_equity_exposure",
    top_k: int = 2,
    entry_threshold: float = 0.0,
    hold_threshold: float = -0.02,
    switch_margin: float = 0.05,
    no_trade_band: float = 0.0,
    rebalance_stride: int = 1,
    regime_override_delta: float = 0.15,
) -> pd.DataFrame:
    """Convert scores + regime exposure caps into low-turnover target weights.

    Hysteresis & P0 turnover-control rules:
    - Currently held tickers stay eligible if their score remains > `hold_threshold`.
    - A new challenger replaces a held ticker only if its score exceeds the held
      ticker's score by at least `switch_margin` (avoids churning on tiny noise).
    - Total equity allocation on each rebalance date is capped by `max_equity_exposure`.
    - Optional `rebalance_stride > 1` skips intermediate rebalances unless exposure cap
      changes by `>= regime_override_delta`; optional `no_trade_band` suppresses small
      exposure-only reweights when selected holdings stay identical.
    """
    all_tickers = sorted(decisions_df["ticker"].unique().tolist())
    prev_held: List[str] = []
    prev_weights: Optional[Dict[str, float]] = None
    prev_budget: Optional[float] = None
    eff_stride = max(1, int(rebalance_stride))
    rows = []

    for idx, d in enumerate(rebalance_dates):
        day_df = decisions_df[decisions_df["date"] == d].dropna(subset=[score_col]).copy()
        if day_df.empty:
            for t in all_tickers:
                rows.append({"date": d, "ticker": t, "target_weight": 0.0})
            prev_held = []
            prev_weights = {t: 0.0 for t in all_tickers}
            prev_budget = 0.0
            continue

        scores = dict(zip(day_df["ticker"], day_df[score_col].astype(float)))
        budget = float(day_df[exposure_col].iloc[0]) if exposure_col in day_df.columns else 1.0
        budget = float(np.clip(budget, 0.0, 1.0))

        # Stride skip unless regime exposure shifted meaningfully
        if (
            eff_stride > 1
            and idx % eff_stride != 0
            and prev_weights is not None
            and prev_budget is not None
            and abs(budget - prev_budget) < float(regime_override_delta)
        ):
            for t in all_tickers:
                rows.append({"date": d, "ticker": t, "target_weight": prev_weights.get(t, 0.0)})
            continue

        if budget <= 1e-6:
            chosen: List[str] = []
        else:
            # Keep previously held stocks that still pass the hold floor
            retained = [t for t in prev_held if t in scores and scores[t] > hold_threshold]
            retained.sort(key=lambda t: scores[t], reverse=True)
            chosen = retained[:top_k]

            challengers = [
                t for t, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
                if t not in chosen and sc > entry_threshold
            ]

            # Fill empty slots first
            while len(chosen) < top_k and challengers:
                chosen.append(challengers.pop(0))

            # Replace weakest held stock only if challenger exceeds by `switch_margin`
            while challengers and chosen:
                weakest = min(chosen, key=lambda t: scores[t])
                best_chal = challengers[0]
                if scores[best_chal] >= scores[weakest] + switch_margin:
                    chosen.remove(weakest)
                    chosen.append(best_chal)
                    challengers.pop(0)
                else:
                    break

        w = (budget / len(chosen)) if chosen else 0.0
        new_weights = {t: (w if t in chosen else 0.0) for t in all_tickers}

        # Suppress small exposure drift when holdings are unchanged
        if (
            no_trade_band > 0.0
            and prev_weights is not None
            and set(chosen) == set(prev_held)
        ):
            max_diff = max(abs(new_weights[t] - prev_weights.get(t, 0.0)) for t in all_tickers)
            if max_diff < float(no_trade_band):
                new_weights = dict(prev_weights)
                chosen = list(prev_held)
                budget = prev_budget if prev_budget is not None else budget

        for t in all_tickers:
            rows.append({"date": d, "ticker": t, "target_weight": new_weights[t]})
        prev_held = list(chosen)
        prev_weights = new_weights
        prev_budget = budget

    return pd.DataFrame(rows)
