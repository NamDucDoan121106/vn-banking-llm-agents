"""Multi-Agent Orchestrator & Regime-Gated Turnover-Controlled Portfolio Allocator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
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


class MultiAgentOrchestrator:
    """Coordinates Technical, Fundamental (PIT), News, Regime, and Judge agents."""

    def __init__(
        self,
        mode: AgentMode = "rule",
        llm_client: Optional[LLMClient] = None,
        judge_llm_client: Optional[LLMClient] = None,
        max_workers: int = 1,
        batch_day_llm: bool = False,
    ):
        self.mode = mode
        self.max_workers = max(1, int(max_workers))
        self.batch_day_llm = batch_day_llm
        self.llm_client = llm_client
        self.judge_llm_client = judge_llm_client if judge_llm_client is not None else llm_client
        self.technical_agent = TechnicalAgent(mode=mode, llm_client=llm_client)
        self.fundamental_agent = FundamentalAgent(mode=mode, llm_client=llm_client)
        self.news_agent = NewsSentimentAgent(mode=mode, llm_client=llm_client)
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
        if news_df is not None and not news_df.empty and "published_at" in news_df.columns:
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

            judge_dec = self.judge_agent.evaluate(
                technical=tech_sig,
                fundamental=fund_sig,
                news=news_sig,
                regime=regime_sig,
                ml_prior_score=ml_prior,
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
        as_of = pd.to_datetime(sorted_rows[0]["date"]).strftime("%Y-%m-%d")

        # Prepare PIT-safe inputs per ticker
        prep_news_df = (
            self.news_agent._get_prepared_news(news_df)
            if (news_df is not None and not news_df.empty and "published_at" in news_df.columns)
            else None
        )
        cutoff_ts = pd.Timestamp(f"{as_of} 16:00:00", tz="Asia/Ho_Chi_Minh")
        window_start = cutoff_ts - pd.Timedelta(days=self.news_agent.lookback_days)
        day_news_window = (
            prep_news_df[(prep_news_df["_pub_vn"] <= cutoff_ts) & (prep_news_df["_pub_vn"] >= window_start)]
            if prep_news_df is not None
            else pd.DataFrame()
        )

        specialist_payload = []
        fund_map = {}
        prior_map: Dict[str, Optional[float]] = {}
        rule_tech_fallback = TechnicalAgent(mode="rule")
        rule_news_fallback = NewsSentimentAgent(mode="rule")

        for row in sorted_rows:
            t = str(row["ticker"])
            fund_map[t] = self.fundamental_agent.evaluate(t, as_of, fundamental_df=fundamental_df)
            ml_val: Optional[float] = None
            if ml_prior_col and ml_prior_col in row.index and pd.notna(row[ml_prior_col]):
                ml_val = float(row[ml_prior_col])
            prior_map[t] = ml_val

            t_articles: List[str] = []
            if not day_news_window.empty:
                sub = day_news_window
                if "ticker" in sub.columns:
                    sub = sub[sub["ticker"] == t]
                elif "ticker_candidates" in sub.columns:
                    sub = sub[sub["ticker_candidates"].apply(
                        lambda c: t in c if isinstance(c, (list, tuple, set, np.ndarray)) else (str(c) == t)
                    )]
                for _, art in sub.sort_values("_pub_vn", ascending=False).head(5).iterrows():
                    t_articles.append(f"[{art['_pub_vn'].strftime('%Y-%m-%d %H:%M')}] {art.get('title', '')}")

            specialist_payload.append({
                "ticker": t,
                "tech_metrics": {
                    "ret_1d": round(float(row.get("ret_1d", 0.0)), 4),
                    "momentum_5d": round(float(row.get("momentum_5d", 0.0)), 4),
                    "momentum_20d": round(float(row.get("momentum_20d", 0.0)), 4),
                    "close_to_sma_20d": round(float(row.get("close_to_sma_20d", 0.0)), 4),
                    "close_to_sma_50d": round(float(row.get("close_to_sma_50d", 0.0)), 4),
                    "rsi_14": round(float(row.get("rsi_14", 50.0)), 1),
                    "relative_strength_20d": round(float(row.get("relative_strength_20d", 0.0)), 4),
                    "volatility_20d_ann": round(float(row.get("volatility_20d_ann", 0.22)), 3),
                },
                "n_news_articles_7d": len(t_articles),
                "recent_news_pre_16h": t_articles,
            })

        spec_prompt = (
            f"Ngày đóng cửa phiên: {as_of} | Chế độ VN-Index: {regime_sig.regime} "
            f"(VNI mom20={regime_sig.vni_momentum_20d:+.2%}, vol20={regime_sig.vni_volatility_20d_ann:.1%}).\n"
            "Hãy phân tích đồng thời 7 cổ phiếu ngân hàng HOSE dưới đây cho chu kỳ nắm giữ 5 phiên tới (luật T+2.5):\n"
            "- Với `technical_signals` (đủ 7 mã): Tránh mua đuổi mã vừa tăng sốc/quá mua (RSI>70); ưu tiên mã có nền sức mạnh tương đối tốt và nhịp điều chỉnh ngắn hạn hợp lý.\n"
            "- Với `news_signals` (đủ 7 mã): Nếu `n_news_articles_7d == 0`, BẮT BUỘC đặt `sentiment='NO_NEWS'`, `score=0.0`, `confidence=0.0`, `n_articles=0`. Không nhầm tin giảm lãi suất hỗ trợ kinh tế với tin giảm lợi nhuận.\n\n"
            f"Dữ liệu 7 ngân hàng:\n{json.dumps(specialist_payload, ensure_ascii=False, indent=2)}"
        )
        spec_batch = self.llm_client.generate_structured(
            prompt=spec_prompt,
            response_model=DaySpecialistBatch,
            system_prompt="Bạn là Hội đồng Phân tích Chuyên gia Kỹ thuật và Tin tức Ngân hàng Việt Nam.",
        )

        tech_by_t = {s.ticker: s for s in spec_batch.technical_signals}
        news_by_t = {s.ticker: s for s in spec_batch.news_signals}

        judge_items = []
        for row in sorted_rows:
            t = str(row["ticker"])
            if t not in tech_by_t:
                tech_by_t[t] = rule_tech_fallback.evaluate(row)
            if t not in news_by_t or specialist_payload[[x["ticker"] for x in specialist_payload].index(t)]["n_news_articles_7d"] == 0:
                if t not in news_by_t or news_by_t[t].n_articles == 0:
                    news_by_t[t] = NewsSentimentSignal(
                        ticker=t,
                        as_of=as_of,
                        n_articles=0,
                        sentiment="NO_NEWS",
                        score=0.0,
                        confidence=0.0,
                        key_events=[],
                        rationale=f"Không có tin tức trong 7 ngày đến 16:00 {as_of}.",
                    )

            judge_items.append({
                "ticker": t,
                "ml_prior_score": None if prior_map[t] is None else round(float(prior_map[t]), 4),
                "technical_score": round(tech_by_t[t].score, 3),
                "technical_signal": tech_by_t[t].signal,
                "fundamental_pit_status": fund_map[t].pit_status,
                "fundamental_score": round(fund_map[t].score, 3),
                "news_sentiment": news_by_t[t].sentiment,
                "news_score": round(news_by_t[t].score, 3),
            })

        has_any_prior = any(v is not None for v in prior_map.values())
        prior_guide = (
            "Lấy `ml_prior_score` (P(outperform)-0.5, thường trong [-0.15, +0.15]) làm mỏ neo định lượng chính (~75% trọng số; ví dụ +0.04 -> target_score khoảng +0.30, -0.04 -> khoảng -0.30), sau đó điều chỉnh tinh theo Kỹ thuật và Tin tức có độ tin cậy cao."
            if has_any_prior
            else "Dựa trên xếp hạng chéo Tín hiệu Kỹ thuật và Tin tức giữa 7 ngân hàng để phân hóa rõ Top 2 cổ phiếu mạnh nhất (target_score dương rõ) và nhóm yếu (target_score âm)."
        )
        judge_prompt = (
            f"Họp Hội đồng Đầu tư Danh mục ngày {as_of} (sau đóng cửa phiên) cho 7 ngân hàng HOSE.\n"
            f"Chế độ thị trường: {regime_sig.regime} (trần tỷ trọng cổ phiếu đã được khóa tự động ở `max_equity_exposure={regime_sig.max_equity_exposure:.2f}`).\n"
            f"Nguyên tắc ra quyết định: {prior_guide} Không phạt kép chế độ thị trường vào `target_score` để giữ thứ bậc xếp hạng khách quan giữa 7 mã; giữ `ml_prior_score` khớp giá trị đầu vào.\n\n"
            f"Bảng tổng hợp 7 ngân hàng:\n{json.dumps(judge_items, ensure_ascii=False, indent=2)}"
        )
        judge_batch = judge_client.generate_structured(
            prompt=judge_prompt,
            response_model=DayJudgeBatch,
            system_prompt="Bạn là Trưởng ban Đầu tư Danh mục Đa tác tử Ngân hàng Việt Nam.",
        )
        judge_by_t = {d.ticker: d for d in judge_batch.decisions}
        rule_judge_fallback = JudgeAgent(mode="rule")

        snapshots: List[MultiAgentSnapshot] = []
        for row in sorted_rows:
            t = str(row["ticker"])
            j_dec = judge_by_t.get(t)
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
                    technical=tech_by_t[t].model_copy(update={"ticker": t, "as_of": as_of}),
                    fundamental=fund_map[t],
                    news=news_by_t[t].model_copy(update={"ticker": t, "as_of": as_of}),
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
) -> pd.DataFrame:
    """Convert scores + regime exposure caps into low-turnover target weights.

    Hysteresis rule:
    - Currently held tickers stay eligible if their score remains > `hold_threshold`.
    - A new challenger replaces a held ticker only if its score exceeds the held
      ticker's score by at least `switch_margin` (avoids churning on tiny noise).
    - Total equity allocation on each rebalance date is capped by `max_equity_exposure`.
    """
    all_tickers = sorted(decisions_df["ticker"].unique().tolist())
    prev_held: List[str] = []
    rows = []

    for d in rebalance_dates:
        day_df = decisions_df[decisions_df["date"] == d].dropna(subset=[score_col]).copy()
        if day_df.empty:
            for t in all_tickers:
                rows.append({"date": d, "ticker": t, "target_weight": 0.0})
            prev_held = []
            continue

        scores = dict(zip(day_df["ticker"], day_df[score_col].astype(float)))
        budget = float(day_df[exposure_col].iloc[0]) if exposure_col in day_df.columns else 1.0
        budget = float(np.clip(budget, 0.0, 1.0))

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
        for t in all_tickers:
            rows.append({"date": d, "ticker": t, "target_weight": w if t in chosen else 0.0})
        prev_held = list(chosen)

    return pd.DataFrame(rows)
