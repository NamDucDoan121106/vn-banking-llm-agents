"""Point-in-Time structured Vietnamese news & disclosure extraction.

Transforms raw cleaned news articles (`data/research/news_clean.parquet`) into a
leakage-free Point-in-Time structured dataset with conservative HOSE trading-day
`effective_date` mapping and LLM-extracted sentiment/event/materiality signals.
"""

from __future__ import annotations

import bisect
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, field_validator

from src.llm.client import LLMClient
from src.utils.logger import setup_logger

logger = setup_logger("news_extractor")

CW_PATTERN = re.compile(r"chứng\s+quyền|covered\s+warrant|\bcw\b", flags=re.IGNORECASE)

ADMIN_DISCLOSURE_PATTERN = re.compile(
    r"thay\s+đổi\s+địa\s+chỉ|thay\s+đổi\s+địa\s+điểm|chuyển\s+đổi\s+chi\s+nhánh|"
    r"thành\s+lập\s+chi\s+nhánh|chấm\s+dứt\s+hoạt\s+động\s+phòng\s+giao\s+dịch|"
    r"chấm\s+dứt\s+hoạt\s+động\s+pgd|hợp\s+đồng\s+bảo\s+hiểm|kiểm\s+toán|"
    r"báo\s+cáo\s+tình\s+hình\s+quản\s+trị|thay\s+đổi\s+tên\s+gọi\s+chi\s+nhánh|"
    r"đổi\s+tên\s+chi\s+nhánh|thay\s+đổi\s+giấy\s+chứng\s+nhận\s+đăng\s+ký\s+doanh\s+nghiệp",
    flags=re.IGNORECASE,
)

MATERIAL_DISCLOSURE_PATTERN = re.compile(
    r"cbtt|nghị\s+quyết|hđqt|đhđcđ|gdkhq|cổ\s+tức|bctc|báo\s+cáo\s+tài\s+chính|"
    r"tăng\s+vốn|chào\s+bán|phát\s+hành|bổ\s+nhiệm|miễn\s+nhiệm|"
    r"giao\s+dịch\s+cổ\s+phiếu|tỷ\s+lệ\s+an\s+toàn\s+vốn",
    flags=re.IGNORECASE,
)

EXTRACTION_SYSTEM_PROMPT = (
    "You are a Vietnamese financial news and corporate disclosure analyst for HOSE banking stocks. "
    "Extract structured sentiment, event_type, materiality, and a concise factual 1-sentence English summary "
    "strictly from the provided Vietnamese title and excerpt. "
    "Do NOT invent numbers, prices, or facts not present in the text. Output JSON only."
)

MATERIALITY_RANK = {"high": 3, "medium": 2, "low": 1}


class NewsExtractionSchema(BaseModel):
    """Structured representation of a Vietnamese banking news/disclosure item."""

    sentiment: Literal["positive", "neutral", "negative"]
    sentiment_score: float
    event_type: Literal[
        "earnings",
        "dividend_capital",
        "governance_management",
        "credit_macro_policy",
        "risk_legal",
        "market_commentary",
        "routine_admin",
    ]
    materiality: Literal["low", "medium", "high"]
    summary_en: str

    @field_validator("sentiment_score")
    @classmethod
    def _clamp_score(cls, v: float) -> float:
        return float(max(-1.0, min(1.0, float(v))))

    @field_validator("summary_en")
    @classmethod
    def _clean_summary(cls, v: str) -> str:
        cleaned = re.sub(r"\s+", " ", str(v)).strip()
        if len(cleaned) > 220:
            cleaned = cleaned[:217].rstrip() + "..."
        return cleaned or "No summary provided."


class NewsExtractionBatchItem(NewsExtractionSchema):
    """Single extracted article inside a multi-article LLM batch response."""

    article_id: str


class NewsExtractionBatch(BaseModel):
    """Batch container of extracted Vietnamese banking news/disclosure items."""

    items: List[NewsExtractionBatchItem]


def _classify_doc_category(title: str, ticker: str) -> str:
    """Classify non-CW article into DISCLOSURE_ADMIN, DISCLOSURE_MATERIAL, or MARKET_NEWS."""
    t = str(title or "").strip()
    if ADMIN_DISCLOSURE_PATTERN.search(t):
        return "DISCLOSURE_ADMIN"
    if ticker and t.upper().startswith(f"{ticker.upper()}:"):
        return "DISCLOSURE_MATERIAL"
    if MATERIAL_DISCLOSURE_PATTERN.search(t):
        return "DISCLOSURE_MATERIAL"
    return "MARKET_NEWS"


def _map_effective_date(
    pub_ts_vn: pd.Timestamp,
    sorted_trading_days: List[pd.Timestamp],
    trading_day_set: set[pd.Timestamp],
) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """Map Vietnam-local publication timestamp to conservative HOSE effective trading date."""
    pub_date = pub_ts_vn.normalize().tz_localize(None)
    is_midnight = pub_ts_vn.hour == 0 and pub_ts_vn.minute == 0 and pub_ts_vn.second == 0
    is_trading_day = pub_date in trading_day_set
    before_close = pub_ts_vn.hour < 14 or (pub_ts_vn.hour == 14 and pub_ts_vn.minute < 45)

    if is_trading_day and (not is_midnight) and before_close:
        return pub_date, pub_date, "INTRADAY_BEFORE_CLOSE"

    # Find first trading day strictly greater than pub_date
    idx = bisect.bisect_right(sorted_trading_days, pub_date)
    if idx < len(sorted_trading_days):
        next_td = sorted_trading_days[idx]
    else:
        next_td = (pub_date + pd.offsets.BDay(1)).normalize()

    if is_trading_day and is_midnight:
        return pub_date, next_td, "DATE_ONLY_CONSERVATIVE_NEXT_SESSION"
    if is_trading_day:
        return pub_date, next_td, "AFTER_CLOSE_NEXT_SESSION"
    return pub_date, next_td, "NON_TRADING_DAY_NEXT_SESSION"


def prepare_pit_news_table(
    df_news: pd.DataFrame,
    trading_days: Iterable[Any],
) -> pd.DataFrame:
    """Filter CW noise, classify documents, and assign conservative PIT `effective_date`."""
    if df_news is None or df_news.empty:
        return pd.DataFrame()

    sorted_tds = sorted({pd.Timestamp(d).tz_localize(None).normalize() for d in trading_days})
    if not sorted_tds:
        raise ValueError("trading_days must not be empty.")
    td_set = set(sorted_tds)

    df = df_news.copy()
    titles = df["title"].fillna("").astype(str)
    cw_mask = titles.str.contains(CW_PATTERN, regex=True)
    cw_filtered_count = int(cw_mask.sum())
    df = df.loc[~cw_mask].copy()

    df["ticker"] = df["source_symbol"].fillna("").astype(str).str.strip().str.upper()

    pub_dt = pd.to_datetime(df["published_at"], errors="coerce")
    if pub_dt.dt.tz is None:
        pub_dt = pub_dt.dt.tz_localize("Asia/Ho_Chi_Minh")
    else:
        pub_dt = pub_dt.dt.tz_convert("Asia/Ho_Chi_Minh")
    df["published_at"] = pub_dt
    df = df.dropna(subset=["published_at"]).copy()

    pub_dates: List[pd.Timestamp] = []
    eff_dates: List[pd.Timestamp] = []
    timing_rules: List[str] = []
    doc_categories: List[str] = []

    for ts, title, ticker in zip(df["published_at"], df["title"], df["ticker"]):
        p_date, e_date, rule = _map_effective_date(ts, sorted_tds, td_set)
        pub_dates.append(p_date)
        eff_dates.append(e_date)
        timing_rules.append(rule)
        doc_categories.append(_classify_doc_category(title, ticker))

    df["pub_date"] = pd.to_datetime(pub_dates)
    df["effective_date"] = pd.to_datetime(eff_dates)
    df["pit_timing_rule"] = timing_rules
    df["doc_category"] = doc_categories

    # Hard Point-in-Time invariants
    assert (df["effective_date"] >= df["pub_date"]).all(), "PIT violation: effective_date < pub_date"
    non_intraday = df["pit_timing_rule"] != "INTRADAY_BEFORE_CLOSE"
    assert (df.loc[non_intraday, "effective_date"] > df.loc[non_intraday, "pub_date"]).all(), (
        "PIT violation: non-intraday rule must advance effective_date strictly after pub_date"
    )

    df = df.sort_values(["ticker", "effective_date", "published_at"]).reset_index(drop=True)
    df.attrs["cw_filtered_count"] = cw_filtered_count
    return df


def _build_extraction_prompt(row: pd.Series, max_excerpt_chars: int = 500) -> str:
    title = str(row.get("title") or "").strip()
    lead = str(row.get("lead") or "").strip()
    body = str(row.get("body") or "").strip()
    excerpt_src = lead if len(lead) >= 40 else f"{lead} {body}".strip()
    excerpt = re.sub(r"\s+", " ", excerpt_src)[:max_excerpt_chars]
    return (
        f"Ticker: {row.get('ticker', '')}\n"
        f"Document category: {row.get('doc_category', '')}\n"
        f"Title: {title}\n"
        f"Excerpt: {excerpt}"
    )


def _build_batch_extraction_prompt(rows: List[pd.Series]) -> str:
    blocks: List[str] = []
    for idx, row in enumerate(rows, start=1):
        title = str(row.get("title") or "").strip()
        lead = str(row.get("lead") or "").strip()
        body = str(row.get("body") or "").strip()
        excerpt_src = lead if len(lead) >= 40 else f"{lead} {body}".strip()
        excerpt = re.sub(r"\s+", " ", excerpt_src)[:300]
        blocks.append(
            f"[{idx}] article_id={row.get('article_id', '')} | ticker={row.get('ticker', '')} | "
            f"category={row.get('doc_category', '')}\n"
            f"Title: {title}\n"
            f"Excerpt: {excerpt}"
        )
    return (
        f"Extract structured fields for ALL {len(rows)} Vietnamese financial articles below. "
        "Preserve the exact `article_id` for each item in `items`.\n\n" + "\n\n".join(blocks)
    )


def _extract_single_row(row: pd.Series, client: LLMClient) -> tuple[str, float, str, str, str, str]:
    prompt = _build_extraction_prompt(row)
    try:
        parsed = client.generate_structured(
            prompt=prompt,
            response_model=NewsExtractionSchema,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            use_cache=True,
            max_retries=2,
        )
        return (
            parsed.sentiment,
            float(parsed.sentiment_score),
            parsed.event_type,
            parsed.materiality,
            parsed.summary_en,
            "LLM_EXTRACTED",
        )
    except Exception as exc:
        logger.warning(f"LLM extraction error for article_id={row.get('article_id')}: {exc}")
        return (
            "neutral",
            0.0,
            "market_commentary",
            "low",
            str(row.get("title") or "")[:200],
            "LLM_ERROR",
        )


def extract_structured_news(
    df_prepared: pd.DataFrame,
    client: Optional[LLMClient],
    tickers: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    progress_every: int = 10,
    batch_size: int = 1,
    checkpoint_path: Optional[Path] = None,
    checkpoint_every: int = 20,
    skip_article_ids: Optional[set[str]] = None,
    existing_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Extract structured sentiment/event fields for scoped non-admin rows, preserving all rows."""
    df = df_prepared.copy()
    norm_tickers = {t.strip().upper() for t in tickers} if tickers else None
    start_ts = pd.Timestamp(start_date).normalize() if start_date else None
    end_ts = pd.Timestamp(end_date).normalize() if end_date else None
    skip_ids = set(skip_article_ids or ())

    in_scope = pd.Series(True, index=df.index)
    if norm_tickers is not None:
        in_scope &= df["ticker"].isin(norm_tickers)
    if start_ts is not None:
        in_scope &= df["effective_date"] >= start_ts
    if end_ts is not None:
        in_scope &= df["effective_date"] <= end_ts

    df["sentiment"] = None
    df["sentiment_score"] = pd.Series([None] * len(df), index=df.index, dtype="float64")
    df["event_type"] = None
    df["materiality"] = None
    df["summary_en"] = None
    df["extraction_status"] = "PENDING_LLM_EXTRACTION"

    admin_mask = df["doc_category"] == "DISCLOSURE_ADMIN"
    df.loc[admin_mask, "sentiment"] = "neutral"
    df.loc[admin_mask, "sentiment_score"] = 0.0
    df.loc[admin_mask, "event_type"] = "routine_admin"
    df.loc[admin_mask, "materiality"] = "low"
    df.loc[admin_mask, "summary_en"] = df.loc[admin_mask, "title"].fillna("").astype(str).str.slice(0, 200)
    df.loc[admin_mask, "extraction_status"] = "RULE_ROUTINE_ADMIN"

    target_mask = in_scope & (~admin_mask) & (~df["article_id"].isin(skip_ids))
    target_indices = list(df.index[target_mask])
    llm_targets = len(target_indices)
    if llm_targets == 0:
        return df
    if client is None:
        raise ValueError("LLMClient is required to extract in-scope non-admin news items.")

    eff_batch = max(1, int(batch_size))
    llm_done = 0

    def _assign_result(row_idx: Any, res: tuple[str, float, str, str, str, str]) -> None:
        sent, score, evt, mat, summ, status = res
        df.at[row_idx, "sentiment"] = sent
        df.at[row_idx, "sentiment_score"] = score
        df.at[row_idx, "event_type"] = evt
        df.at[row_idx, "materiality"] = mat
        df.at[row_idx, "summary_en"] = summ
        df.at[row_idx, "extraction_status"] = status

    def _flush_checkpoint() -> None:
        if checkpoint_path is None:
            return
        to_save = merge_structured_news(existing_df, df) if existing_df is not None else df
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        to_save.to_parquet(checkpoint_path, index=False)

    if eff_batch == 1:
        for b_idx, row_idx in enumerate(target_indices, start=1):
            _assign_result(row_idx, _extract_single_row(df.loc[row_idx], client))
            llm_done += 1
            if progress_every and (llm_done % progress_every == 0 or llm_done == llm_targets):
                logger.info(f"News LLM extraction progress: {llm_done}/{llm_targets}")
            if checkpoint_path is not None and checkpoint_every > 0 and b_idx % checkpoint_every == 0:
                _flush_checkpoint()
        return df

    chunks = [target_indices[i : i + eff_batch] for i in range(0, llm_targets, eff_batch)]
    for b_idx, chunk_idxs in enumerate(chunks, start=1):
        chunk_rows = [df.loc[r_idx] for r_idx in chunk_idxs]
        batch_prompt = _build_batch_extraction_prompt(chunk_rows)
        by_id: Dict[str, NewsExtractionBatchItem] = {}
        try:
            batch_res = client.generate_structured(
                prompt=batch_prompt,
                response_model=NewsExtractionBatch,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
                use_cache=True,
                max_retries=1,
            )
            by_id = {str(it.article_id).strip(): it for it in batch_res.items}
        except Exception as exc:
            logger.warning(f"Batch {b_idx}/{len(chunks)} failed ({exc}); falling back to single-item extraction.")

        for r_idx in chunk_idxs:
            aid = str(df.at[r_idx, "article_id"]).strip()
            matched = by_id.get(aid)
            if matched is not None:
                _assign_result(
                    r_idx,
                    (
                        matched.sentiment,
                        float(matched.sentiment_score),
                        matched.event_type,
                        matched.materiality,
                        matched.summary_en,
                        "LLM_EXTRACTED",
                    ),
                )
            else:
                _assign_result(r_idx, _extract_single_row(df.loc[r_idx], client))
            llm_done += 1

        if progress_every and (llm_done % progress_every == 0 or llm_done == llm_targets or b_idx % 5 == 0):
            logger.info(f"News LLM extraction progress: {llm_done}/{llm_targets} (batch {b_idx}/{len(chunks)})")
        if checkpoint_path is not None and checkpoint_every > 0 and b_idx % checkpoint_every == 0:
            _flush_checkpoint()

    return df


def merge_structured_news(existing_df: Optional[pd.DataFrame], new_df: pd.DataFrame) -> pd.DataFrame:
    """Merge newly extracted rows into an existing `news_structured_pit.parquet` table additively."""
    if existing_df is None or existing_df.empty:
        return new_df.copy()

    merged = new_df.copy()
    preserve_cols = [
        "sentiment",
        "sentiment_score",
        "event_type",
        "materiality",
        "summary_en",
        "extraction_status",
    ]
    prev_extracted = existing_df[existing_df["extraction_status"] == "LLM_EXTRACTED"].copy()
    if prev_extracted.empty:
        return merged

    prev_map = prev_extracted.drop_duplicates(subset=["article_id"]).set_index("article_id")
    pending_mask = merged["extraction_status"] == "PENDING_LLM_EXTRACTION"
    for idx, row in merged[pending_mask].iterrows():
        aid = row["article_id"]
        if aid in prev_map.index:
            for col in preserve_cols:
                merged.at[idx, col] = prev_map.at[aid, col]
    return merged


def get_pit_news_window(
    df_structured: Optional[pd.DataFrame],
    ticker: str,
    as_of_date: Any,
    lookback_days: int = 7,
    max_items: int = 5,
) -> Dict[str, Any]:
    """Return strictly Point-in-Time news summary & top items within `(as_of - lookback, as_of]`."""
    empty_window: Dict[str, Any] = {
        "news_count": 0,
        "high_materiality_count": 0,
        "mean_sentiment": 0.0,
        "pos_count": 0,
        "neg_count": 0,
        "neu_count": 0,
        "items": [],
    }
    if df_structured is None or df_structured.empty:
        return empty_window

    as_of_ts = pd.Timestamp(as_of_date).tz_localize(None).normalize()
    window_start = as_of_ts - pd.Timedelta(days=lookback_days)
    eff = pd.to_datetime(df_structured["effective_date"]).dt.tz_localize(None).dt.normalize()

    mask = (
        (df_structured["ticker"].astype(str).str.upper() == ticker.strip().upper())
        & (eff <= as_of_ts)
        & (eff > window_start)
        & (df_structured["extraction_status"] == "LLM_EXTRACTED")
    )
    sub = df_structured.loc[mask].copy()
    if sub.empty:
        return empty_window

    sub_eff = pd.to_datetime(sub["effective_date"]).dt.tz_localize(None).dt.normalize()
    assert (sub_eff <= as_of_ts).all(), f"PIT look-ahead violation in get_pit_news_window for {ticker}"

    sub["_mat_rank"] = sub["materiality"].map(MATERIALITY_RANK).fillna(0)
    sub["_eff_dt"] = sub_eff
    sub = sub.sort_values(["_mat_rank", "_eff_dt"], ascending=[False, False])

    items: List[Dict[str, Any]] = []
    for _, r in sub.head(max_items).iterrows():
        items.append(
            {
                "effective_date": r["_eff_dt"].strftime("%Y-%m-%d"),
                "event_type": str(r.get("event_type") or "market_commentary"),
                "sentiment": str(r.get("sentiment") or "neutral"),
                "sentiment_score": round(float(r.get("sentiment_score") or 0.0), 3),
                "materiality": str(r.get("materiality") or "low"),
                "summary_en": str(r.get("summary_en") or ""),
            }
        )

    scores = pd.to_numeric(sub["sentiment_score"], errors="coerce").dropna()
    sent_series = sub["sentiment"].astype(str).str.lower()
    return {
        "news_count": int(len(sub)),
        "high_materiality_count": int((sub["materiality"] == "high").sum()),
        "mean_sentiment": round(float(scores.mean()), 4) if len(scores) > 0 else 0.0,
        "pos_count": int((sent_series == "positive").sum()),
        "neg_count": int((sent_series == "negative").sum()),
        "neu_count": int((sent_series == "neutral").sum()),
        "items": items,
    }
