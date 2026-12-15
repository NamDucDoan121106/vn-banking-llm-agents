"""Unit tests for Point-in-Time news/disclosure extraction (`src/features/news_extractor.py`)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

from src.features.news_extractor import (
    NewsExtractionBatch,
    NewsExtractionBatchItem,
    NewsExtractionSchema,
    extract_structured_news,
    get_pit_news_window,
    merge_structured_news,
    prepare_pit_news_table,
)


def _sample_trading_days():
    return [
        pd.Timestamp("2025-05-08"),
        pd.Timestamp("2025-05-09"),  # Friday
        pd.Timestamp("2025-05-12"),  # Monday
        pd.Timestamp("2025-05-13"),
    ]


def test_cw_filtering_and_doc_category_classification():
    df_raw = pd.DataFrame([
        {
            "article_id": "cw1",
            "source_symbol": "VCB",
            "title": "Thông báo phát hành chứng quyền có bảo đảm CW VCB",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "adm1",
            "source_symbol": "VCB",
            "title": "VCB: Thay đổi địa chỉ trụ sở chi nhánh Hoàn Kiếm",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "mat1",
            "source_symbol": "vcb",
            "title": "VCB: Nghị quyết HĐQT về chia cổ tức bằng cổ phiếu",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "mkt1",
            "source_symbol": "VCB",
            "title": "Lợi nhuận ngân hàng tăng tốc trong quý 1",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
    ])

    prep = prepare_pit_news_table(df_raw, _sample_trading_days())
    assert prep.attrs["cw_filtered_count"] == 1
    assert len(prep) == 3
    cats = dict(zip(prep["article_id"], prep["doc_category"]))
    assert cats["adm1"] == "DISCLOSURE_ADMIN"
    assert cats["mat1"] == "DISCLOSURE_MATERIAL"
    assert cats["mkt1"] == "MARKET_NEWS"
    assert (prep["ticker"] == "VCB").all()


def test_conservative_pit_effective_date_rules():
    df_raw = pd.DataFrame([
        {
            "article_id": "intraday",
            "source_symbol": "VCB",
            "title": "Tin trước giờ đóng cửa",
            "lead": "",
            "body": "",
            "published_at": "2025-05-09 14:15:00+07:00",
        },
        {
            "article_id": "after_close",
            "source_symbol": "VCB",
            "title": "Tin sau giờ đóng cửa",
            "lead": "",
            "body": "",
            "published_at": "2025-05-09 15:10:00+07:00",
        },
        {
            "article_id": "midnight",
            "source_symbol": "VCB",
            "title": "VCB: CBTT không có giờ cụ thể",
            "lead": "",
            "body": "",
            "published_at": "2025-05-09 00:00:00+07:00",
        },
        {
            "article_id": "weekend",
            "source_symbol": "VCB",
            "title": "Tin cuối tuần thứ 7",
            "lead": "",
            "body": "",
            "published_at": "2025-05-10 11:00:00+07:00",
        },
    ])

    prep = prepare_pit_news_table(df_raw, _sample_trading_days()).set_index("article_id")
    assert prep.loc["intraday", "pit_timing_rule"] == "INTRADAY_BEFORE_CLOSE"
    assert prep.loc["intraday", "effective_date"] == pd.Timestamp("2025-05-09")

    assert prep.loc["after_close", "pit_timing_rule"] == "AFTER_CLOSE_NEXT_SESSION"
    assert prep.loc["after_close", "effective_date"] == pd.Timestamp("2025-05-12")

    assert prep.loc["midnight", "pit_timing_rule"] == "DATE_ONLY_CONSERVATIVE_NEXT_SESSION"
    assert prep.loc["midnight", "effective_date"] == pd.Timestamp("2025-05-12")

    assert prep.loc["weekend", "pit_timing_rule"] == "NON_TRADING_DAY_NEXT_SESSION"
    assert prep.loc["weekend", "effective_date"] == pd.Timestamp("2025-05-12")


def test_get_pit_news_window_rejects_future_and_sorts_by_materiality():
    df_struct = pd.DataFrame([
        {
            "article_id": "a_low",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-09"),
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "market_commentary",
            "sentiment": "neutral",
            "sentiment_score": 0.1,
            "materiality": "low",
            "summary_en": "Routine market commentary.",
        },
        {
            "article_id": "a_high",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-08"),
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "earnings",
            "sentiment": "positive",
            "sentiment_score": 0.8,
            "materiality": "high",
            "summary_en": "Record Q1 earnings growth.",
        },
        {
            "article_id": "a_future",
            "ticker": "VCB",
            "effective_date": pd.Timestamp("2025-05-12"),
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "risk_legal",
            "sentiment": "negative",
            "sentiment_score": -0.9,
            "materiality": "high",
            "summary_en": "Future negative headline.",
        },
    ])

    win = get_pit_news_window(df_struct, "VCB", as_of_date="2025-05-09", lookback_days=7, max_items=5)
    assert win["news_count"] == 2
    assert win["high_materiality_count"] == 1
    assert win["neg_count"] == 0
    assert win["items"][0]["summary_en"] == "Record Q1 earnings growth."


def test_extract_and_merge_structured_news_mocked():
    df_raw = pd.DataFrame([
        {
            "article_id": "adm",
            "source_symbol": "VCB",
            "title": "VCB: Thay đổi địa chỉ chi nhánh",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "in_scope",
            "source_symbol": "VCB",
            "title": "VCB công bố lãi kỷ lục",
            "lead": "Lợi nhuận tăng mạnh.",
            "body": "Lợi nhuận quý tăng mạnh.",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "out_scope",
            "source_symbol": "BID",
            "title": "BID thông báo ĐHĐCĐ",
            "lead": "",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
    ])
    prep = prepare_pit_news_table(df_raw, _sample_trading_days())

    mock_client = MagicMock()
    mock_client.generate_structured.return_value = NewsExtractionSchema(
        sentiment="positive",
        sentiment_score=0.85,
        event_type="earnings",
        materiality="high",
        summary_en="VCB announced record quarterly earnings.",
    )

    out = extract_structured_news(
        prep,
        client=mock_client,
        tickers=["VCB"],
        start_date="2025-05-01",
        end_date="2025-05-31",
    ).set_index("article_id")

    assert mock_client.generate_structured.call_count == 1
    assert out.loc["adm", "extraction_status"] == "RULE_ROUTINE_ADMIN"
    assert out.loc["in_scope", "extraction_status"] == "LLM_EXTRACTED"
    assert out.loc["in_scope", "sentiment"] == "positive"
    assert out.loc["out_scope", "extraction_status"] == "PENDING_LLM_EXTRACTION"

    # Simulate an incremental run that marks `in_scope` as pending and extracts `out_scope`
    prev_df = out.reset_index()
    next_run = prep.copy()
    next_run["sentiment"] = None
    next_run["sentiment_score"] = pd.Series([None] * len(next_run), dtype="float64")
    next_run["event_type"] = None
    next_run["materiality"] = None
    next_run["summary_en"] = None
    next_run["extraction_status"] = "PENDING_LLM_EXTRACTION"
    next_run.loc[next_run["article_id"] == "adm", "extraction_status"] = "RULE_ROUTINE_ADMIN"
    next_run.loc[next_run["article_id"] == "out_scope", "extraction_status"] = "LLM_EXTRACTED"
    next_run.loc[next_run["article_id"] == "out_scope", "sentiment"] = "neutral"

    merged = merge_structured_news(prev_df, next_run).set_index("article_id")
    assert merged.loc["in_scope", "extraction_status"] == "LLM_EXTRACTED"
    assert merged.loc["in_scope", "sentiment"] == "positive"
    assert merged.loc["out_scope", "extraction_status"] == "LLM_EXTRACTED"


def test_batched_extraction_with_single_fallback(tmp_path):
    df_raw = pd.DataFrame([
        {
            "article_id": "art1",
            "source_symbol": "VCB",
            "title": "VCB công bố KQKD quý 2",
            "lead": "Lợi nhuận tăng trưởng ổn định.",
            "body": "",
            "published_at": "2025-05-08 10:00:00+07:00",
        },
        {
            "article_id": "art2",
            "source_symbol": "VCB",
            "title": "VCB ký kết hợp tác tín dụng",
            "lead": "Mở rộng cho vay doanh nghiệp.",
            "body": "",
            "published_at": "2025-05-09 10:00:00+07:00",
        },
    ])
    prep = prepare_pit_news_table(df_raw, _sample_trading_days())

    # Batch omits art2, triggering single-item fallback for art2
    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = [
        NewsExtractionBatch(
            items=[
                NewsExtractionBatchItem(
                    article_id="art1",
                    sentiment="positive",
                    sentiment_score=0.7,
                    event_type="earnings",
                    materiality="high",
                    summary_en="VCB posted steady Q2 earnings growth.",
                )
            ]
        ),
        NewsExtractionSchema(
            sentiment="positive",
            sentiment_score=0.5,
            event_type="credit_macro_policy",
            materiality="medium",
            summary_en="VCB signed corporate credit partnership.",
        ),
    ]

    ckpt = tmp_path / "ckpt.parquet"
    out = extract_structured_news(
        prep,
        client=mock_client,
        tickers=["VCB"],
        start_date="2025-05-01",
        end_date="2025-05-31",
        batch_size=2,
        checkpoint_path=ckpt,
        checkpoint_every=1,
    ).set_index("article_id")

    assert mock_client.generate_structured.call_count == 2
    assert out.loc["art1", "extraction_status"] == "LLM_EXTRACTED"
    assert out.loc["art1", "sentiment_score"] == 0.7
    assert out.loc["art2", "extraction_status"] == "LLM_EXTRACTED"
    assert out.loc["art2", "event_type"] == "credit_macro_policy"
    assert ckpt.exists()
