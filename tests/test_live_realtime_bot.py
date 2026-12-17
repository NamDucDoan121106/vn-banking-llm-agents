"""Offline unit tests for `src/live/data_updater.py` and `src/live/realtime_bot.py`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.live.data_updater import (
    _enrich_pending_news_with_vn_rules,
    _parse_cafef_bctc_payload,
    _parse_cafef_events_payload,
    _parse_rss_xml_items,
    _recompute_bctc_ratios_and_growth,
    sync_live_fundamentals,
    sync_live_news,
    sync_live_ohlcv,
)
from src.live.realtime_bot import run_live_bot_cycle


def _make_base_market(n_days: int = 90) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    rows = []
    vni_series = [1250.0 + 1.5 * i for i in range(n_days)]
    for i, d in enumerate(dates):
        vni = vni_series[i]
        vni_ret = (vni / vni_series[i - 1] - 1.0) if i > 0 else np.nan
        for t, base in (("ACB", 25.0), ("BID", 45.0), ("CTG", 35.0), ("MBB", 22.0), ("TCB", 24.0), ("VCB", 60.0), ("VPB", 20.0)):
            px = base + 0.05 * i
            rows.append({
                "date": d,
                "ticker": t,
                "group": "state_owned" if t in {"VCB", "BID", "CTG"} else "private",
                "Open": px,
                "High": px * 1.01,
                "Low": px * 0.99,
                "Close": px * 1.002,
                "Adj Close": np.nan,
                "Volume": 2_000_000 + i * 1000,
                "VNI_Open": vni * 0.999,
                "VNI_High": vni * 1.005,
                "VNI_Low": vni * 0.995,
                "VNI_Close": vni,
                "VNI_Volume": 400_000_000,
                "VNI_ret": vni_ret,
                "data_source": "KBS",
            })
    return pd.DataFrame(rows)


def test_sync_live_ohlcv_price_scaling_and_isolation(tmp_path: Path):
    base_mkt = _make_base_market(90)
    base_p = tmp_path / "base_market.parquet"
    base_mkt.to_parquet(base_p, index=False)

    next_d = base_mkt["date"].max() + pd.offsets.BDay(1)

    def _mock_fetch(symbol: str, start: str, end: str, is_index: bool) -> Tuple[pd.DataFrame, str]:
        if is_index:
            df = pd.DataFrame([
                {"date": base_mkt["date"].max(), "Open": 1380.0, "High": 1390.0, "Low": 1375.0, "Close": 1385.0, "Volume": 5e8},
                {"date": next_d, "Open": 1390.0, "High": 1400.0, "Low": 1385.0, "Close": 1395.0, "Volume": 5.2e8},
            ])
            return df, "KBS"
        # Return raw VND (e.g. 58,000) to verify auto-scaling / 1000.0 -> 58.0!
        return pd.DataFrame([
            {"date": next_d, "Open": 58000.0, "High": 58500.0, "Low": 57500.0, "Close": 58200.0, "Volume": 3e6},
        ]), "KBS"

    live_dir = tmp_path / "live"
    tech_df, meta = sync_live_ohlcv(
        tickers=("VCB", "ACB"),
        live_dir=live_dir,
        base_market_path=base_p,
        fetch_fn=_mock_fetch,
        as_of_date=next_d.strftime("%Y-%m-%d"),
    )

    assert meta["new_rows_added"] == 2
    assert meta["latest_date"] == next_d.strftime("%Y-%m-%d")
    vcb_latest = tech_df[(tech_df["ticker"] == "VCB") & (tech_df["date"] == next_d)]
    assert abs(float(vcb_latest["Close"].iloc[0]) - 58.2) < 1e-6
    assert (live_dir / "live_technical_features.parquet").is_file()


def test_sync_live_news_dedup_cw_and_admin_filter(tmp_path: Path):
    base_mkt = _make_base_market(20)
    base_news = pd.DataFrame([
        {
            "article_id": "existing_1",
            "url": "https://cafef.vn/old-vcb.chn",
            "source": "cafef_symbol_ajax",
            "source_symbol": "VCB",
            "title": "Vietcombank báo lãi năm trước",
            "lead": "VCB công bố kết quả kinh doanh tích cực.",
            "body": "Nội dung bài cũ đã lưu.",
            "published_at": pd.Timestamp("2025-01-10 09:00:00", tz="Asia/Ho_Chi_Minh"),
            "crawled_at": pd.Timestamp("2025-01-10 09:05:00", tz="Asia/Ho_Chi_Minh"),
            "ticker_candidates": ["VCB"],
            "ticker": "VCB",
            "pub_date": pd.Timestamp("2025-01-10"),
            "effective_date": pd.Timestamp("2025-01-10"),
            "pit_timing_rule": "INTRADAY_BEFORE_CLOSE",
            "doc_category": "NEWS_OR_OTHER",
            "sentiment": "positive",
            "sentiment_score": 0.6,
            "event_type": "earnings",
            "materiality": "high",
            "summary_en": "Existing article.",
            "extraction_status": "LLM_EXTRACTED",
        }
    ])
    base_news_p = tmp_path / "base_news.parquet"
    base_news.to_parquet(base_news_p, index=False)

    new_pub = pd.Timestamp("2025-01-20 10:00:00", tz="Asia/Ho_Chi_Minh")

    def _mock_pages(ticker: str) -> List[Dict[str, Any]]:
        if ticker != "VCB":
            return []
        return [
            # Existing -> skipped
            {
                "article_id": "existing_1",
                "url": "https://cafef.vn/old-vcb.chn",
                "source": "cafef_symbol_ajax",
                "source_symbol": "VCB",
                "title": "Vietcombank báo lãi năm trước",
                "lead": "VCB công bố kết quả kinh doanh tích cực.",
                "body": "",
                "published_at": pd.Timestamp("2025-01-10 09:00:00", tz="Asia/Ho_Chi_Minh"),
                "crawled_at": new_pub,
            },
            # CW noise -> filtered out
            {
                "article_id": "cw_1",
                "url": "https://cafef.vn/cw-vcb.chn",
                "source": "cafef_symbol_ajax",
                "source_symbol": "VCB",
                "title": "Thông báo chứng quyền VCB đáo hạn",
                "lead": "Chứng quyền có bảo đảm CVPB/VCB.",
                "body": "",
                "published_at": new_pub,
                "crawled_at": new_pub,
            },
            # Routine admin -> RULE_ROUTINE_ADMIN (0 tokens)
            {
                "article_id": "admin_1",
                "url": "https://cafef.vn/admin-vcb.chn",
                "source": "cafef_symbol_ajax",
                "source_symbol": "VCB",
                "title": "VCB thay đổi địa điểm phòng giao dịch Quận 1",
                "lead": "Ngân hàng Ngoại thương thay đổi địa chỉ chi nhánh.",
                "body": "",
                "published_at": new_pub,
                "crawled_at": new_pub,
            },
        ]

    news_df, meta = sync_live_news(
        tickers=("VCB",),
        market_df=base_mkt,
        live_dir=tmp_path / "live",
        base_news_path=base_news_p,
        extract_with_llm=False,
        fetch_pages_fn=_mock_pages,
    )
    assert meta["new_unique_rows_added"] == 1
    assert meta["rule_admin_now"] == 1
    assert "cw_1" not in set(news_df["article_id"])
    assert "admin_1" in set(news_df["article_id"])


def test_run_live_bot_cycle_offline_creates_brief_and_dashboard(tmp_path: Path):
    base_mkt = _make_base_market(120)
    base_p = tmp_path / "base_mkt.parquet"
    base_mkt.to_parquet(base_p, index=False)

    live_dir = tmp_path / "live"
    sync_live_ohlcv(
        live_dir=live_dir,
        base_market_path=base_p,
        fetch_fn=lambda *a, **k: (pd.DataFrame(), "NONE"),
        as_of_date=base_mkt["date"].max().strftime("%Y-%m-%d"),
    )

    out_dir = tmp_path / "live_bot"
    res = run_live_bot_cycle(
        mode="online_hedge",
        skip_sync=True,
        live_dir=live_dir,
        out_dir=out_dir,
        memory_path=tmp_path / "missing_mem.json",
    )

    assert res["paths"]["brief"].is_file()
    assert res["paths"]["dashboard"].is_file()
    assert res["paths"]["history"].is_file()
    assert (out_dir / "live_portfolio_state.json").is_file()
    html = res["paths"]["dashboard"].read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' in html
    assert "OnlineHedge BANK_" not in html
    assert len(res["snapshots"]) == 7


def test_sync_live_fundamentals_promotes_cafef_bctc_disclosure(tmp_path: Path):
    base_mkt = _make_base_market(30)
    cal = pd.DatetimeIndex(sorted(base_mkt["date"].unique()))
    live_dir = tmp_path / "live"
    live_dir.mkdir(parents=True, exist_ok=True)

    # Seed live_fundamentals_pit.parquet with an undated 2026-Q3 row (pit_eligible=False)
    seed_df = pd.DataFrame([
        {
            "ticker": "VCB",
            "fiscal_period": "2026-Q3",
            "available_date": pd.NaT,
            "pit_eligible": False,
            "pit_status": "UNVERIFIED",
            "pit_mode": "BLOCKED_UNDATED",
            "roe_ttm": 0.18,
            "nim_ttm": 0.03,
        }
    ])
    seed_df.to_parquet(live_dir / "live_fundamentals_pit.parquet", index=False)

    news_df = pd.DataFrame([
        {
            "ticker": "VCB",
            "title": "VCB: CBTT Báo cáo tài chính hợp nhất quý 3/2026",
            "effective_date": pd.Timestamp("2026-10-30"),
        }
    ])

    updated_df, meta = sync_live_fundamentals(
        tickers=("VCB",),
        market_calendar=cal,
        live_dir=live_dir,
        news_df=news_df,
        fund_fetch_fn=lambda t: {},
    )
    assert "VCB:2026-Q3@2026-10-30" in meta["detected_bctc_disclosures"]
    vcb_row = updated_df[(updated_df["ticker"] == "VCB") & (updated_df["fiscal_period"] == "2026-Q3")]
    assert bool(vcb_row["pit_eligible"].iloc[0]) is True
    assert str(vcb_row["pit_mode"].iloc[0]) == "CAFEF_LIVE_BCTC_DISCLOSURE_OBSERVED"


def test_parse_rss_xml_items_multi_source():
    sample_xml = """<?xml version="1.0" encoding="utf-8"?>
    <rss version="2.0">
      <channel>
        <title>Vietstock Co Phieu</title>
        <item>
          <title>MBB báo lãi quý 3 tăng trưởng mạnh</title>
          <link>https://vietstock.vn/2026/10/mbb-lai-manh.htm</link>
          <description>&lt;p&gt;Ngân hàng Quân đội (MBB) công bố kết quả tích cực.&lt;/p&gt;</description>
          <pubDate>Fri, 16 Oct 2026 09:30:00 +0700</pubDate>
        </item>
      </channel>
    </rss>
    """
    items = _parse_rss_xml_items(sample_xml, source_name="vietstock_rss_cp")
    assert len(items) == 1
    assert items[0]["source"] == "vietstock_rss_cp"
    assert "MBB" in items[0]["title"]
    assert items[0]["published_at"].tzinfo is not None
    assert "<p>" not in items[0]["lead"]


def test_parse_cafef_bctc_and_recompute_yoy():
    inc_entries = []
    bs_entries = []
    for yr in (2023, 2024):
        for q in (1, 2, 3, 4):
            inc_entries.append({
                "Year": yr,
                "Quater": q,
                "Value": [
                    {"Code": "TotalIncome", "Value": 40_000_000_000},
                    {"Code": "TongChiPhi", "Value": 25_000_000_000},
                    {"Code": "TotalProfit", "Value": 10_000_000_000},
                    {"Code": "NetIncome", "Value": 8_000_000_000 if yr == 2023 else 9_600_000_000},
                ],
            })
            bs_entries.append({
                "Year": yr,
                "Quater": q,
                "Value": [
                    {"Code": "TotalAsset", "Value": 2_000_000_000_000},
                    {"Code": "TienChoVay", "Value": 1_200_000_000_000 if yr == 2023 else 1_320_000_000_000},
                    {"Code": "TienGui", "Value": 1_500_000_000_000},
                    {"Code": "VonQui", "Value": 200_000_000_000},
                    {"Code": "DauTuCK", "Value": 150_000_000_000},
                ],
            })

    parsed = _parse_cafef_bctc_payload("VCB", {"Data": {"Value": inc_entries}}, {"Data": {"Value": bs_entries}})
    assert len(parsed) == 8
    assert parsed["total_assets_bil"].iloc[0] == 2_000_000.0
    enriched = _recompute_bctc_ratios_and_growth(parsed)
    q2024 = enriched[enriched["fiscal_period"] == "2024-Q4"].iloc[0]
    assert abs(float(q2024["profit_growth_yoy"]) - 0.20) < 1e-6
    assert abs(float(q2024["credit_growth_yoy"]) - 0.10) < 1e-6
    assert q2024["roe_ttm"] > 0.15


def test_parse_cafef_events_and_vn_news_enrichment():
    payload = {
        "Data": [
            {
                "Time": "/Date(1784739600000)/",
                "type": 1,
                "Text": [
                    "Cổ tức bằng Tiền, tỷ lệ 4.5%",
                    "Cổ tức bằng Cổ phiếu, tỷ lệ 100:17.9636",
                    "Bán ưu đãi, tỷ lệ 10:1",
                ],
            },
        ]
    }
    ev = _parse_cafef_events_payload("BID", payload)
    assert len(ev) == 3
    assert ev[0]["event_type"] == "cash_dividend"
    assert ev[0]["value"] == 4.5
    assert ev[1]["event_type"] == "stock_dividend"
    assert ev[1]["value_text"] == "100:17.9636"
    assert abs(float(ev[1]["value"]) - 17.96) < 0.01
    assert ev[2]["event_type"] == "issuance"
    assert ev[2]["value_text"] == "10:1"

    df_news = pd.DataFrame([
        {
            "title": "NHNN giảm lãi suất điều hành hỗ trợ tăng trưởng tín dụng",
            "lead": "Chính sách tiền tệ nới lỏng giúp ngân hàng mở rộng cho vay.",
            "extraction_status": "PENDING_LLM_EXTRACTION",
            "event_type": "market_commentary",
            "materiality": "low",
            "sentiment": "neutral",
            "sentiment_score": 0.0,
        },
        {
            "title": "VCB công bố KQKD",
            "lead": "Đã trích xuất LLM",
            "extraction_status": "LLM_EXTRACTED",
            "event_type": "earnings",
            "materiality": "high",
            "sentiment": "positive",
            "sentiment_score": 0.7,
        },
    ])
    out_df, cnt = _enrich_pending_news_with_vn_rules(df_news)
    assert cnt == 1
    assert out_df.loc[0, "extraction_status"] == "RULE_VN_LEXICON"
    assert out_df.loc[0, "sentiment"] != "negative"
    assert out_df.loc[1, "extraction_status"] == "LLM_EXTRACTED"
    assert out_df.loc[1, "sentiment_score"] == 0.7

