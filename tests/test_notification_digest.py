"""Tests for Apple-style CafeF Notification Digest, Extension APIs & Mobile Push."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.live.notification_digest import (
    CompactDigestBatch,
    CompactDigestItem,
    MobilePushDispatcher,
    SmartNotificationDigestBuilder,
    _explain_financial_terms,
    _trim_utf8_bytes,
)
from src.llm.client import LLMQuotaExhaustedError
from src.web.advisor_engine import InvestmentAdvisorService
from src.web.server import create_web_server


def _sample_state() -> dict:
    return {
        "as_of": "2026-12-28",
        "regime": {"name": "SIDEWAYS", "adjusted_max_exposure_pct": 60.0, "vni_close": 1310.0},
        "banks": [
            {
                "ticker": "MBB",
                "action": "BUY",
                "judge_score": 0.22,
                "actual_weight_pct": 20.0,
                "target_shares": 4000,
                "close_vnd": 25000.0,
                "ret_1d": 0.015,
                "momentum_5d": -0.04,
                "rsi_14": 36.5,
                "close_to_sma_20d": -0.02,
                "close_to_sma_50d": 0.03,
                "fundamental": {"roe_ttm": 0.195, "profit_growth_yoy": 0.145, "nim_ttm": 0.041},
                "debate_veto": {"bull_conviction": 0.68, "bear_conviction": 0.42, "veto_severity": "NONE", "veto_triggered": False},
            },
            {
                "ticker": "VCB",
                "action": "HOLD",
                "judge_score": 0.02,
                "actual_weight_pct": 0.0,
                "target_shares": 0,
                "close_vnd": 92000.0,
                "ret_1d": -0.005,
                "debate_veto": {"bull_conviction": 0.55, "bear_conviction": 0.60, "veto_severity": "SOFT_HAIRCUT", "veto_triggered": True},
            },
        ],
    }


def _sample_news() -> list[dict]:
    return [
        {
            "ticker": "MBB",
            "title": "MBB lãi trước thuế vượt kế hoạch năm, tăng trưởng tín dụng tích cực",
            "pub_date": "2026-12-28",
            "source_label": "CafeF CBTT",
            "materiality": "high",
            "materiality_vi": "Cao",
            "sentiment": "positive",
            "sentiment_vi": "Tích cực",
            "event_type": "earnings",
            "event_type_vi": "KQKD / Lợi nhuận",
            "extraction_status": "RULE_VN_LEXICON",
            "url": "https://cafef.vn/mbb-lai-vuot-ke-hoach.chn",
        },
        {
            "ticker": "MBB",
            "title": "MBB công bố nghị quyết chia cổ tức bằng cổ phiếu",
            "pub_date": "2026-12-27",
            "source_label": "CafeF RSS",
            "materiality": "medium",
            "materiality_vi": "Trung bình",
            "sentiment": "positive",
            "sentiment_vi": "Tích cực",
            "event_type": "dividend_capital",
            "event_type_vi": "Cổ tức / Tăng vốn",
            "extraction_status": "RULE_VN_LEXICON",
            "url": "https://cafef.vn/mbb-co-tuc.chn",
        },
        {
            "ticker": "MBB",
            "title": "Thông báo giao dịch hành chính routine",
            "pub_date": "2026-12-28",
            "extraction_status": "RULE_ROUTINE_ADMIN",
        },
        {
            "ticker": "VCB",
            "title": "Vietcombank điều chỉnh lãi suất huy động kỳ hạn dài",
            "pub_date": "2026-12-28",
            "source_label": "Vietstock",
            "materiality": "low",
            "materiality_vi": "Thấp",
            "sentiment": "neutral",
            "sentiment_vi": "Trung tính",
            "event_type": "credit_macro_policy",
            "event_type_vi": "Tín dụng / Vĩ mô",
            "extraction_status": "RULE_VN_LEXICON",
            "url": "https://cafef.vn/vcb-lai-suat.chn",
        },
    ]


def test_digest_builder_grouping_rule_and_llm_fallback() -> None:
    builder = SmartNotificationDigestBuilder()
    state = _sample_state()
    news = _sample_news()

    # 1. Deterministic 0-token rule mode excludes RULE_ROUTINE_ADMIN
    d_rule = builder.build_digest(state, news, events_items=[], window_days=3, mode="rule")
    assert d_rule["mode_used"] == "rule"
    assert d_rule["tokens_used"] == 0
    assert d_rule["total_notifications"] == 3
    mbb = next(s for s in d_rule["stacks"] if s["ticker"] == "MBB")
    assert mbb["n_notifications"] == 2
    assert mbb["priority"] == "HIGH"
    assert "Gom 2 tin" in mbb["apple_summary_title"]
    assert "Mua thêm" in mbb["proposal_line"]
    assert "Vùng giá mua:" in mbb["proposal_line"]
    assert "cắt lỗ:" in mbb["proposal_line"]
    assert mbb["price_levels"]["buy_low"] <= mbb["price_levels"]["buy_high"]
    assert mbb["price_levels"]["stop_px"] < mbb["price_levels"]["buy_low"]

    # Deterministic digest_id stability
    d_rule2 = builder.build_digest(state, news, events_items=[], window_days=3, mode="rule")
    assert d_rule["digest_id"] == d_rule2["digest_id"]

    # 2. Hybrid LLM mode with mocked LLMClient
    mock_llm = MagicMock()
    mock_llm.generate_structured.return_value = CompactDigestBatch(
        headline="MBB bứt phá KQKD & cổ tức; VCB trung tính",
        items=[
            CompactDigestItem(
                t="MBB",
                h="Lãi vượt kế hoạch & chia cổ tức",
                s="MBB ghi nhận lợi nhuận tăng trưởng tích cực kèm kế hoạch chia cổ tức.",
                p="Ưu tiên giải ngân thăm dò theo tỷ trọng 20%.",
            )
        ],
    )
    mock_llm.get_usage_summary.return_value = {"est_input_tokens": 220, "est_output_tokens": 90, "est_total_tokens": 310}
    d_llm = builder.build_digest(state, news, events_items=[], window_days=3, mode="auto", llm_client=mock_llm)
    assert d_llm["mode_used"] == "llm"
    assert d_llm["tokens_used"] == 310
    mbb_llm = next(s for s in d_llm["stacks"] if s["ticker"] == "MBB")
    assert "Lãi vượt kế hoạch" in mbb_llm["apple_summary_title"]
    assert "Mua / Tích lũy" in mbb_llm["proposal_line"]

    # 3. Quota exhaustion falls back cleanly to 0-token rule summary
    mock_exhausted = MagicMock()
    mock_exhausted.generate_structured.side_effect = LLMQuotaExhaustedError("quota hit")
    d_fb = builder.build_digest(state, news, events_items=[], window_days=3, mode="llm", llm_client=mock_exhausted)
    assert d_fb["mode_used"] == "rule_fallback"
    assert len(d_fb["stacks"]) == 2


def test_analyze_page_article_detects_bank_names_and_tickers() -> None:
    builder = SmartNotificationDigestBuilder()
    state = _sample_state()
    news = _sample_news()

    r1 = builder.analyze_page_article(
        title="Vietcombank báo lãi tăng nhẹ trong quý IV",
        snippet="Ngân hàng Ngoại thương Việt Nam ghi nhận tăng trưởng tín dụng ổn định.",
        url="https://cafef.vn/vietcombank-q4.chn",
        dashboard_state=state,
        news_items=news,
        mode="rule",
    )
    assert r1["primary_ticker"] == "VCB"
    assert r1["investment_proposal"]["ticker"] == "VCB"
    assert r1["sentiment_hint"] == "positive"

    r2 = builder.analyze_page_article(
        title="MBB lập đỉnh thanh khoản phiên sáng",
        snippet="Khối ngoại mua vào cổ phiếu MBB mạnh.",
        url="https://cafef.vn/mbb.chn",
        dashboard_state=state,
        news_items=news,
        mode="rule",
    )
    assert r2["primary_ticker"] == "MBB"
    assert r2["investment_proposal"]["action"] == "BUY"


def test_mobile_push_dispatcher_masking_delivery_and_dedup(tmp_path: Path) -> None:
    disp = MobilePushDispatcher(config_dir=tmp_path)
    pub = disp.update_config({
        "telegram_bot_token": "123456:ABCDEF_SECRET_TOKEN",
        "telegram_chat_id": "987654321",
        "ntfy_topic": "cafef-test-topic",
        "auto_push_on_sync": True,
    })
    assert pub["telegram_configured"] is True
    assert pub["ntfy_configured"] is True
    assert pub["auto_push_on_sync"] is True
    assert "SECRET_TOKEN" not in json.dumps(pub)
    assert disp.should_auto_push() is True

    builder = SmartNotificationDigestBuilder()
    digest = builder.build_digest(_sample_state(), _sample_news(), window_days=3, mode="rule")

    # Inspect per-ticker cards before pushing
    cards = disp.format_mobile_cards(digest, max_cards=3)
    assert len(cards) == 2
    assert cards[0]["ticker"] == "MBB"
    assert "[MBB]" in cards[0]["title"]
    assert "Mua thêm" in cards[0]["title"]
    assert len(cards[0]["links"]) == 2
    for c in cards:
        assert len(c["body"].encode("utf-8")) <= 3500
        assert "Ý chính tin tức:" in c["body"]
        assert "Đề xuất đầu tư:" in c["body"]
        assert "Link bài viết:" in c["body"]
        assert "**" not in c["body"]
        assert "🔴" not in c["body"]

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    with patch("src.live.notification_digest.requests.post", return_value=mock_resp) as m_post, \
            patch("src.live.notification_digest.time.sleep"):
        res1 = disp.send_digest(digest, force=False)
        assert res1["ok"] is True
        assert res1["skipped"] is False
        assert res1["total_cards"] == 2
        assert res1["channels"]["ntfy"]["ok"] is True
        assert res1["channels"]["ntfy"]["sent_cards"] == 2
        assert res1["channels"]["ntfy"]["total_cards"] == 2
        assert res1["channels"]["telegram"]["ok"] is True
        assert res1["channels"]["telegram"]["sent_cards"] == 2
        assert res1["channels"]["telegram"]["total_cards"] == 2
        assert len(res1["top_links"]) >= 2
        # 2 cards * 2 channels (ntfy + telegram) = 4 POST requests
        assert m_post.call_count == 4

        # Inspect first ntfy call (MBB dedicated rich card via native JSON UTF-8 API)
        ntfy_mbb = m_post.call_args_list[0].kwargs["json"]
        ntfy_body = ntfy_mbb["message"]
        assert ntfy_mbb["topic"] == "cafef-test-topic"
        assert ntfy_mbb["title"].startswith("[MBB]")
        assert ntfy_mbb["click"].startswith("https://cafef.vn/")
        assert ntfy_mbb["actions"][0]["label"] == "Đọc bài 1"
        assert ntfy_mbb["actions"][1]["label"] == "Đọc bài 2"
        assert "Thị trường đang đi ngang tích lũy" in ntfy_body
        assert "phòng thủ" not in ntfy_body.splitlines()[0].lower()
        assert "tấn công" not in ntfy_body.splitlines()[0].lower()
        assert "Tỷ trọng cổ phiếu tối đa nên giữ:" in ntfy_body
        assert "tổng vốn (NAV)" in ntfy_body
        assert "Ý chính tin tức:" in ntfy_body
        assert "Đề xuất đầu tư:" in ntfy_body
        assert "Vùng giá mua:" in ntfy_body
        assert "Lý do:" in ntfy_body
        assert "ROE (lãi/vốn chủ)" in ntfy_body
        assert "RSI14 (sức mạnh giá)" in ntfy_body
        assert len(ntfy_body.encode("utf-8")) <= 3500
        assert "Link bài viết:" in ntfy_body
        assert "**" not in ntfy_body
        assert "🔴" not in ntfy_body
        assert "https://cafef.vn/mbb-lai-vuot-ke-hoach.chn" in ntfy_body
        assert "https://cafef.vn/mbb-co-tuc.chn" in ntfy_body

        # Inspect first Telegram call (MBB card HTML + clickable links + inline URL buttons)
        tg_mbb = m_post.call_args_list[2].kwargs["json"]
        assert tg_mbb.get("parse_mode") == "HTML"
        assert "🔴" not in tg_mbb.get("text", "")
        assert "Ý chính tin tức:" in tg_mbb.get("text", "")
        assert "Đề xuất đầu tư:" in tg_mbb.get("text", "")
        assert "Link bài viết:" in tg_mbb.get("text", "")
        assert '<a href="https://cafef.vn/mbb-lai-vuot-ke-hoach.chn">' in tg_mbb.get("text", "")
        assert '<a href="https://cafef.vn/mbb-co-tuc.chn">' in tg_mbb.get("text", "")
        kb = tg_mbb.get("reply_markup", {}).get("inline_keyboard", [])
        assert len(kb) == 2 and kb[0][0]["url"].startswith("https://cafef.vn/")

        # Duplicate digest_id skipped when force=False
        res2 = disp.send_digest(digest, force=False)
        assert res2["skipped"] is True
        assert res2["reason"] == "duplicate_digest"
        assert m_post.call_count == 4

    # Preview returns clean title, body, cards, and top_links
    pv = disp.preview_digest(digest)
    assert "Bản tin Ngân hàng HOSE" in pv["title"]
    assert "https://cafef.vn/" in pv["body"]
    assert len(pv["cards"]) == 2
    assert all(c["bytes_utf8"] <= 3500 for c in pv["cards"])
    assert len(pv["top_links"]) >= 1

    # Glossary expansion explains acronyms once and is idempotent on repeat calls
    explained = _explain_financial_terms("NIM cải thiện, CBTT nghị quyết HĐQT, HĐQT họp lại, NIM giữ ổn định")
    assert "NIM (biên lãi thuần)" in explained
    assert "CBTT (công bố thông tin)" in explained
    assert "HĐQT (Hội đồng quản trị)" in explained
    assert explained.count("(biên lãi thuần)") == 1
    assert explained.count("(Hội đồng quản trị)") == 1
    explained_twice = _explain_financial_terms(explained)
    assert explained_twice.count("(Hội đồng quản trị)") == 1
    assert explained_twice.count("(biên lãi thuần)") == 1

    # UTF-8 byte guard trims safely under ntfy 4096-byte JSON limit
    huge_vi = "\n".join(f"Dòng {i}: Bản tin cổ phiếu ngân hàng Việt Nam dài." for i in range(150))
    trimmed = _trim_utf8_bytes(huge_vi, max_bytes=3500)
    assert len(trimmed.encode("utf-8")) <= 3500
    assert trimmed.endswith("...")


def test_mobile_cards_include_3class_probs_and_hc_flip_updates_digest_id() -> None:
    builder = SmartNotificationDigestBuilder()
    disp = MobilePushDispatcher()

    st_a = _sample_state()
    for b in st_a["banks"]:
        b["prob_up_pct"] = 56.0
        b["prob_sideways_pct"] = 24.0
        b["prob_down_pct"] = 20.0
        b["conviction_tier"] = "HIGH"
        b["conviction_tier_vi"] = "Độ tin cậy cao"

    news = _sample_news()
    d1 = builder.build_digest(st_a, news, window_days=3, mode="rule")
    cards = disp.format_mobile_cards(d1, max_cards=2)
    assert len(cards) >= 1
    assert "Xác suất 5 phiên: Tăng 56% | Đi ngang 24% | Giảm 20% (Độ tin cậy: Độ tin cậy cao)" in cards[0]["body"]
    assert "🔴" not in cards[0]["body"]

    # High-conviction action flip with identical news must produce a new digest_id
    st_b = _sample_state()
    for b in st_b["banks"]:
        b["prob_up_pct"] = 20.0
        b["prob_sideways_pct"] = 24.0
        b["prob_down_pct"] = 56.0
        b["conviction_tier"] = "HIGH"
        b["conviction_tier_vi"] = "Độ tin cậy cao"
        if b["ticker"] == "MBB":
            b["action"] = "REDUCE"

    d2 = builder.build_digest(st_b, news, window_days=3, mode="rule")
    assert d1["digest_id"] != d2["digest_id"]


def test_extension_manifest_and_api_routes(tmp_path: Path) -> None:
    ext_dir = Path("extension/cafef-apple-digest")
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    for rel in (
        "background.js",
        "popup.html",
        "popup.css",
        "popup.js",
        "content.js",
        "icons/icon16.png",
        "icons/icon48.png",
        "icons/icon128.png",
    ):
        assert (ext_dir / rel).is_file(), f"Missing extension asset: {rel}"

    svc = InvestmentAdvisorService()
    svc.push_dispatcher = MobilePushDispatcher(config_dir=tmp_path)
    httpd = create_web_server(host="127.0.0.1", port=0, service=svc)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        r_opt = requests.options(f"{base}/api/digest", headers={"Origin": "chrome-extension://abcdef"})
        assert r_opt.status_code == 204
        assert r_opt.headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdef"

        r_dig = requests.get(f"{base}/api/digest?days=3&mode=rule")
        assert r_dig.status_code == 200
        d = r_dig.json()
        assert "digest_id" in d and "stacks" in d

        r_an = requests.post(
            f"{base}/api/extension/analyze-page",
            json={"title": "MBB chia cổ tức", "snippet": "MBBank thông qua kế hoạch tăng vốn.", "url": "https://cafef.vn/mbb", "mode": "rule"},
        )
        assert r_an.status_code == 200
        assert r_an.json()["primary_ticker"] == "MBB"

        r_cfg = requests.get(f"{base}/api/push/config")
        assert r_cfg.status_code == 200
        assert "telegram_configured" in r_cfg.json()

        r_pv = requests.get(f"{base}/api/push/preview?days=3&mode=rule")
        assert r_pv.status_code == 200
        pv_data = r_pv.json()
        assert "title" in pv_data and "body" in pv_data and "cards" in pv_data and "top_links" in pv_data
        assert all(c["bytes_utf8"] <= 3500 for c in pv_data["cards"])
        assert "Link bài viết:" in pv_data["body"] or len(pv_data["top_links"]) == 0

        r_send = requests.post(f"{base}/api/push/send", json={"days": 3, "mode": "rule", "force": True})
        assert r_send.status_code == 400
        assert r_send.json()["reason"] == "no_channel_configured"
    finally:
        httpd.shutdown()
        httpd.server_close()
