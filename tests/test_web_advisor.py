"""Tests for Grounded HOSE Banking AI Investment Advisor Web App (`src/web/`)."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from src.llm.client import LLMQuotaExhaustedError
from src.utils.paths import RESEARCH_DATA_DIR
from src.web.advisor_engine import InvestmentAdvisorService
from src.web.server import create_web_server


@pytest.fixture(scope="module")
def advisor_service() -> InvestmentAdvisorService:
    """Use live/research parquet data without hitting any external network."""
    return InvestmentAdvisorService()


def test_dashboard_state_risk_profiles_and_lot100(advisor_service: InvestmentAdvisorService) -> None:
    s_cons = advisor_service.get_dashboard_state(capital_vnd=500_000_000, risk_profile="conservative")
    s_bal = advisor_service.get_dashboard_state(capital_vnd=500_000_000, risk_profile="balanced")
    s_grow = advisor_service.get_dashboard_state(capital_vnd=500_000_000, risk_profile="growth")

    assert len(s_bal["banks"]) == 7
    assert s_cons["regime"]["adjusted_max_exposure_pct"] <= s_bal["regime"]["adjusted_max_exposure_pct"]
    assert s_bal["regime"]["adjusted_max_exposure_pct"] <= s_grow["regime"]["adjusted_max_exposure_pct"]
    assert s_bal["allocation_summary"]["invested_vnd"] + s_bal["allocation_summary"]["cash_reserve_vnd"] == pytest.approx(500_000_000, abs=10.0)

    for b in s_bal["banks"]:
        assert b["target_shares"] % 100 == 0
        assert b["close_vnd"] > 1000


def test_ticker_detail_and_news_filtering(advisor_service: InvestmentAdvisorService) -> None:
    detail = advisor_service.get_ticker_detail("MBB", days=60)
    assert detail is not None
    assert detail["ticker"] == "MBB"
    assert len(detail["series"]) == 60
    assert detail["series"][0]["close"] > 1000

    assert advisor_service.get_ticker_detail("INVALID_CODE") is None

    news_mbb = advisor_service.get_news_feed(ticker="MBB", limit=10)
    assert all(item["ticker"] == "MBB" for item in news_mbb["items"])
    assert all(item["extraction_status"] != "RULE_ROUTINE_ADMIN" for item in news_mbb["items"])


def test_chat_offline_llm_and_quota_fallback(advisor_service: InvestmentAdvisorService) -> None:
    # 1. Offline 0-token ticker & portfolio queries
    r1 = advisor_service.chat("Phân tích MBB giúp tôi", use_llm=False, capital_vnd=600_000_000)
    assert r1["mode"] == "offline"
    assert r1["tokens"] == 0
    assert "MBB" in r1["reply"]
    assert len(r1["citations"]) > 0

    r2 = advisor_service.chat("Tin tức CafeF mới nhất", use_llm=False)
    assert r2["mode"] == "offline"
    assert "CafeF" in r2["reply"] or len(r2["reply"]) > 20

    # 2. Grounded mocked LLM client
    mock_llm = MagicMock()
    mock_llm.model_name = "gemini-3.1-flash-lite"
    mock_llm.generate.return_value = "Khuyến nghị tham khảo: ưu tiên MBB tỷ trọng kiểm soát theo Regime."
    mock_llm.get_usage_summary.return_value = {"est_total_tokens": 350, "est_input_tokens": 300, "est_output_tokens": 50}
    r_llm = advisor_service.chat("Nên phân bổ vốn sao?", use_llm=True, llm_client=mock_llm)
    assert r_llm["mode"] == "llm"
    assert r_llm["fallback_used"] is False
    assert r_llm["tokens"] == 350
    assert "MBB" in mock_llm.generate.call_args.kwargs["prompt"]

    # 3. Quota exhaustion triggers clean 0-token fallback instead of 500 error
    mock_exhausted = MagicMock()
    mock_exhausted.generate.side_effect = LLMQuotaExhaustedError("daily quota exhausted")
    r_fb = advisor_service.chat("So sánh BCTC ROE NIM", use_llm=True, llm_client=mock_exhausted)
    assert r_fb["mode"] == "offline_fallback"
    assert r_fb["fallback_used"] is True
    assert "ROE" in r_fb["reply"]


def test_web_server_routes_and_security(advisor_service: InvestmentAdvisorService) -> None:
    httpd = create_web_server(host="127.0.0.1", port=0, service=advisor_service)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        r_idx = requests.get(f"{base}/", timeout=5)
        assert r_idx.status_code == 200
        assert "HOSE Banking AI Advisor" in r_idx.text

        assert requests.get(f"{base}/static/styles.css", timeout=5).status_code == 200
        assert requests.get(f"{base}/static/app.js", timeout=5).status_code == 200
        assert requests.get(f"{base}/static/../server.py", timeout=5).status_code == 404

        r_health = requests.get(f"{base}/api/health", timeout=5)
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_state = requests.get(f"{base}/api/state?capital=800000000&risk=growth", timeout=5)
        assert r_state.status_code == 200
        js = r_state.json()
        assert js["capital_vnd"] == 800_000_000
        assert js["risk_profile"] == "growth"

        assert requests.get(f"{base}/api/ticker/VCB?days=30", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/ticker/UNKNOWN", timeout=5).status_code == 404
        assert requests.get(f"{base}/api/news?ticker=TCB&limit=5", timeout=5).status_code == 200

        r_bad = requests.post(f"{base}/api/chat", json={"message": "   "}, timeout=5)
        assert r_bad.status_code == 400

        r_chat = requests.post(
            f"{base}/api/chat",
            json={"message": "Phân tích danh mục hiện tại", "use_llm": False, "capital": 500_000_000},
            timeout=5,
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["mode"] == "offline"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_advisor_fallback_to_research_when_live_dir_empty(tmp_path: Path) -> None:
    if not (RESEARCH_DATA_DIR / "technical_features_v1_1.parquet").is_file():
        pytest.skip("Frozen research parquet not present")
    svc = InvestmentAdvisorService(live_data_dir=tmp_path / "empty_live")
    assert svc.data_source_mode == "research_fallback"
    st = svc.get_dashboard_state()
    assert len(st["banks"]) == 7
