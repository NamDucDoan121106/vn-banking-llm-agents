"""Tests for Grounded HOSE Banking AI Investment Advisor Web App (`src/web/`)."""

from __future__ import annotations

import re
import threading
import time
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
        for marker in (
            "IBM+Plex+Sans",
            "sidebarDrawer",
            "mobileBottomNav",
            "tickerQuickRail",
            "chartModeCandle",
            "tab-recommend",
            "tab-digest",
            "tab-news",
            "tab-bctc",
        ):
            assert marker in r_idx.text
        for emoji in ("✨", "📱", "💡"):
            assert emoji not in r_idx.text

        r_tok = requests.get(f"{base}/static/tokens.css", timeout=5)
        assert r_tok.status_code == 200
        assert "--color-background" in r_tok.text
        assert "--font-heading" in r_tok.text
        assert requests.get(f"{base}/static/styles.css", timeout=5).status_code == 200
        assert requests.get(f"{base}/static/app.js", timeout=5).status_code == 200
        assert requests.get(f"{base}/static/../server.py", timeout=5).status_code == 404

        r_health = requests.get(f"{base}/api/health", timeout=5)
        assert r_health.status_code == 200
        h_js = r_health.json()
        assert h_js["status"] == "ok"
        assert "auto_sync" in h_js

        r_fav = requests.get(f"{base}/favicon.ico", timeout=5)
        assert r_fav.status_code == 204

        r_bad_sync = requests.post(f"{base}/api/sync", json={"max_new_news": "not-an-int"}, timeout=5)
        assert r_bad_sync.status_code == 400

        r_rep = requests.get(f"{base}/reports/replay", timeout=5)
        assert r_rep.status_code in (200, 404)
        r_ld = requests.get(f"{base}/reports/live-dashboard", timeout=5)
        assert r_ld.status_code in (200, 404)

        r_state = requests.get(f"{base}/api/state?capital=800000000&risk=growth", timeout=5)
        assert r_state.status_code == 200
        js = r_state.json()
        assert js["capital_vnd"] == 800_000_000
        assert js["risk_profile"] == "growth"
        friendly = js["regime"].get("friendly_vi", "")
        assert friendly
        assert "tấn công" not in friendly.lower()
        assert "phòng thủ" not in friendly.lower()
        assert len(js["banks"]) == 7
        for b in js["banks"]:
            assert isinstance(b.get("price_levels"), dict) and b["price_levels"].get("close_vnd")
            assert "Lý do:" in (b.get("proposal_summary") or "")

        assert requests.get(f"{base}/api/ticker/VCB?days=30", timeout=5).status_code == 200
        assert requests.get(f"{base}/api/ticker/UNKNOWN", timeout=5).status_code == 404
        assert requests.get(f"{base}/api/news?ticker=TCB&limit=5", timeout=5).status_code == 200
        r_ev = requests.get(f"{base}/api/events?ticker=VCB&limit=5", timeout=5)
        assert r_ev.status_code == 200
        assert "items" in r_ev.json()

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


def test_vietnamese_rationale_consistency_and_rsi_formatting(advisor_service: InvestmentAdvisorService) -> None:
    st = advisor_service.get_dashboard_state()
    for b in st["banks"]:
        rat = b["rationale"]
        if b["action"] == "REDUCE":
            assert "phòng thủ" in rat.lower() or "giảm tỷ trọng" in rat.lower()
            assert "deep pullback entry" not in rat.lower()
        elif b["action"] == "BUY":
            assert "giải ngân" in rat.lower()

    r_mbb = advisor_service.chat("Phân tích MBB", use_llm=False)
    m = re.search(r"RSI14:\s*`([0-9.]+)`", r_mbb["reply"])
    assert m is not None
    assert len(m.group(1).split(".")[1]) == 1


def test_auto_sync_scheduler_lifecycle(advisor_service: InvestmentAdvisorService) -> None:
    calls: list[dict] = []
    orig_sync = advisor_service.sync_from_internet

    def _fake_sync(**kwargs):
        calls.append(kwargs)
        return 200, {"status": "ok", "message": "mocked sync"}

    advisor_service.sync_from_internet = _fake_sync  # type: ignore[method-assign]
    try:
        advisor_service.start_auto_sync(interval_minutes=1, initial_delay_seconds=0.05, stale_after_seconds=0)
        deadline = time.time() + 2.0
        while not calls and time.time() < deadline:
            time.sleep(0.05)
        assert len(calls) >= 1
        status = advisor_service.get_auto_sync_status()
        assert status["enabled"] is True
        assert status["last_status"] == "ok"
    finally:
        advisor_service.stop_auto_sync()
        advisor_service.sync_from_internet = orig_sync  # type: ignore[method-assign]
        assert advisor_service.get_auto_sync_status()["enabled"] is False


def test_corporate_events_chat_query(advisor_service: InvestmentAdvisorService) -> None:
    r_div = advisor_service.chat("Lịch chia cổ tức gần nhất?", use_llm=False)
    assert r_div["mode"] == "offline"
    assert len(r_div["reply"]) > 15

    r_vcb = advisor_service.chat("Cổ tức VCB", use_llm=False)
    assert r_vcb["mode"] == "offline"
    assert "VCB" in r_vcb["reply"]
    assert ("Cổ tức" in r_vcb["reply"] or "sự kiện" in r_vcb["reply"])
    assert "Đề xuất cho vốn" not in r_vcb["reply"]


def test_ollama_tunnel_route_and_veto_alignment(advisor_service: InvestmentAdvisorService) -> None:
    from unittest.mock import patch
    from src.web.advisor_engine import _resolve_llm_route

    prov, model, url = _resolve_llm_route("gemini", "gemini-3.1-flash-lite", "https://abc.trycloudflare.com/")
    assert prov == "ollama"
    assert url == "https://abc.trycloudflare.com"

    prov2, model2, url2 = _resolve_llm_route("ollama", "", "http://127.0.0.1:11434/")
    assert prov2 == "ollama"
    assert model2 == "qwen2.5:14b"
    assert url2 == "http://127.0.0.1:11434"

    st = advisor_service.get_dashboard_state(capital_vnd=500_000_000, risk_profile="balanced")
    for b in st["banks"]:
        dv = b.get("debate_veto") or {}
        if dv.get("veto_triggered") and dv.get("veto_severity") == "HARD_VETO":
            assert b["action"] != "BUY"
            assert b["actual_weight_pct"] == pytest.approx(0.0)
        if dv.get("veto_triggered") and dv.get("veto_severity") == "SOFT_HAIRCUT":
            assert float(dv.get("exposure_multiplier", 1.0)) <= 1.0

    with patch("src.web.advisor_engine.LLMClient") as m_cls:
        inst = MagicMock()
        inst.model_name = "qwen2.5:14b"
        inst.generate.return_value = "Phân tích qua Ollama tunnel."
        inst.get_usage_summary.return_value = {"est_total_tokens": 120, "est_input_tokens": 90, "est_output_tokens": 30}
        m_cls.return_value = inst
        res = advisor_service.chat(
            "Tóm tắt VCB",
            use_llm=True,
            provider="ollama",
            model="qwen2.5:14b",
            ollama_url="https://demo.trycloudflare.com/",
        )
        assert res["mode"] == "llm"
        assert m_cls.call_args.kwargs["provider"] == "ollama"
        assert m_cls.call_args.kwargs["model_name"] == "qwen2.5:14b"
        assert m_cls.call_args.kwargs["base_url"] == "https://demo.trycloudflare.com"


def test_docker_files_and_colab_import_endpoints(advisor_service: InvestmentAdvisorService) -> None:
    import io
    import json
    import zipfile

    for p in ("Dockerfile", "docker-compose.yml", ".dockerignore", ".env.example"):
        assert Path(p).is_file(), f"Missing {p}"

    nb = json.loads(Path("notebooks/01_live_llm_colab_t4.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5

    # Reject path traversal and sensitive push config inside zip
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.txt", "boom")
    with pytest.raises(ValueError, match="không an toàn"):
        advisor_service.import_colab_output_zip(bad_buf.getvalue())

    sec_buf = io.BytesIO()
    with zipfile.ZipFile(sec_buf, "w") as zf:
        zf.writestr("data/live/mobile_push_config.json", "{}")
    with pytest.raises(ValueError, match="nhạy cảm"):
        advisor_service.import_colab_output_zip(sec_buf.getvalue())

    # Valid whitelisted output import + /api/health llm_defaults + /api/reload
    marker_rel = "outputs/quality/_colab_import_smoke_test.txt"
    marker_path = Path(marker_rel)
    ok_buf = io.BytesIO()
    with zipfile.ZipFile(ok_buf, "w") as zf:
        zf.writestr(marker_rel, "colab_ok")

    httpd = create_web_server(host="127.0.0.1", port=0, service=advisor_service)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        r_h = requests.get(f"{base}/api/health", timeout=5)
        assert r_h.status_code == 200
        assert "llm_defaults" in r_h.json()

        r_rel = requests.post(f"{base}/api/reload", json={}, timeout=60)
        assert r_rel.status_code == 200
        assert r_rel.json()["ok"] is True

        r_imp = requests.post(
            f"{base}/api/colab/import-output",
            data=ok_buf.getvalue(),
            headers={"Content-Type": "application/zip"},
            timeout=60,
        )
        assert r_imp.status_code == 200
        js = r_imp.json()
        assert js["ok"] is True
        assert js["extracted_count"] == 1
        assert marker_path.read_text(encoding="utf-8") == "colab_ok"
    finally:
        httpd.shutdown()
        httpd.server_close()
        if marker_path.exists():
            marker_path.unlink()


def test_web_advisor_exposes_3class_probs_conviction_and_model_eval(
    advisor_service: InvestmentAdvisorService,
) -> None:
    httpd = create_web_server(host="127.0.0.1", port=0, service=advisor_service)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        r_st = requests.get(f"{base}/api/state", timeout=10)
        assert r_st.status_code == 200
        st = r_st.json()
        assert "model_eval" in st
        assert st["model_eval"].get("schema_version") == 2
        assert len(st["banks"]) == 7
        for b in st["banks"]:
            p_sum = float(b["prob_up_pct"]) + float(b["prob_sideways_pct"]) + float(b["prob_down_pct"])
            assert 99.0 <= p_sum <= 101.0, f"{b['ticker']} probs sum={p_sum}"
            assert b["conviction_tier"] in {"HIGH", "MEDIUM", "CAUTIOUS"}
            assert isinstance(b["conviction_tier_vi"], str) and b["conviction_tier_vi"]
            assert "ml_ensemble_3c" in b

        r_ev = requests.get(f"{base}/api/model-eval", timeout=10)
        assert r_ev.status_code == 200
        ev = r_ev.json()
        assert ev.get("schema_version") == 2
        assert "rolling_live" in ev
        assert "oos_benchmark" in ev
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_web_advisor_blocks_contradictory_buy_and_high_conviction_in_bear_stress(
    advisor_service: InvestmentAdvisorService,
) -> None:
    st = advisor_service.get_dashboard_state()
    for b in st["banks"]:
        if b["action"] == "BUY" and float(b["prob_down_pct"]) > float(b["prob_up_pct"]) + 5.0:
            assert b["conviction_tier"] == "CAUTIOUS", f"{b['ticker']} BUY vs prob_down={b['prob_down_pct']}"
        if (
            st["regime"]["name"] == "BEAR_STRESS"
            and (b.get("debate_veto") or {}).get("final_action") == "REDUCE"
            and float(b["prob_down_pct"]) >= 55.0
        ):
            assert b["action"] != "BUY", f"{b['ticker']} should not BUY into BEAR_STRESS prob_down>=55%"
            assert b["actual_weight_pct"] == pytest.approx(0.0)
        if b["action"] == "HOLD":
            assert b["conviction_tier"] != "HIGH", f"{b['ticker']} HOLD should not be HIGH conviction"


def test_web_server_serves_archify_report_routes(
    advisor_service: InvestmentAdvisorService,
) -> None:
    from src.utils.paths import OUTPUTS_DIR

    archify_dir = OUTPUTS_DIR / "archify"
    wf_file = archify_dir / "workflow_overview.html"
    arch_file = archify_dir / "architecture_overview.html"

    httpd = create_web_server(host="127.0.0.1", port=0, service=advisor_service)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        for route, target in (
            ("/reports/workflow", wf_file),
            ("/reports/architecture", arch_file),
        ):
            r = requests.get(f"{base}{route}", timeout=5)
            if target.is_file():
                assert r.status_code == 200
                assert "text/html" in r.headers.get("Content-Type", "")
            else:
                assert r.status_code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
