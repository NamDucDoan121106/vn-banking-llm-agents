"""
Script kiểm tra tính đầy đủ và hợp lệ của các biến môi trường cần thiết mà không để lộ giá trị key.
Phát hiện chính xác giá trị placeholder mẫu (ví dụ `your_gemini_api_key_here`) và kiểm tra kết nối Ollama cục bộ.

Chạy trực tiếp:
    python -m src.utils.check_env
"""

from __future__ import annotations

import os
import sys
import requests
from dotenv import load_dotenv

from src.data.vnstock_adapter import detect_vnstock_runtime, is_placeholder_secret
from src.utils.config import load_config
from src.utils.paths import ROOT_DIR

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _is_ollama_reachable(base_url: str, timeout: float = 1.5) -> bool:
    try:
        res = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return res.status_code == 200
    except Exception:
        return False


def check_environment() -> bool:
    """Kiểm tra biến môi trường từ .env và hệ điều hành.

    Returns:
        bool: True nếu đủ biến bắt buộc hợp lệ, False nếu thiếu hoặc đang để placeholder.
    """
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    load_dotenv()

    vnstock_key = os.getenv("VNSTOCK_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    cfg_provider = "ollama"
    try:
        cfg = load_config()
        cfg_provider = cfg.get("llm", {}).get("provider", "ollama").lower()
    except Exception:
        pass

    all_passed = True

    print("=" * 68)
    print("KIỂM TRA CẤU HÌNH BIẾN MÔI TRƯỜNG DỰ ÁN (VN-LLM-AGENTS)")
    print("=" * 68)

    # 1. VNSTOCK RUNTIME & API KEY
    rt = detect_vnstock_runtime()
    if not is_placeholder_secret(vnstock_key):
        print(f"[✓] VNSTOCK_API_KEY: Đã thiết lập hợp lệ (vnstock={rt.version}, ẩn giá trị)")
    else:
        print("[✗] VNSTOCK_API_KEY: CHƯA THIẾT LẬP hoặc đang dùng giá trị mẫu placeholder!")
        all_passed = False

    if rt.major_generation >= 6 and not rt.available_v6_providers:
        print("[!] CẢNH BÁO VNSTOCK 6: Chưa có khóa nguồn môi giới (SSI/DNSE/FHSC/TCBS) trong .env.")

    # 2. LLM PROVIDERS (kiểm tra khóa thật vs placeholder và trạng thái Ollama)
    real_cloud_llms = []
    placeholder_llms = []
    for label, val in [
        ("Gemini", gemini_key),
        ("OpenAI", openai_key),
        ("Anthropic", anthropic_key),
    ]:
        if val and val.strip():
            if is_placeholder_secret(val):
                placeholder_llms.append(label)
            else:
                real_cloud_llms.append(label)

    ollama_live = _is_ollama_reachable(ollama_url)
    ready_providers = list(real_cloud_llms)
    if ollama_live:
        ready_providers.append(f"Ollama Live ({ollama_url})")

    if ready_providers:
        print(f"[✓] LLM LIVE PROVIDER: Sẵn sàng gọi thực tế [{', '.join(ready_providers)}]")
    else:
        msg_extra = (
            f" (Phát hiện key mẫu chưa thay thế: {', '.join(placeholder_llms)})"
            if placeholder_llms
            else ""
        )
        print(
            f"[i] LLM LIVE PROVIDER: Chưa có API key thật hoặc dịch vụ Ollama tại {ollama_url} chưa bật{msg_extra}. "
            "Hệ thống vẫn chạy đầy đủ chế độ `--mode rule` và ML Baselines; cần điền key thật hoặc bật Ollama khi chạy `--mode llm`."
        )
        if cfg_provider != "ollama" and not real_cloud_llms:
            all_passed = False

    # 3. FIRECRAWL (Tùy chọn)
    if not is_placeholder_secret(firecrawl_key):
        print("[✓] FIRECRAWL_API_KEY: Đã thiết lập hợp lệ (tùy chọn)")
    else:
        print("[i] FIRECRAWL_API_KEY: Chưa thiết lập (không bắt buộc, dùng CafeF AJAX & BeautifulSoup)")

    print("-" * 68)
    if all_passed:
        print("KẾT QUẢ: Môi trường hợp lệ cho pipeline nghiên cứu.")
    else:
        print("KẾT QUẢ: Thiếu khóa bắt buộc. Vui lòng cập nhật file .env!")
    print("=" * 68)

    return all_passed


if __name__ == "__main__":
    passed = check_environment()
    sys.exit(0 if passed else 1)
