"""
Module gọi Large Language Model (LLM) hỗ trợ mô hình cục bộ (Local Ollama / vLLM)
và các nhà cung cấp đám mây (Gemini, Anthropic, OpenAI).

Tuân thủ nguyên tắc:
1. temperature = 0 (tính tiền định, lặp lại).
2. Disk Caching: Lưu kết quả dựa trên SHA-256(model + prompt + system_prompt + params).
3. Hỗ trợ Structured JSON Output.
4. Tự động tương thích chuẩn OpenAI API của Ollama (http://localhost:11434/v1).
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Type, TypeVar, Union

import requests
from dotenv import load_dotenv
from pydantic import BaseModel

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.paths import ROOT_DIR

TModel = TypeVar("TModel", bound=BaseModel)

logger = setup_logger("llm_client")


class LLMClient:
    """Client giao tiếp thống nhất với các LLM (Local Ollama, Gemini, OpenAI, Claude)."""

    def __init__(
        self,
        provider: str = "ollama",
        model_name: str = "qwen2.5:3b",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        temperature: float = 0.0,
    ):
        load_dotenv()
        self.provider = provider.lower()
        self.model_name = model_name
        self.temperature = temperature

        # URL mặc định cho Local Ollama
        if self.provider == "ollama":
            self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            self.api_key = api_key or "ollama"
        elif self.provider == "gemini":
            self.base_url = "https://generativelanguage.googleapis.com"
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        elif self.provider == "openai":
            self.base_url = base_url or "https://api.openai.com/v1"
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        elif self.provider == "anthropic":
            self.base_url = base_url or "https://api.anthropic.com/v1"
            self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        else:
            self.base_url = base_url
            self.api_key = api_key

        # Thư mục cache đĩa
        if cache_dir is None:
            self.cache_dir = ROOT_DIR / ".cache" / "llm"
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _generate_cache_key(self, prompt: str, system_prompt: str, json_mode: bool) -> str:
        """Tạo khóa băm cache đĩa duy nhất."""
        payload = f"{self.provider}_{self.model_name}_{self.temperature}_{json_mode}_{system_prompt}_{prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def generate(
        self,
        prompt: str,
        system_prompt: str = "Bạn là trợ lý phân tích tài chính chuyên nghiệp.",
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> str:
        """Gửi prompt tới LLM và trả về phản hồi văn bản hoặc JSON.

        Args:
            prompt: Nội dung yêu cầu.
            system_prompt: Lời nhắc hệ thống định hình vai trò tác tử.
            json_mode: Ép mô hình trả về định dạng JSON hợp lệ.
            use_cache: Bật lưu bộ nhớ đệm trên đĩa.

        Returns:
            str: Nội dung phản hồi từ mô hình.
        """
        cache_key = self._generate_cache_key(prompt, system_prompt, json_mode)
        cache_file = self.cache_dir / f"{cache_key}.json"

        # 1. Đọc từ cache đĩa nếu đã có
        if use_cache and cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                    logger.debug(f"Đọc phản hồi từ cache đĩa: {cache_key[:8]}...")
                    return cached_data["response"]
            except Exception:
                pass

        # 2. Gọi mô hình theo từng Provider
        if self.provider == "ollama":
            response_text = self._call_ollama(prompt, system_prompt, json_mode)
        elif self.provider == "gemini":
            response_text = self._call_gemini(prompt, system_prompt, json_mode)
        elif self.provider == "openai":
            response_text = self._call_openai(prompt, system_prompt, json_mode)
        elif self.provider == "anthropic":
            response_text = self._call_anthropic(prompt, system_prompt, json_mode)
        else:
            raise NotImplementedError(f"Chưa hỗ trợ provider: {self.provider}")

        # 3. Lưu vào cache đĩa
        if use_cache:
            try:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "provider": self.provider,
                        "model": self.model_name,
                        "prompt": prompt,
                        "system_prompt": system_prompt,
                        "response": response_text
                    }, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.warning(f"Không thể ghi cache LLM ({e})")

        return response_text

    def _call_ollama(self, prompt: str, system_prompt: str, json_mode: bool) -> str:
        """Gọi Ollama qua endpoint REST API /api/chat hoặc /api/generate."""
        endpoint = f"{self.base_url.rstrip('/')}/api/chat"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            }
        }
        if json_mode:
            payload["format"] = "json"

        try:
            res = requests.post(endpoint, json=payload, timeout=120)
            if res.status_code != 200:
                err_msg = res.text
                try:
                    err_json = res.json()
                    if "error" in err_json:
                        err_msg = err_json["error"]
                except Exception:
                    pass
                raise RuntimeError(
                    f"Ollama trả về lỗi HTTP {res.status_code}: {err_msg}. "
                    f"(Nếu lỗi 'model not found', vui lòng chạy: !ollama pull {self.model_name})"
                )
            data = res.json()
            return data["message"]["content"]
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Không thể kết nối tới Ollama tại {self.base_url}. "
                "Vui lòng đảm bảo Ollama đã được khởi động (chạy lệnh: ollama serve hoặc mở ứng dụng Ollama)!"
            )
        except Exception as e:
            logger.error(f"Lỗi khi gọi Ollama: {e}")
            raise

    def _call_gemini(self, prompt: str, system_prompt: str, json_mode: bool) -> str:
        """Gọi Gemini API qua REST interface."""
        if not self.api_key:
            raise ValueError("Chưa thiết lập GEMINI_API_KEY trong .env!")

        model = self.model_name if "gemini" in self.model_name else "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"

        contents = [
            {"role": "user", "parts": [{"text": f"HƯỚNG DẪN HỆ THỐNG:\n{system_prompt}\n\nYÊU CẦU:\n{prompt}"}]}
        ]
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
            }
        }
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        res = requests.post(url, json=payload, timeout=60)
        res.raise_for_status()
        data = res.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            raise ValueError(f"Cấu trúc phản hồi từ Gemini không hợp lệ: {data}")

    def _call_openai(self, prompt: str, system_prompt: str, json_mode: bool) -> str:
        """Gọi OpenAI-compatible Chat Completions API."""
        if not self.api_key:
            raise ValueError("Chưa thiết lập OPENAI_API_KEY trong .env!")

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        res = requests.post(url, headers=headers, json=payload, timeout=60)
        res.raise_for_status()
        data = res.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            raise ValueError(f"Cấu trúc phản hồi từ OpenAI không hợp lệ: {data}")

    def _call_anthropic(self, prompt: str, system_prompt: str, json_mode: bool) -> str:
        """Gọi Anthropic Messages API."""
        if not self.api_key:
            raise ValueError("Chưa thiết lập ANTHROPIC_API_KEY trong .env!")

        url = f"{self.base_url.rstrip('/')}/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        user_msg = prompt
        if json_mode:
            user_msg = f"{prompt}\n\nChỉ trả về một JSON object hợp lệ, không giải thích thêm."

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": 1024,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_msg}],
        }
        res = requests.post(url, headers=headers, json=payload, timeout=60)
        res.raise_for_status()
        data = res.json()
        try:
            return data["content"][0]["text"]
        except (KeyError, IndexError):
            raise ValueError(f"Cấu trúc phản hồi từ Anthropic không hợp lệ: {data}")

    @staticmethod
    def _extract_json_text(raw_text: str) -> str:
        """Trích xuất chuỗi JSON sạch từ phản hồi có thể kèm markdown fence."""
        text = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
        brace_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace_match:
            return brace_match.group(1).strip()
        return text

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[TModel],
        system_prompt: str = "Bạn là trợ lý phân tích tài chính chuyên nghiệp.",
        use_cache: bool = True,
        max_retries: int = 2,
    ) -> TModel:
        """Gọi LLM với JSON mode và xác thực bằng Pydantic schema."""
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_prompt = (
            f"{prompt}\n\n"
            f"Yêu cầu định dạng JSON khớp chính xác schema sau:\n{schema_json}"
        )

        last_err: Optional[Exception] = None
        current_prompt = full_prompt
        for attempt in range(max_retries + 1):
            raw = self.generate(
                prompt=current_prompt,
                system_prompt=system_prompt,
                json_mode=True,
                use_cache=use_cache if attempt == 0 else False,
            )
            cleaned = self._extract_json_text(raw)
            try:
                return response_model.model_validate_json(cleaned)
            except Exception as exc:
                last_err = exc
                current_prompt = (
                    f"{full_prompt}\n\n"
                    f"Phản hồi trước bị lỗi schema ({exc}). Hãy sửa lại đúng JSON hợp lệ."
                )

        raise ValueError(f"Không thể parse JSON hợp lệ sang {response_model.__name__}: {last_err}")


def get_llm_client_from_config(role: str = "agent") -> LLMClient:
    """Tạo LLMClient dựa trên cấu hình trong config.yaml."""
    cfg = load_config()
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    roles = llm_cfg.get("roles", {})
    model_name = roles.get(role, "qwen2.5:3b")
    temp = llm_cfg.get("temperature", 0.0)

    return LLMClient(provider=provider, model_name=model_name, temperature=temp)
