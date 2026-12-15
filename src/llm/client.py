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
import threading
import time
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

_GEMINI_RATE_LOCK = threading.Lock()
_GEMINI_LAST_CALL_TS: Dict[str, float] = {}
_GEMINI_EXHAUSTED_MODELS: Dict[str, str] = {}


class LLMQuotaExhaustedError(RuntimeError):
    """Raised when a provider reports a long-horizon (e.g. per-day) quota exhaustion.

    Waiting for such quotas to reset (often hours) must never block an experiment;
    callers should fail fast, switch to a fallback model, or resume later from cache.
    """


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
        seed: Optional[int] = 42,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
    ):
        load_dotenv()
        self.provider = provider.lower()
        self.model_name = model_name
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.num_predict = num_predict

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
        self.usage_stats: Dict[str, int] = {
            "total_calls": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "prompt_chars": 0,
            "response_chars": 0,
            "est_input_tokens": 0,
            "est_output_tokens": 0,
        }

    def reset_usage_stats(self) -> None:
        """Reset token and call counters for a fresh evaluation run."""
        for k in self.usage_stats:
            self.usage_stats[k] = 0

    def get_usage_summary(self) -> Dict[str, int]:
        """Return a copy of accumulated call and token usage statistics."""
        out = dict(self.usage_stats)
        out["est_total_tokens"] = out["est_input_tokens"] + out["est_output_tokens"]
        return out

    def _generate_cache_key(
        self,
        prompt: str,
        system_prompt: str,
        json_mode: bool,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Tạo khóa băm cache đĩa duy nhất."""
        payload = f"{self.provider}_{self.model_name}_{self.temperature}_{json_mode}_{system_prompt}_{prompt}"
        if json_schema is not None:
            payload += "_" + json.dumps(json_schema, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def generate(
        self,
        prompt: str,
        system_prompt: str = "Bạn là trợ lý phân tích tài chính chuyên nghiệp.",
        json_mode: bool = False,
        use_cache: bool = True,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Gửi prompt tới LLM và trả về phản hồi văn bản hoặc JSON.

        Args:
            prompt: Nội dung yêu cầu.
            system_prompt: Lời nhắc hệ thống định hình vai trò tác tử.
            json_mode: Ép mô hình trả về định dạng JSON hợp lệ.
            use_cache: Bật lưu bộ nhớ đệm trên đĩa.
            json_schema: JSON schema tùy chọn (dùng cho Ollama structured format).

        Returns:
            str: Nội dung phản hồi từ mô hình.
        """
        cache_key = self._generate_cache_key(prompt, system_prompt, json_mode, json_schema=json_schema)
        cache_file = self.cache_dir / f"{cache_key}.json"
        p_chars = len(system_prompt) + len(prompt)
        in_tok = max(1, round(p_chars / 3.8))

        def _record_usage(resp_txt: str, is_cache_hit: bool) -> None:
            r_chars = len(resp_txt or "")
            out_tok = max(1, round(r_chars / 3.8)) if r_chars > 0 else 0
            self.usage_stats["total_calls"] += 1
            self.usage_stats["cache_hits" if is_cache_hit else "api_calls"] += 1
            self.usage_stats["prompt_chars"] += p_chars
            self.usage_stats["response_chars"] += r_chars
            self.usage_stats["est_input_tokens"] += in_tok
            self.usage_stats["est_output_tokens"] += out_tok

        # 1. Đọc từ cache đĩa nếu đã có
        if use_cache and cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                    logger.debug(f"Đọc phản hồi từ cache đĩa: {cache_key[:8]}...")
                    resp = cached_data["response"]
                    _record_usage(resp, is_cache_hit=True)
                    return resp
            except Exception:
                pass

        # 2. Gọi mô hình theo từng Provider
        if self.provider == "ollama":
            response_text = self._call_ollama(prompt, system_prompt, json_mode, json_schema=json_schema)
        elif self.provider == "gemini":
            response_text = self._call_gemini(prompt, system_prompt, json_mode)
        elif self.provider == "openai":
            response_text = self._call_openai(prompt, system_prompt, json_mode)
        elif self.provider == "anthropic":
            response_text = self._call_anthropic(prompt, system_prompt, json_mode)
        else:
            raise NotImplementedError(f"Chưa hỗ trợ provider: {self.provider}")

        _record_usage(response_text, is_cache_hit=False)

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

    def _call_ollama(
        self,
        prompt: str,
        system_prompt: str,
        json_mode: bool,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Gọi Ollama qua endpoint REST API /api/chat hoặc /api/generate."""
        endpoint = f"{self.base_url.rstrip('/')}/api/chat"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        options: Dict[str, Any] = {"temperature": self.temperature}
        if self.seed is not None:
            options["seed"] = self.seed
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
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
        """Gọi Gemini API qua REST interface với xác thực header bảo mật và tự động backoff 429/5xx."""
        if not self.api_key:
            raise ValueError("Chưa thiết lập GEMINI_API_KEY trong .env!")

        model = self.model_name if "gemini" in self.model_name else "gemini-3-flash-preview"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        contents = [
            {"role": "user", "parts": [{"text": f"HƯỚNG DẪN HỆ THỐNG:\n{system_prompt}\n\nYÊU CẦU:\n{prompt}"}]}
        ]
        gen_cfg: Dict[str, Any] = {
            "temperature": self.temperature,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
            if any(tag in model for tag in ("gemini-2.5-flash", "gemini-3-flash", "gemini-3.1-flash")):
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }

        min_gap = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.2"))
        max_retry_wait = float(os.getenv("GEMINI_MAX_RETRY_WAIT_SEC", "120"))
        backoff_schedule = (6.0, 15.0, 30.0, 45.0, 65.0)
        last_exc: Optional[Exception] = None

        if model in _GEMINI_EXHAUSTED_MODELS:
            raise LLMQuotaExhaustedError(_GEMINI_EXHAUSTED_MODELS[model])

        for attempt in range(len(backoff_schedule) + 1):
            with _GEMINI_RATE_LOCK:
                now = time.monotonic()
                prev = _GEMINI_LAST_CALL_TS.get(model, 0.0)
                wait_gap = min_gap - (now - prev)
                if wait_gap > 0:
                    time.sleep(wait_gap)
                _GEMINI_LAST_CALL_TS[model] = time.monotonic()

            try:
                res = requests.post(url, headers=headers, json=payload, timeout=60)
                if res.status_code == 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                    payload["generationConfig"].pop("thinkingConfig", None)
                    res = requests.post(url, headers=headers, json=payload, timeout=60)

                if res.status_code in {429, 500, 502, 503, 504} and attempt < len(backoff_schedule):
                    retry_after = res.headers.get("Retry-After")
                    delay_match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', res.text or "")
                    if delay_match:
                        wait_s = max(float(delay_match.group(1)) + 1.5, backoff_schedule[attempt])
                    elif retry_after and retry_after.isdigit():
                        wait_s = float(retry_after) + 1.0
                    else:
                        wait_s = backoff_schedule[attempt]
                    is_daily = res.status_code == 429 and "PerDay" in (res.text or "")
                    if res.status_code == 429 and (is_daily or wait_s > max_retry_wait):
                        msg = (
                            f"Gemini model '{model}' đã hết quota (yêu cầu chờ {wait_s:.0f}s, "
                            f"daily={is_daily}). Dừng ngay thay vì treo tiến trình; các phản hồi "
                            "đã gọi thành công vẫn nằm trong cache .cache/llm để chạy tiếp sau."
                        )
                        _GEMINI_EXHAUSTED_MODELS[model] = msg
                        logger.error(msg)
                        raise LLMQuotaExhaustedError(msg)
                    logger.warning(
                        f"Gemini HTTP {res.status_code} ({model}), tạm chờ {wait_s:.1f}s trước lần thử {attempt + 2}..."
                    )
                    time.sleep(wait_s)
                    continue

                if res.status_code != 200:
                    raise RuntimeError(f"Gemini API HTTP {res.status_code} cho model '{model}': {res.text[:300]}")

                data = res.json()
                parts = data["candidates"][0]["content"]["parts"]
                non_thought = [p["text"] for p in parts if not p.get("thought") and "text" in p]
                if non_thought:
                    return non_thought[-1]
                return parts[-1]["text"]
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt < len(backoff_schedule):
                    wait_s = backoff_schedule[attempt]
                    logger.warning(f"Gemini kết nối chậm/timeout ({model}), thử lại sau {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue
                raise
            except (KeyError, IndexError) as exc:
                raise ValueError(f"Cấu trúc phản hồi từ Gemini không hợp lệ: {data}") from exc

        raise RuntimeError(f"Gọi Gemini thất bại sau nhiều lần thử: {last_exc}")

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
        schema = response_model.model_json_schema()
        schema_json = json.dumps(schema, ensure_ascii=False)
        full_prompt = (
            f"{prompt}\n\n"
            f"Yêu cầu định dạng JSON khớp chính xác schema sau:\n{schema_json}"
        )
        ollama_schema = schema if self.provider == "ollama" else None

        last_err: Optional[Exception] = None
        current_prompt = full_prompt
        for attempt in range(max_retries + 1):
            raw = self.generate(
                prompt=current_prompt,
                system_prompt=system_prompt,
                json_mode=True,
                use_cache=use_cache if attempt == 0 else False,
                json_schema=ollama_schema,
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
