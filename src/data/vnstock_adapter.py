"""Unified Adapter Layer for VNStock 5.x and VNStock 6.x APIs.

Bridges breaking changes documented in `migration_v6_env/audit/`:
- VNStock 5.x supports `source in {"kbs", "vci"}` and `Reference.company(ticker).events()`.
- VNStock 6.x removed `"kbs"` and `"vci"`, removed `Reference.company.news()/reports()`,
  and requires explicit broker/provider selection (`"ssi"`, `"dnse"`, `"fhsc"`, `"tcbs"`)
  backed by provider-specific credentials in `.env` or `vnstock keys`.
"""

from __future__ import annotations

import importlib.metadata as metadata
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

from src.utils.logger import setup_logger

logger = setup_logger("vnstock_adapter")

V6_PROVIDER_REQUIRED_ENV: Dict[str, Tuple[str, ...]] = {
    "fhsc": ("FHSC_API_KEY",),
    "tcbs": ("TCBS_API_KEY",),
    "dnse": ("DNSE_API_KEY", "DNSE_API_SECRET"),
    "ssi": ("SSI_API_KEY", "SSI_API_SECRET"),
}

V6_OHLCV_SOURCES = ("ssi", "dnse", "tcbs", "fhsc")
V6_FUNDAMENTAL_SOURCES = ("fhsc",)
V6_EVENTS_SOURCES = ("fhsc", "ssi")


def is_placeholder_secret(value: Optional[str]) -> bool:
    """Return True if an environment variable is empty or an example placeholder."""
    if not value:
        return True
    cleaned = value.strip().lower()
    if len(cleaned) < 8:
        return True
    placeholder_tokens = ("your_", "_here", "placeholder", "example", "xxx", "changeme")
    return any(tok in cleaned for tok in placeholder_tokens)


@dataclass(frozen=True)
class VNStockRuntimeInfo:
    """Detected VNStock installation metadata and configured v6 provider keys."""

    installed: bool
    version: str
    major_generation: int
    available_v6_providers: Tuple[str, ...]


def detect_vnstock_runtime(installed_version: Optional[str] = None) -> VNStockRuntimeInfo:
    """Detect installed `vnstock` major generation (5 vs 6) and valid broker credentials."""
    load_dotenv()
    ver = installed_version
    if ver is None:
        try:
            ver = metadata.version("vnstock")
        except metadata.PackageNotFoundError:
            return VNStockRuntimeInfo(
                installed=False,
                version="not_installed",
                major_generation=0,
                available_v6_providers=(),
            )

    major_str = ver.split(".")[0].strip()
    major = int(major_str) if major_str.isdigit() else 5

    ready_providers: List[str] = []
    for provider, req_keys in V6_PROVIDER_REQUIRED_ENV.items():
        if all(not is_placeholder_secret(os.getenv(k)) for k in req_keys):
            ready_providers.append(provider)

    return VNStockRuntimeInfo(
        installed=True,
        version=ver,
        major_generation=major,
        available_v6_providers=tuple(ready_providers),
    )


class VNStockAdapter:
    """Version-aware facade for fetching OHLCV, fundamentals, and corporate events."""

    def __init__(self, preferred_source: Optional[str] = None, runtime: Optional[VNStockRuntimeInfo] = None):
        self.runtime = runtime or detect_vnstock_runtime()
        self.preferred_source = preferred_source

    def resolve_ohlcv_source(self, requested_source: str = "kbs") -> str:
        """Map legacy v5 source (`kbs`/`vci`) to an authenticated v6 source when running on v6."""
        req = requested_source.lower().strip()
        if self.runtime.major_generation < 6:
            return req

        if self.preferred_source and self.preferred_source.lower() in V6_OHLCV_SOURCES:
            cand = self.preferred_source.lower()
            self._require_v6_credentials(cand)
            return cand

        if req in V6_OHLCV_SOURCES:
            self._require_v6_credentials(req)
            return req

        for prov in V6_OHLCV_SOURCES:
            if prov in self.runtime.available_v6_providers:
                logger.info(f"VNStock 6: tự động ánh xạ nguồn giá '{req}' -> '{prov}'")
                return prov

        raise RuntimeError(
            f"VNStock {self.runtime.version} đã ngừng hỗ trợ nguồn '{req}'. "
            f"Cần cấu hình ít nhất một bộ khóa Open API trong .env cho {V6_OHLCV_SOURCES} "
            "(ví dụ DNSE_API_KEY + DNSE_API_SECRET hoặc SSI_API_KEY + SSI_API_SECRET), "
            "hoặc tiếp tục chạy trên môi trường .venv (vnstock 5.x) với dữ liệu đã kiểm toán."
        )

    def resolve_fundamental_source(self) -> Optional[str]:
        """Return required source argument for Fundamental API (`None` on v5, `'fhsc'` on v6)."""
        if self.runtime.major_generation < 6:
            return None
        self._require_v6_credentials("fhsc")
        return "fhsc"

    def _require_v6_credentials(self, provider: str) -> None:
        req_keys = V6_PROVIDER_REQUIRED_ENV.get(provider, ())
        missing = [k for k in req_keys if is_placeholder_secret(os.getenv(k))]
        if missing:
            raise RuntimeError(
                f"VNStock 6 nguồn '{provider}' thiếu khóa hợp lệ trong .env: {missing}."
            )

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str,
        end: str,
        source: str = "kbs",
        is_index: bool = False,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV across VNStock 5 or VNStock 6 with normalized source resolution."""
        eff_source = self.resolve_ohlcv_source(source)
        from vnstock import Market

        m = Market()
        target = m.index(symbol) if is_index else m.equity(symbol)
        return target.ohlcv(start=start, end=end, interval="1D", source=eff_source)
