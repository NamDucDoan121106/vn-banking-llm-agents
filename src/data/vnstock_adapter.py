"""Unified Adapter Layer for VNStock 5.x and VNStock 6.x APIs.

Bridges breaking changes documented in `migration_v6_env/audit/`:
- VNStock 5.x supports `source in {"kbs", "vci"}` and `Reference.company(ticker).events()`.
- VNStock 6.x removed `"kbs"` and `"vci"`, removed `Reference.company.news()/reports()`,
  and requires explicit broker/provider selection (`"ssi"`, `"dnse"`, `"fhsc"`, `"tcbs"`)
  backed by provider-specific credentials in `.env` or `vnstock keys`.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import pandas as pd

from src.utils.env_runtime import (
    V6_PROVIDER_REQUIRED_ENV,
    VNStockRuntimeInfo,
    detect_vnstock_runtime,
    is_placeholder_secret,
)
from src.utils.logger import setup_logger

logger = setup_logger("vnstock_adapter")

V6_OHLCV_SOURCES = ("ssi", "dnse", "tcbs", "fhsc")
V6_FUNDAMENTAL_SOURCES = ("fhsc",)
V6_EVENTS_SOURCES = ("fhsc", "ssi")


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
