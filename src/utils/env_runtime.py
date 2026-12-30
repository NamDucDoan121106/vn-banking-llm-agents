"""Environment & runtime metadata helpers (zero dependencies on `src.data`)."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata as metadata
import os
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

V6_PROVIDER_REQUIRED_ENV: Dict[str, Tuple[str, ...]] = {
    "fhsc": ("FHSC_API_KEY",),
    "tcbs": ("TCBS_API_KEY",),
    "dnse": ("DNSE_API_KEY", "DNSE_API_SECRET"),
    "ssi": ("SSI_API_KEY", "SSI_API_SECRET"),
}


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
