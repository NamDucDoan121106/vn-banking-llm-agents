"""Frozen Point-in-Time Event Study prior loader (zero dependencies on `src.live` or `src.experiments`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def load_frozen_event_priors(ablation_csv: Path) -> Dict[str, float]:
    """Load frozen Event Study CAR priors from the ablation CSV if present."""
    if not ablation_csv.is_file():
        return {}
    try:
        df = pd.read_csv(ablation_csv)
        sub = df[df["variant"] == "Test2026_WithCausalEventStudyPrior"]
        if not sub.empty and pd.notna(sub["event_priors_json"].iloc[0]):
            return {k: float(v) for k, v in json.loads(str(sub["event_priors_json"].iloc[0])).items()}
    except Exception:
        pass
    return {}


_load_frozen_event_priors = load_frozen_event_priors
