"""Prompt template loader for Multi-Agent financial analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.paths import PROMPTS_DIR


def load_prompt_template(filename: str, prompts_dir: Path | None = None) -> str:
    """Load a UTF-8 prompt template from `prompts/`."""
    base = Path(prompts_dir) if prompts_dir else PROMPTS_DIR
    path = base / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(filename: str, prompts_dir: Path | None = None, **kwargs: Any) -> str:
    """Load and format a prompt template."""
    template = load_prompt_template(filename, prompts_dir=prompts_dir)
    return template.format(**kwargs)
