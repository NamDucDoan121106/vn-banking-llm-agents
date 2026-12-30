"""AST-based architecture invariants preventing circular package/file dependencies."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_utils_has_no_imports_from_data() -> None:
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "utils").glob("*.py")):
        for mod in _imported_modules(path):
            if mod == "src.data" or mod.startswith("src.data."):
                violations.append(f"{path.name} -> {mod}")
    assert not violations, f"src/utils must not import from src/data: {violations}"


def test_models_has_no_imports_from_higher_layers() -> None:
    forbidden = ("src.experiments", "src.reporting", "src.agents")
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "models").glob("*.py")):
        for mod in _imported_modules(path):
            if any(mod == p or mod.startswith(f"{p}.") for p in forbidden):
                violations.append(f"{path.name} -> {mod}")
    assert not violations, f"src/models must not import from higher layers: {violations}"


def test_disclosures_does_not_import_news_module() -> None:
    disc_path = SRC_ROOT / "data" / "disclosures.py"
    mods = _imported_modules(disc_path)
    bad = [m for m in mods if m == "src.data.news" or m.startswith("src.data.news.")]
    assert not bad, f"src/data/disclosures.py must not import src.data.news: {bad}"


def test_experiments_has_no_imports_from_live() -> None:
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "experiments").glob("*.py")):
        for mod in _imported_modules(path):
            if mod == "src.live" or mod.startswith("src.live."):
                violations.append(f"{path.name} -> {mod}")
    assert not violations, f"src/experiments must not import from src/live: {violations}"


def test_reporting_has_no_imports_from_experiments() -> None:
    violations: list[str] = []
    for path in sorted((SRC_ROOT / "reporting").glob("*.py")):
        for mod in _imported_modules(path):
            if mod == "src.experiments" or mod.startswith("src.experiments."):
                violations.append(f"{path.name} -> {mod}")
    assert not violations, f"src/reporting must not import from src/experiments: {violations}"


def test_backwards_compatible_reexports() -> None:
    from src.data.news import (
        BaseNewsSource,
        clean_and_deduplicate_news,
        clean_text,
        generate_article_id,
        parse_vn_datetime,
    )
    from src.data.vnstock_adapter import detect_vnstock_runtime, is_placeholder_secret
    from src.experiments.baselines import TECH_FEATURE_COLS, prepare_track_a_features
    from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
    from src.live.realtime_bot import _load_frozen_event_priors
    from src.reporting.bm02_alignment import _label_true_3class

    assert callable(detect_vnstock_runtime)
    assert callable(is_placeholder_secret)
    assert callable(_load_frozen_event_priors)
    assert callable(build_track_b_pit_fundamental_tables)
    assert isinstance(TECH_FEATURE_COLS, list) and len(TECH_FEATURE_COLS) == 36
    assert callable(prepare_track_a_features)
    assert callable(_label_true_3class)
    assert BaseNewsSource is not None
    assert callable(clean_text)
    assert callable(generate_article_id)
    assert callable(parse_vn_datetime)
    assert callable(clean_and_deduplicate_news)
