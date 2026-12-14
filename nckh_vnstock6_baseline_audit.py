#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NCKH - VNStock 6 Migration: Read-only baseline audit
- Scans data/research and selected project configuration/source files.
- Computes SHA-256 for scanned files.
- Reads Parquet metadata/content using pandas (read-only).
- Writes reports only to outputs/migration_baseline_audit/<timestamp>/.
- Never modifies, deletes, renames, or overwrites source files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except Exception as exc:
    print("[ERROR] pandas import failed:", repr(exc))
    print("Activate the project's existing virtual environment and retry.")
    raise SystemExit(2)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except Exception:
        return str(path)


def get_parquet_summary(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "parquet_read_status": "NOT_READ",
        "row_count": None,
        "column_count": None,
        "columns": None,
        "dtypes": None,
        "date_min": None,
        "date_max": None,
        "ticker_count": None,
        "tickers": None,
        "duplicate_date_ticker_rows": None,
        "missing_values_by_column": None,
        "error": None,
    }
    try:
        df = pd.read_parquet(path)
        result["parquet_read_status"] = "OK"
        result["row_count"] = int(len(df))
        result["column_count"] = int(len(df.columns))
        result["columns"] = list(map(str, df.columns))
        result["dtypes"] = {str(k): str(v) for k, v in df.dtypes.items()}
        result["missing_values_by_column"] = {
            str(k): int(v) for k, v in df.isna().sum().items()
        }

        lower_map = {str(c).strip().lower(): c for c in df.columns}
        date_col = next(
            (lower_map[k] for k in ("date", "time", "trading_date", "datetime") if k in lower_map),
            None,
        )
        if date_col is not None:
            dates = pd.to_datetime(df[date_col], errors="coerce", utc=True).dropna()
            if not dates.empty:
                result["date_min"] = dates.min().isoformat()
                result["date_max"] = dates.max().isoformat()

        ticker_col = next(
            (lower_map[k] for k in ("ticker", "symbol", "code") if k in lower_map),
            None,
        )
        if ticker_col is not None:
            tickers = sorted(df[ticker_col].dropna().astype(str).unique().tolist())
            result["ticker_count"] = len(tickers)
            result["tickers"] = tickers

        if date_col is not None and ticker_col is not None:
            result["duplicate_date_ticker_rows"] = int(
                df.duplicated(subset=[date_col, ticker_col], keep=False).sum()
            )
    except Exception as exc:
        result["parquet_read_status"] = "ERROR"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def collect_files(root: Path, include_dirs: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for directory in include_dirs:
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file():
                # Skip transient/cache artifacts; keep source and data files.
                if any(part in {".git", "__pycache__", ".venv", ".venv_vnstock6", "node_modules"}
                       for part in path.parts):
                    continue
                found.add(path.resolve())
    return sorted(found, key=lambda x: str(x).lower())


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only NCKH baseline audit.")
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root. Default: current directory.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"[ERROR] Project root does not exist or is not a directory: {root}")
        return 2

    research_dir = root / "data" / "research"
    if not research_dir.exists():
        print(f"[ERROR] Cannot find: {research_dir}")
        print("Run this script from the NCKH project root or pass --project-root.")
        return 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / "outputs" / "migration_baseline_audit" / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    include_dirs = [
        root / "data" / "research",
        root / "config",
        root / "src",
        root / "tests",
    ]
    selected_files = [
        root / "requirements.txt",
        root / "pyproject.toml",
        root / "setup.py",
        root / "download_bank_data.py",
        root / "clean_vnindex.py",
    ]
    files = collect_files(root, include_dirs)
    files.extend(p.resolve() for p in selected_files if p.is_file())
    files = sorted(set(files), key=lambda x: str(x).lower())

    print("=" * 72)
    print("NCKH - VNSTOCK 6 MIGRATION BASELINE AUDIT (READ ONLY)")
    print("=" * 72)
    print("Project root :", root)
    print("Research dir :", research_dir)
    print("Output dir   :", output_dir)
    print("Files found  :", len(files))
    print("No source files will be modified.")
    print()

    manifest_rows: list[dict[str, Any]] = []
    parquet_rows: list[dict[str, Any]] = []

    for index, path in enumerate(files, start=1):
        try:
            stat = path.stat()
            row: dict[str, Any] = {
                "relative_path": safe_rel(path, root),
                "size_bytes": int(stat.st_size),
                "modified_time": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
                "sha256": sha256_file(path),
                "file_status": "OK",
            }
        except Exception as exc:
            row = {
                "relative_path": safe_rel(path, root),
                "size_bytes": None,
                "modified_time": None,
                "sha256": None,
                "file_status": f"ERROR: {type(exc).__name__}: {exc}",
            }
        manifest_rows.append(row)

        if path.suffix.lower() == ".parquet":
            summary = get_parquet_summary(path)
            summary["relative_path"] = safe_rel(path, root)
            try:
                summary["file_size_bytes"] = int(path.stat().st_size)
            except Exception:
                summary["file_size_bytes"] = None
            parquet_rows.append(summary)

        if index % 25 == 0 or index == len(files):
            print(f"Processed {index}/{len(files)} files")

    # CSV manifest
    manifest_path = output_dir / "file_manifest_sha256.csv"
    manifest_fields = ["relative_path", "size_bytes", "modified_time", "sha256", "file_status"]
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Parquet details as JSON and CSV
    parquet_json_path = output_dir / "parquet_inventory.json"
    parquet_json_path.write_text(
        json.dumps(parquet_rows, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    parquet_csv_path = output_dir / "parquet_inventory.csv"
    parquet_fields = [
        "relative_path", "file_size_bytes", "parquet_read_status",
        "row_count", "column_count", "date_min", "date_max",
        "ticker_count", "tickers", "duplicate_date_ticker_rows", "error",
    ]
    with parquet_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=parquet_fields, extrasaction="ignore")
        writer.writeheader()
        for item in parquet_rows:
            row = dict(item)
            if isinstance(row.get("tickers"), list):
                row["tickers"] = ";".join(row["tickers"])
            writer.writerow(row)

    # Runtime and audit summary
    runtime = {
        "audit_name": "NCKH_VNSTOCK6_READ_ONLY_BASELINE",
        "created_at": datetime.now().astimezone().isoformat(),
        "project_root": str(root),
        "research_dir": str(research_dir),
        "output_dir": str(output_dir),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pandas_version": pd.__version__,
        "numpy_version": None,
        "vnstock_version": None,
        "files_scanned": len(files),
        "parquet_files_scanned": len(parquet_rows),
        "parquet_read_ok": sum(x["parquet_read_status"] == "OK" for x in parquet_rows),
        "parquet_read_error": sum(x["parquet_read_status"] == "ERROR" for x in parquet_rows),
        "source_data_modified": False,
        "network_accessed": False,
        "limitations": [
            "This script does not verify the truth or provenance of source data.",
            "SHA-256 only establishes a file fingerprint at audit time.",
            "Parquet inspection reads file contents but does not modify them.",
            "The script does not access external APIs or download data.",
        ],
    }
    try:
        import numpy as np
        runtime["numpy_version"] = np.__version__
    except Exception:
        pass
    try:
        import importlib.metadata as metadata
        runtime["vnstock_version"] = metadata.version("vnstock")
    except Exception:
        runtime["vnstock_version"] = "NOT_INSTALLED_OR_VERSION_UNAVAILABLE"

    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    readme = f"""NCKH - VNStock 6 migration baseline audit
Created: {runtime['created_at']}

Files scanned: {len(files)}
Parquet files: {len(parquet_rows)}
Parquet read OK: {runtime['parquet_read_ok']}
Parquet read errors: {runtime['parquet_read_error']}

Reports:
- file_manifest_sha256.csv: file inventory and SHA-256 fingerprints
- parquet_inventory.csv: compact Parquet inventory
- parquet_inventory.json: detailed columns, dtypes and missing-value counts
- audit_summary.json: runtime and audit metadata

Safety:
- Source data was not modified.
- No network access or API calls were made.
- Reports were written only to this timestamped output directory.

Important:
A matching SHA-256 in a later audit indicates byte-for-byte file identity.
A changed SHA-256 indicates the file bytes changed; it does not by itself
explain why the change occurred.
"""
    (output_dir / "README.txt").write_text(readme, encoding="utf-8")

    print()
    print("=" * 72)
    print("AUDIT COMPLETED")
    print("=" * 72)
    print("Files scanned       :", len(files))
    print("Parquet files       :", len(parquet_rows))
    print("Parquet read OK     :", runtime["parquet_read_ok"])
    print("Parquet read errors :", runtime["parquet_read_error"])
    print("Reports saved to   :", output_dir)
    print()
    print("Next: send me the console output and the four report files.")
    print("Do not run download_bank_data.py or clean_vnindex.py yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
