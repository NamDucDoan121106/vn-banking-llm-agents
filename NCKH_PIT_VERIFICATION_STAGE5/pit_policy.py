"""NCKH Stage 5: fail-closed point-in-time policy (stdlib, no network).

The presence of a source URL, a publication DATE, and a trading session is not
proof that a retrospectively fetched VNStock value existed in that form at that
historical moment. This module deliberately NEVER upgrades current raw rows.
"""
from __future__ import annotations
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse
import csv
import hashlib
import json
import re

PROJECT_STAGE = "STAGE5_PIT_LINEAGE_AND_EXCHANGE_SESSIONS"
KEYS = ("ticker", "fiscal_period", "statement_type", "item_code")
SESSION_KEYS = ("ticker", "fiscal_period")
BOOL_TRUE = {"True", "true", "TRUE", "1"}
EXPECTED_TICKERS = {"ACB", "BID", "CTG", "MBB", "TCB", "VCB", "VPB"}
EXPECTED_PERIODS = {f"{y}-Q{q}" for y, q in ((2024, 4), *[(2025, i) for i in (1, 2, 3, 4)], *[(2026, i) for i in (1, 2, 3)])}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, str]], cols: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def as_bool(s: str) -> bool:
    return str(s) in BOOL_TRUE


def normalized_quarter(q: str) -> str:
    x = re.fullmatch(r"(20\d\d)-?Q([1-4])", str(q).strip())
    if not x:
        raise ValueError(f"Invalid fiscal_period {q!r}")
    return f"{x.group(1)}-Q{x.group(2)}"


def unique_index(rows, keys, name):
    out = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in out:
            raise ValueError(f"Duplicate key in {name}: {key}")
        out[key] = row
    return out


def check_date(text, label):
    try:
        return date.fromisoformat(text)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid/missing {label}: {text!r}") from exc


def is_official_url(url: str, host: str) -> bool:
    u = urlparse(url)
    return u.scheme == "https" and u.hostname == host


def validation_inputs(meta, registry, figures, sessions):
    if len(meta) != 2016:
        raise ValueError(f"Stage4 row count changed: {len(meta)} != 2016")
    if len(registry) != 56:
        raise ValueError("Expected 56 bank-quarter rows from Stage3")
    if len(figures) != 13:
        raise ValueError("Expected 13 reviewed figure matches from Stage4")
    if len(sessions) != 4:
        raise ValueError("Expected 4 historical independent session evidence entries")
    if not meta or set(KEYS + ("value", "unit", "pit_eligible", "available_date")) - set(meta[0]):
        raise ValueError("Stage4 metadata schema mismatch")
    if not registry or set(SESSION_KEYS + ("publication_date_evidence", "calendar_exchange_verified")) - set(registry[0]):
        raise ValueError("Stage3 disclosure register schema mismatch")
    if not figures or set(("ticker", "fiscal_period", "statement_type", "item_code", "pdf_value_vnd_million", "raw_numeric_match", "pit_eligible")) - set(figures[0]):
        raise ValueError("Stage4 figure schema mismatch")
    meta_ix = unique_index(meta, KEYS, "Stage4 raw metadata")
    reg_ix = unique_index(registry, SESSION_KEYS, "Stage3 register")
    # There are 7 banks x 8 consecutive quarters; don't substitute unmatched stock codes.
    if {k[0] for k in reg_ix} != EXPECTED_TICKERS or {k[1] for k in reg_ix} != EXPECTED_PERIODS:
        raise ValueError("Bank-quarter coverage doesn't match established Stage3 universe")
    if {tuple(r[k] for k in SESSION_KEYS) for r in meta} != set(reg_ix):
        raise ValueError("Stage4 keys don't span exactly Stage3 bank-quarters")
    if any(as_bool(r["pit_eligible"]) or as_bool(r.get("value_verified", "False")) or r["available_date"].strip() for r in meta):
        raise ValueError("Unexpected prior PIT approval or nonempty available_date in Stage4 input")
    if sum(bool(r["publication_date_evidence"].strip()) for r in registry) != 31:
        raise ValueError("Stage3 registered publication-date coverage unexpected")
    if sum(as_bool(r.get("stage4_document_figure_reference_checked", "False")) for r in meta) != 13:
        raise ValueError("Expected 13 Stage4 figure flags in raw metadata")
    fig_ix = {}
    for f in figures:
        key = (f["ticker"], normalized_quarter(f["fiscal_period"]), f["statement_type"], f["item_code"])
        if key in fig_ix or key not in meta_ix:
            raise ValueError(f"Missing/duplicate original row for figure {key}")
        raw = meta_ix[key]
        if not (as_bool(f["raw_numeric_match"]) and as_bool(f["pdf_figure_checked"])) or as_bool(f["pit_eligible"]):
            raise ValueError("Stage4 figure match flags unexpectedly changed")
        try:
            val_raw = Decimal(raw["value"]) / Decimal(1_000_000)
            val_pdf = Decimal(f["pdf_value_vnd_million"])
        except InvalidOperation as exc:
            raise ValueError("Non-numeric figure or raw value") from exc
        if raw["unit"] not in ("VNĐ", "VND") or val_raw != val_pdf:
            raise ValueError(f"Unit / numeric mismatch for Stage4 PDF vs raw at {key}")
        if not as_bool(raw["stage4_document_figure_reference_checked"]) or raw["stage4_document_reference_observation_id"] != f["observation_id"]:
            raise ValueError("Stage4 figure ID not tied to correct raw observation")
        fig_ix[key] = f
    if set(k for k, r in meta_ix.items() if as_bool(r.get("stage4_document_figure_reference_checked", "False"))) != set(fig_ix):
        raise ValueError("Stage4 PDF annotations must equal the 13 document-figure entries")
    session_ix = unique_index(sessions, SESSION_KEYS, "Stage5 session evidence")
    for key, s in session_ix.items():
        if key not in reg_ix:
            raise ValueError("Session entry not in original 56 quarters")
        r = reg_ix[key]
        pd = check_date(r["publication_date_evidence"], "publication_date_evidence")
        sd = check_date(s["verified_session_date"], "verified_session_date")
        if pd != check_date(s["publication_date"], "session publication_date") or sd <= pd:
            raise ValueError("Session must be strictly later than matching official release date")
        if not as_bool(s["independent_session_verified"]):
            raise ValueError("Session row not independently verified")
        if s["source_tier"] == "HOSE_OFFICIAL_DOCUMENT":
            if not (as_bool(s["official_hose_document_verified"]) and is_official_url(s["market_session_evidence_url"], "staticfile.hsx.vn") and is_official_url(s["ticker_trade_evidence_url"], "staticfile.hsx.vn")):
                raise ValueError("HOSE evidence must be from official host and marked verified")
            if key not in (("TCB", "2025-Q3"), ("BID", "2025-Q3")):
                raise ValueError("Unexpected HOSE official trial entry")
        elif s["source_tier"] == "INDEPENDENT_SECONDARY_PRICE_HISTORY":
            if as_bool(s["official_hose_document_verified"]) or not s["market_session_evidence_url"].startswith("https://"):
                raise ValueError("Secondary market evidence may not pretend to be HOSE official")
            if key not in (("BID", "2026-Q3"), ("MBB", "2026-Q3")) or not as_bool(r["calendar_exchange_verified"]):
                raise ValueError("Secondary inherited session must match Stage3 independently checked entry")
        else:
            raise ValueError("Invalid session source_tier")
    return meta_ix, reg_ix, fig_ix, session_ix


def annotate_one(raw, reg, fig, ses):
    date_evidence = reg["publication_date_evidence"].strip()
    figure_checked = bool(fig)
    session_verified = bool(ses)
    blocker = []
    if not date_evidence:
        blocker.append("MISSING_OFFICIAL_PUBLICATION_DATE")
    if not figure_checked:
        blocker.append("ROW_DOCUMENT_FIGURE_NOT_CHECKED")
    if not session_verified:
        blocker.append("NO_INDEPENDENT_TRADING_SESSION_EVIDENCE")
    # Stage4 has no data lineage per raw metric and no historical feed snapshot.
    blocker.extend(["RAW_FEED_REPORT_BASIS_NOT_PROVEN", "RAW_FEED_HISTORICAL_SNAPSHOT_MISSING"])
    # Alternative report-origin route needs historical version plus row-level human audit.
    blocker.append("REPORT_ORIGINAL_VERSION_AT_RELEASE_NOT_ATTESTED")
    out = dict(raw)
    out.update({
        "stage5_evidence_level": "DOCUMENT_FIGURE_AND_EXCHANGE_SESSION_CONFIRMED" if figure_checked and session_verified else ("DOCUMENT_FIGURE_CONFIRMED" if figure_checked else "UNVERIFIED_RAW_VALUE"),
        "stage5_document_figure_checked": str(figure_checked),
        "stage5_independent_exchange_session_verified": str(session_verified),
        "stage5_exchange_evidence_tier": ses["source_tier"] if ses else "",
        "stage5_market_evidence_url": ses["market_session_evidence_url"] if ses else "",
        "stage5_ticker_evidence_url": ses["ticker_trade_evidence_url"] if ses else "",
        "stage5_verified_exchange_session": ses["verified_session_date"] if ses else "",
        "stage5_document_origin_candidate_session": ses["verified_session_date"] if figure_checked and ses else "",
        "stage5_document_origin_candidate_at_eod_vn": ses["verified_session_date"] + "T16:00:00+07:00" if figure_checked and ses else "",
        "stage5_candidate_time_is_policy_not_source_timestamp": str(figure_checked and session_verified),
        "stage5_raw_feed_historical_snapshot_verified": "False",
        "stage5_raw_feed_report_basis_verified": "False",
        "stage5_report_origin_historical_version_verified": "False",
        "stage5_value_verified_for_pit": "False",
        "stage5_available_date_verified": "False",
        "stage5_pit_eligible": "False",
        "stage5_pit_block_reasons": "|".join(blocker),
        "stage5_status": "REVIEW_PILOT_13_NOT_BACKTEST" if figure_checked and session_verified else ("MISSING_RELEASE_DATE" if not date_evidence else "EXPLORATORY_ONLY"),
        "metadata_stage": PROJECT_STAGE + "_EXPLORATORY_ONLY",
        "pit_eligible": "False",
        "available_date": "",
        "value_verified": "False",
        "available_date_verified": "False",
        "availability_status": "UNVERIFIED",
    })
    return out


def check_no_backtest(rows: list[dict[str, str]]) -> None:
    """Strict guard: forbid using any Stage5-annotated Fundamental as an approved PIT dataset."""
    if not rows:
        raise ValueError("Empty data is not a verified backtest universe")
    if any(r.get("stage5_pit_eligible") != "True" or r.get("pit_eligible") != "True" or not r.get("available_date") for r in rows):
        raise RuntimeError("BLOCKED: dataset includes Fundamental rows without independently approved PIT evidence")
    # Stage5 is an audit-only layer: future stages must use a separate approval procedure.
    raise RuntimeError("BLOCKED: Stage5 is not a PIT-approved model input, even if flags were manually edited")
