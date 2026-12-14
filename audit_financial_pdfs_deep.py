# -*- coding: utf-8 -*-
"""
Deep audit for downloaded bank financial statement PDFs.
- Read-only: does not modify, move, or delete PDFs.
- Extracts text from ALL pages (not only first 5).
- Classifies report basis only when one basis has exclusive page-level evidence.
- Flags scanned PDFs for OCR.
"""
from __future__ import annotations

import csv
import hashlib
import re
import sys
import warnings
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
PDF_ROOT = ROOT / "data" / "raw" / "financial_report"
OUT_DIR = ROOT / "outputs" / "quality"
CSV_OUT = OUT_DIR / "financial_report_deep_audit.csv"
TXT_OUT = OUT_DIR / "financial_report_deep_audit.txt"

try:
    from pypdf import PdfReader
except ImportError:
    print("[ERROR] Missing dependency: pypdf")
    print("Run: .\\.venv\\Scripts\\python.exe -m pip install pypdf")
    sys.exit(2)

# Suppress only common duplicate PDF /Info metadata warnings.
warnings.filterwarnings("ignore", message=r"Multiple definitions in dictionary.*")
for logger_name in ("pypdf", "pypdf._reader"):
    import logging
    logging.getLogger(logger_name).setLevel(logging.ERROR)

CONSOLIDATED_PATTERNS = [
    r"\binterim\s+consolidated\s+financial\s+statements?\b",
    r"\bconsolidated\s+statement\s+of\s+(?:financial\s+position|profit|cash\s+flow)",
    r"\bbáo cáo (?:tình hình tài chính|kết quả hoạt động|lưu chuyển tiền tệ) hợp nhất\b",
    r"\bbáo cáo tài chính hợp nhất\b",
]
SEPARATE_PATTERNS = [
    r"\binterim\s+separate\s+financial\s+statements?\b",
    r"\bseparate\s+statement\s+of\s+(?:financial\s+position|profit|cash\s+flow)",
    r"\bbáo cáo (?:tình hình tài chính|kết quả hoạt động|lưu chuyển tiền tệ) riêng(?: lẻ)?\b",
    r"\bbáo cáo tài chính riêng(?: lẻ)?\b",
]
PERIOD_PATTERNS = [
    r"\b30\s+september\s+2025\b",
    r"\b30/09/2025\b",
    r"\b30-09-2025\b",
    r"\bquý\s*iii\s*(?:năm\s*)?2025\b",
    r"\bquarter\s*iii\s*[/ ]\s*2025\b",
    r"\bnine[- ]month(?:s)?\s+(?:period\s+)?ended\s+30\s+september\s+2025\b",
    r"\bchín tháng kết thúc ngày 30 tháng 9 năm 2025\b",
    r"\bchín tháng năm 2025\b",
]

def norm(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    return s

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def matches_any(text: str, patterns: Iterable[str]) -> list[str]:
    found = []
    for p in patterns:
        if re.search(p, text, flags=re.IGNORECASE):
            found.append(p)
    return found

def classify_all_pages(page_texts: list[str]) -> tuple[str, int, int, str]:
    con_pages = []
    sep_pages = []
    ambiguous_pages = []
    for idx, raw in enumerate(page_texts, start=1):
        t = norm(raw)
        c = bool(matches_any(t, CONSOLIDATED_PATTERNS))
        s = bool(matches_any(t, SEPARATE_PATTERNS))
        # Do not classify the generic disclosure cover that mentions both.
        if c and s:
            ambiguous_pages.append(idx)
        elif c:
            con_pages.append(idx)
        elif s:
            sep_pages.append(idx)

    if len(con_pages) >= 1 and len(sep_pages) == 0:
        basis = "CONSOLIDATED_EVIDENCE"
    elif len(sep_pages) >= 1 and len(con_pages) == 0:
        basis = "SEPARATE_EVIDENCE"
    elif len(con_pages) > 0 and len(sep_pages) > 0:
        basis = "MIXED_OR_COMBINED_DOCUMENT_REVIEW"
    else:
        basis = "OCR_OR_MANUAL_REVIEW_REQUIRED"

    evidence = (
        f"consolidated_pages={con_pages[:20]}; "
        f"separate_pages={sep_pages[:20]}; "
        f"ambiguous_pages={ambiguous_pages[:20]}"
    )
    return basis, len(con_pages), len(sep_pages), evidence

def audit_one(path: Path) -> dict:
    rel = path.relative_to(PDF_ROOT).as_posix()
    result = {
        "relative_path": rel,
        "ticker": path.parts[-3] if len(path.parts) >= 3 else "",
        "period_folder": path.parts[-2] if len(path.parts) >= 2 else "",
        "file_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "sha256": "",
        "page_count": 0,
        "pdf_metadata_title": "",
        "pages_with_text": 0,
        "total_text_chars": 0,
        "basis_from_all_pages": "",
        "consolidated_evidence_pages": 0,
        "separate_evidence_pages": 0,
        "period_2025q3_evidence_pages": 0,
        "evidence_pages": "",
        "status": "",
        "first_statement_text_sample": "",
    }
    try:
        result["sha256"] = sha256_file(path)
        reader = PdfReader(str(path), strict=False)
        result["page_count"] = len(reader.pages)
        meta = reader.metadata
        if meta and meta.title:
            result["pdf_metadata_title"] = str(meta.title)

        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                texts.append("")

        nonempty = [x for x in texts if len(x.strip()) >= 25]
        result["pages_with_text"] = len(nonempty)
        result["total_text_chars"] = sum(len(x) for x in texts)

        basis, con_n, sep_n, evidence = classify_all_pages(texts)
        result["basis_from_all_pages"] = basis
        result["consolidated_evidence_pages"] = con_n
        result["separate_evidence_pages"] = sep_n
        result["evidence_pages"] = evidence

        period_pages = []
        for idx, raw in enumerate(texts, start=1):
            t = norm(raw)
            if matches_any(t, PERIOD_PATTERNS):
                period_pages.append(idx)
        result["period_2025q3_evidence_pages"] = len(period_pages)

        # Include text from first pages containing a financial-statement heading.
        candidate_pages = []
        for idx, raw in enumerate(texts, start=1):
            t = norm(raw)
            if (
                matches_any(t, CONSOLIDATED_PATTERNS)
                or matches_any(t, SEPARATE_PATTERNS)
                or "statement of financial position" in t
                or "báo cáo tình hình tài chính" in t
            ):
                if len(raw.strip()) > 30:
                    candidate_pages.append((idx, raw.strip()))
        sample_parts = []
        for idx, raw in candidate_pages[:4]:
            sample_parts.append(f"[PAGE {idx}] {re.sub(r'\\s+', ' ', raw)[:900]}")
        result["first_statement_text_sample"] = "\n".join(sample_parts)[:3500]

        if result["pages_with_text"] == 0:
            result["status"] = "OCR_REQUIRED"
        elif basis == "MIXED_OR_COMBINED_DOCUMENT_REVIEW":
            result["status"] = "MANUAL_REVIEW_BASIS_MIXED"
        elif basis == "OCR_OR_MANUAL_REVIEW_REQUIRED":
            result["status"] = "MANUAL_REVIEW_BASIS_NOT_FOUND"
        else:
            result["status"] = "TEXT_BASIS_EVIDENCE_FOUND"
    except Exception as exc:
        result["status"] = f"ERROR: {type(exc).__name__}: {exc}"
    return result

def main() -> int:
    if not PDF_ROOT.exists():
        print(f"[ERROR] Không tìm thấy thư mục: {PDF_ROOT}")
        return 2

    files = sorted(PDF_ROOT.rglob("*.pdf"))
    if not files:
        print(f"[ERROR] Không tìm thấy PDF trong: {PDF_ROOT}")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [audit_one(p) for p in files]
    fields = list(rows[0].keys())
    with CSV_OUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "DEEP FINANCIAL PDF AUDIT",
        f"PDF_ROOT: {PDF_ROOT}",
        f"TOTAL_PDF: {len(rows)}",
        "",
    ]
    for r in rows:
        lines.extend([
            "=" * 110,
            f"FILE: {r['relative_path']}",
            f"PAGES: {r['page_count']} | PAGES_WITH_TEXT: {r['pages_with_text']} | TEXT_CHARS: {r['total_text_chars']}",
            f"PDF_METADATA_TITLE: {r['pdf_metadata_title']}",
            f"BASIS: {r['basis_from_all_pages']} | CONSOLIDATED_EVIDENCE_PAGES: {r['consolidated_evidence_pages']} | SEPARATE_EVIDENCE_PAGES: {r['separate_evidence_pages']}",
            f"PERIOD_2025Q3_EVIDENCE_PAGES: {r['period_2025q3_evidence_pages']}",
            f"STATUS: {r['status']}",
            f"EVIDENCE: {r['evidence_pages']}",
            "TEXT_SAMPLE:",
            r["first_statement_text_sample"] or "[No extractable text]",
            "",
        ])
    TXT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print("===== DEEP PDF AUDIT =====")
    print(f"PDF tìm thấy: {len(rows)}")
    print(f"Có thể trích xuất text: {sum(r['pages_with_text'] > 0 for r in rows)}")
    print(f"Cần OCR: {sum(r['status'] == 'OCR_REQUIRED' for r in rows)}")
    print(f"CSV: {CSV_OUT.relative_to(ROOT)}")
    print(f"TXT: {TXT_OUT.relative_to(ROOT)}")
    print("Chỉ đọc PDF; không chỉnh sửa, di chuyển hoặc xóa file gốc.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
