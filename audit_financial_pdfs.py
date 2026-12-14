from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError as exc:
    raise SystemExit(
        "Thiếu pypdf. Cài bằng: .\\.venv\\Scripts\\python.exe -m pip install pypdf"
    ) from exc

ROOT = Path(__file__).resolve().parent
PDF_ROOT = ROOT / "data" / "raw" / "financial_report"
OUT_DIR = ROOT / "outputs" / "quality"
CSV_OUT = OUT_DIR / "financial_report_pdf_content_audit.csv"
TXT_OUT = OUT_DIR / "financial_report_pdf_content_audit.txt"

CONSOLIDATED_RE = re.compile(
    r"b[aá]o\s*c[aá]o\s*t[aà]i\s*ch[ií]nh\s*h[oợ]p\s*nh[aấ]t|"
    r"bctc\s*h[oợ]p\s*nh[aấ]t|consolidated\s+financial\s+statements",
    re.IGNORECASE,
)
SEPARATE_RE = re.compile(
    r"b[aá]o\s*c[aá]o\s*t[aà]i\s*ch[ií]nh\s*ri[eê]ng(?:\s*l[eẻ])?|"
    r"bctc\s*ri[eê]ng(?:\s*l[eẻ])?|separate\s+financial\s+statements",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_text(text: str, limit: int = 2500) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:limit]


def classify(text: str) -> str:
    has_con = bool(CONSOLIDATED_RE.search(text or ""))
    has_sep = bool(SEPARATE_RE.search(text or ""))
    if has_con and not has_sep:
        return "CONSOLIDATED"
    if has_sep and not has_con:
        return "SEPARATE"
    if has_con and has_sep:
        return "BOTH_OR_MIXED_CHECK_MANUALLY"
    return "NOT_DETECTED_FROM_TEXT"


def main() -> None:
    if not PDF_ROOT.exists():
        raise SystemExit(f"Không tìm thấy thư mục PDF: {PDF_ROOT}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int]] = []
    hash_map: dict[str, list[str]] = defaultdict(list)
    text_lines: list[str] = []

    pdfs = sorted(PDF_ROOT.rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"Không tìm thấy PDF trong: {PDF_ROOT}")

    for pdf in pdfs:
        rel = pdf.relative_to(PDF_ROOT)
        parts = rel.parts
        ticker = parts[0] if len(parts) >= 1 else ""
        period_folder = parts[1] if len(parts) >= 2 else ""
        file_hash = sha256_file(pdf)
        hash_map[file_hash].append(str(rel))

        try:
            reader = PdfReader(str(pdf), strict=False)
            page_count = len(reader.pages)
            metadata_title = ""
            if reader.metadata:
                metadata_title = str(reader.metadata.title or "")
            page_texts = []
            for page in reader.pages[:5]:
                try:
                    page_texts.append(page.extract_text() or "")
                except Exception as page_exc:
                    page_texts.append(f"[PAGE_TEXT_ERROR: {page_exc}]")
            first_pages_text = "\n".join(page_texts)
            nonempty_pages = sum(bool(t.strip()) for t in page_texts)
            text_chars = len(re.sub(r"\s+", "", first_pages_text))
            basis = classify(first_pages_text)
            status = "TEXT_EXTRACTED" if text_chars >= 80 else "NO_TEXT_LAYER_OR_VERY_LITTLE_TEXT"
            error = ""
        except Exception as exc:
            page_count = 0
            metadata_title = ""
            first_pages_text = ""
            nonempty_pages = 0
            text_chars = 0
            basis = "PDF_READ_ERROR"
            status = "READ_ERROR"
            error = repr(exc)

        row = {
            "ticker_folder": ticker,
            "period_folder": period_folder,
            "file_name": pdf.name,
            "relative_path": str(rel),
            "file_size_bytes": pdf.stat().st_size,
            "sha256": file_hash,
            "page_count": page_count,
            "pdf_metadata_title": metadata_title,
            "text_pages_among_first_5": nonempty_pages,
            "text_chars_first_5_pages": text_chars,
            "basis_from_first_5_pages": basis,
            "text_status": status,
            "read_error": error,
            "first_pages_text_sample": clean_text(first_pages_text),
        }
        rows.append(row)
        text_lines.extend([
            "=" * 110,
            f"FILE: {rel}",
            f"PAGES: {page_count} | TEXT: {status} | BASIS: {basis}",
            f"SHA256: {file_hash}",
            clean_text(first_pages_text, limit=6000) or "[Không trích xuất được text từ 5 trang đầu]",
            "",
        ])

    with CSV_OUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    duplicate_groups = [paths for paths in hash_map.values() if len(paths) > 1]
    summary = [
        f"PDF_ROOT: {PDF_ROOT}",
        f"TOTAL_PDF: {len(pdfs)}",
        f"EXACT_DUPLICATE_GROUPS_BY_SHA256: {len(duplicate_groups)}",
        f"CSV: {CSV_OUT}",
        f"TEXT_REPORT: {TXT_OUT}",
        "",
    ]
    if duplicate_groups:
        summary.append("EXACT DUPLICATES:")
        for group in duplicate_groups:
            summary.append(" - " + " | ".join(group))
    summary.append("")
    TXT_OUT.write_text("\n".join(summary + text_lines), encoding="utf-8")

    print("===== PDF CONTENT AUDIT =====")
    print(f"PDF tìm thấy: {len(pdfs)}")
    print(f"Nhóm trùng SHA-256 chính xác: {len(duplicate_groups)}")
    print(f"CSV: {CSV_OUT.relative_to(ROOT)}")
    print(f"Báo cáo text: {TXT_OUT.relative_to(ROOT)}")
    print("Không chỉnh sửa, di chuyển hoặc xóa PDF gốc.")


if __name__ == "__main__":
    main()
