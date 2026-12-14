# -*- coding: utf-8 -*-
"""OCR PDF BCTC BID/TCB, không sửa PDF gốc."""
import argparse, csv, hashlib, re, shutil, subprocess, unicodedata
from datetime import datetime
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

ROOT = Path(__file__).resolve().parent
IN_ROOT = ROOT / "data/raw/financial_report"
OUT_ROOT = ROOT / "data/processed/financial_report_ocr"
Q_ROOT = ROOT / "outputs/quality"

CON = (
    r"interim consolidated financial statements?",
    r"consolidated statement",
    r"bao cao tai chinh hop nhat",
    r"bao cao (?:tinh hinh tai chinh|ket qua hoat dong|luu chuyen tien te) hop nhat"
)
SEP = (
    r"interim separate financial statements?",
    r"separate statement",
    r"bao cao tai chinh rieng(?: le)?",
    r"bao cao (?:tinh hinh tai chinh|ket qua hoat dong|luu chuyen tien te) rieng(?: le)?"
)
PERIOD = (
    r"30\s+september\s+2025",
    r"30\s*/\s*09\s*/\s*2025",
    r"quy\s*iii\s*(?:nam\s*)?2025",
    r"quarter\s*iii\s*/?\s*2025",
    r"nine[- ]month(?:s)?(?: period)? ended 30 september 2025"
)
SECTIONS = {
    "BALANCE_SHEET": (
        "bao cao tinh hinh tai chinh",
        "statement of financial position",
        "balance sheet"
    ),
    "INCOME_STATEMENT": (
        "bao cao ket qua hoat dong",
        "statement of profit or loss",
        "income statement"
    ),
    "CASH_FLOW": (
        "bao cao luu chuyen tien te",
        "cash flow statement",
        "statement of cash flows"
    )
}
METRICS = (
    "tong tai san", "total assets",
    "tong no phai tra", "total liabilities",
    "von chu so huu", "equity",
    "cho vay khach hang", "loans to customers",
    "loi nhuan sau thue", "profit after tax",
    "net profit after tax",
    "thu nhap lai thuan", "net interest income",
    "tien gui cua khach hang", "customer deposits"
)
NUM = re.compile(r"(?<![A-Za-z])\(?-?\d[\d.,]*(?:\)?)(?![A-Za-z])")


def fold(s):
    s = unicodedata.normalize(
        "NFD",
        (s or "").lower().replace("đ", "d").replace("\u00a0", " ")
    )
    return re.sub(
        r"\s+",
        " ",
        "".join(c for c in s if unicodedata.category(c) != "Mn")
    ).strip()


def match(s, pats):
    return any(re.search(p, fold(s), re.I) for p in pats)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_pages(p):
    r = PdfReader(str(p), strict=False)
    out = []
    for page in r.pages:
        try:
            out.append(
                page.extract_text(extraction_mode="layout")
                or page.extract_text()
                or ""
            )
        except Exception:
            out.append("")
    return out


def classify(pages):
    con, sep, amb = [], [], []
    for i, t in enumerate(pages, 1):
        c, s = match(t, CON), match(t, SEP)
        f = fold(t)

        if (c and s) or (
            "consolidated" in f
            and "separate" in f
            and "financial statement" in f
        ):
            amb.append(i)
        elif c:
            con.append(i)
        elif s:
            sep.append(i)

    if con and not sep:
        basis = "CONSOLIDATED_EVIDENCE"
    elif sep and not con:
        basis = "SEPARATE_EVIDENCE"
    elif con and sep:
        basis = "MIXED_OR_REVIEW_REQUIRED"
    else:
        basis = "MANUAL_REVIEW_BASIS_NOT_FOUND"

    return basis, con, sep, amb


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(
        description="OCR BCTC BID/TCB Q3/2025; giữ nguyên PDF gốc"
    )
    ap.add_argument("--tickers", nargs="+", default=["BID", "TCB"])
    ap.add_argument("--period", default="2025Q3")
    ap.add_argument("--language", default="vie+eng")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--timeout-per-pdf", type=int, default=7200)
    a = ap.parse_args()

    if PdfReader is None:
        print(
            "[ERROR] Thiếu pypdf: "
            ".\\.venv\\Scripts\\python.exe -m pip install pypdf"
        )
        return 2

    files = []
    for ticker in [x.upper() for x in a.tickers]:
        folder = IN_ROOT / ticker / a.period
        if folder.exists():
            files.extend(folder.glob("*.pdf"))
        else:
            print(f"[WARN] Không có thư mục {folder}")

    files = sorted(set(p.resolve() for p in files))

    if not files:
        print("[ERROR] Không tìm thấy PDF đầu vào.")
        return 1

    print("===== FINANCIAL REPORT OCR =====")
    print("PDF tìm thấy:", len(files))
    for p in files:
        print(" -", p.relative_to(IN_ROOT).as_posix())

    print("Thư mục đầu ra:", OUT_ROOT)

    if a.dry_run:
        print("[DRY RUN] Chỉ liệt kê file, chưa OCR.")
        return 0

    ocr = shutil.which("ocrmypdf") or shutil.which("ocrmypdf.exe")
    tess = shutil.which("tesseract") or shutil.which("tesseract.exe")

    if not ocr:
        print("[ERROR] Không tìm thấy ocrmypdf trong PATH.")
        return 2

    if not tess:
        print("[ERROR] Không tìm thấy tesseract trong PATH.")
        return 2

    lp = subprocess.run(
        [tess, "--list-langs"],
        capture_output=True,
        text=True,
        errors="replace"
    )
    langs = set(re.findall(r"^[a-z0-9_]+$", lp.stdout, re.M))
    missing = set(a.language.split("+")) - langs

    if missing:
        print("[ERROR] Thiếu ngôn ngữ:", ", ".join(missing))
        print(lp.stdout)
        return 2

    status, page_rows, metric_rows = [], [], []

    for n, src in enumerate(files, 1):
        rel = src.relative_to(IN_ROOT)
        ticker, period = rel.parts[:2]
        od = OUT_ROOT / ticker / period
        od.mkdir(parents=True, exist_ok=True)

        out = od / (src.stem + "_ocr.pdf")
        txt = od / (src.stem + "_ocr.txt")

        if out.exists() and a.force:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = od / (src.stem + f"_ocr_{stamp}.pdf")
            txt = od / (src.stem + f"_ocr_{stamp}.txt")

        print(f"\n[{n}/{len(files)}] {rel.as_posix()}")
        err, tail = "", ""

        if out.exists():
            state = "ALREADY_OCR_EXISTS"
        else:
            cmd = [
                ocr, "--skip-text", "--deskew",
                "--jobs", str(max(1, a.jobs)),
                "--optimize", "0",
                "-l", a.language,
                str(src), str(out)
            ]

            try:
                p = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=a.timeout_per_pdf
                )
                tail = (p.stdout + "\n" + p.stderr)[-3000:]

                if p.returncode == 0 and out.exists() and out.stat().st_size > 1000:
                    state = "OCR_CREATED"
                else:
                    state = "OCR_FAILED"
                    err = f"ocrmypdf exit={p.returncode}: {tail[-1200:]}"

            except subprocess.TimeoutExpired:
                state = "OCR_TIMEOUT"
                err = f"Timeout {a.timeout_per_pdf}s"

        pages = []

        if state in ("OCR_CREATED", "ALREADY_OCR_EXISTS"):
            try:
                pages = read_pages(out)

                with txt.open("w", encoding="utf-8") as f:
                    for i, t in enumerate(pages, 1):
                        f.write(
                            f"{'=' * 18} PAGE {i} "
                            f"{'=' * 18}\n{t}\n\n"
                        )

                for i, t in enumerate(pages, 1):
                    norm = fold(t)
                    groups = [
                        k for k, words in SECTIONS.items()
                        if any(w in norm for w in words)
                    ]

                    page_rows.append({
                        "ticker": ticker,
                        "period": period,
                        "source_pdf": rel.as_posix(),
                        "ocr_pdf": out.relative_to(ROOT).as_posix(),
                        "page_number": i,
                        "text_characters": len(t.strip()),
                        "statement_section_candidates": ";".join(groups),
                        "text": t.strip()
                    })

                    for line in t.splitlines():
                        line = re.sub(r"\s+", " ", line).strip()
                        hits = [k for k in METRICS if k in fold(line)]

                        if hits and NUM.search(line):
                            metric_rows.append({
                                "ticker": ticker,
                                "period": period,
                                "source_pdf": rel.as_posix(),
                                "ocr_pdf": out.relative_to(ROOT).as_posix(),
                                "page_number": i,
                                "keyword_hits": ";".join(hits),
                                "candidate_line": line,
                                "review_status": "OCR_CANDIDATE_NOT_VERIFIED"
                            })

            except Exception as e:
                state = "OCR_TEXT_EXTRACTION_FAILED"
                err = f"{type(e).__name__}: {e}"

        basis, cp, sp, amb = (
            classify(pages)
            if pages
            else ("OCR_NOT_AVAILABLE", [], [], [])
        )
        ph = [
            i for i, t in enumerate(pages, 1)
            if match(t, PERIOD)
        ]

        status.append({
            "ticker": ticker,
            "period": period,
            "source_pdf": rel.as_posix(),
            "source_sha256": digest(src),
            "ocr_pdf": out.relative_to(ROOT).as_posix() if out.exists() else "",
            "ocr_text": txt.relative_to(ROOT).as_posix() if txt.exists() else "",
            "ocr_status": state,
            "page_count": len(pages),
            "pages_with_text": sum(bool(t.strip()) for t in pages),
            "total_text_characters": sum(len(t.strip()) for t in pages),
            "basis_candidate": basis,
            "consolidated_evidence_pages": ";".join(map(str, cp)),
            "separate_evidence_pages": ";".join(map(str, sp)),
            "ambiguous_basis_pages": ";".join(map(str, amb)),
            "period_2025q3_evidence_pages": ";".join(map(str, ph)),
            "numeric_metric_candidate_lines": sum(
                x["source_pdf"] == rel.as_posix() for x in metric_rows
            ),
            "error": err,
            "ocr_command_tail": tail
        })

        print(
            " ->", state, "|", basis,
            "| text chars:", sum(len(t.strip()) for t in pages)
        )

    Q_ROOT.mkdir(parents=True, exist_ok=True)

    save_csv(
        Q_ROOT / "financial_report_ocr_status.csv",
        status,
        list(dict.fromkeys(k for r in status for k in r))
    )
    save_csv(
        Q_ROOT / "financial_report_ocr_pages.csv",
        page_rows,
        [
            "ticker", "period", "source_pdf", "ocr_pdf",
            "page_number", "text_characters",
            "statement_section_candidates", "text"
        ]
    )
    save_csv(
        Q_ROOT / "financial_report_ocr_metric_candidates.csv",
        metric_rows,
        [
            "ticker", "period", "source_pdf", "ocr_pdf",
            "page_number", "keyword_hits", "candidate_line",
            "review_status"
        ]
    )

    print("\n===== OCR SUMMARY =====")
    print("OCR tạo mới:", sum(r["ocr_status"] == "OCR_CREATED" for r in status))
    print("Đã tồn tại:", sum(r["ocr_status"] == "ALREADY_OCR_EXISTS" for r in status))
    print(
        "Lỗi/khác:",
        sum(r["ocr_status"] not in ("OCR_CREATED", "ALREADY_OCR_EXISTS") for r in status)
    )
    print("Đã xuất 3 CSV trong outputs/quality.")
    print("PDF gốc không bị sửa.")

    return 0 if all(
        r["ocr_status"] in ("OCR_CREATED", "ALREADY_OCR_EXISTS")
        for r in status
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
