# -*- coding: utf-8 -*-
"""Conservative financial-statement reconciliation v2 for OCR'd bank reports.

Reads outputs/quality/financial_report_ocr_pages.csv and status.csv.
Writes reviewable candidate metrics and accounting checks. Never edits source PDFs,
OCR files, or existing research Parquet datasets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import unicodedata
from datetime import datetime, timezone
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
QUALITY = ROOT / "outputs" / "quality"
PAGES_CSV = QUALITY / "financial_report_ocr_pages.csv"
STATUS_CSV = QUALITY / "financial_report_ocr_status.csv"

# Financial amounts are normally printed in VND million. The expression deliberately
# ignores ungrouped short integers (e.g. note number 24) and dates in page headings.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\(\s*-?\d[\d,\. ]{4,}\s*\)|-?\d{1,3}(?:[,\.]\d{3})+(?:[\.,]\d+)?|-?\d{6,})(?![A-Za-z0-9])"
)

BALANCE_TITLE = (
    "statement of financial position",
    "balance sheet",
    "bao cao tinh hinh tai chinh",
)
INCOME_TITLE = (
    "statement of profit or loss",
    "income statement",
    "bao cao ket qua hoat dong",
)

ALIASES = {
    "total_assets": ("total assets", "tong tai san co", "tong tai san"),
    "total_liabilities": ("total liabilities", "tong no phai tra"),
    "total_equity": (
        "total shareholders equity",
        "total shareholders' equity",
        "total equity",
        "von va cac quy",
        "vonva cac up",
        "tong von chu so huu",
    ),
    "total_liabilities_and_equity": (
        "total liabilities and shareholders equity",
        "total liabilities and shareholders' equity",
        "tong no phai tra va von chu so huu",
        "tong no phai tra va von chu so",
        "tong no phattra va von chu so",
        "tong no phattra va von chu",
    ),
    "customer_deposits": ("deposits from customers", "tien gui cua khach hang"),
    "loan_provision": (
        "provision for loans to customers",
        "du phong rui ro cho vay khach hang",
    ),
    "net_interest_income": (
        "net interest and similar income",
        "thu nhap lai thuan",
        "tha nhap lai thuan",
        "nhap ai thuan",
        "nhaplai thuan",
    ),
    "profit_after_tax": ("profit after tax", "loi nhuan sau thue", "loi nhuan sau thud"),
    "non_controlling_interests": ("non-controlling interests", "loi ich cua co dong khong kiem soat"),
    "parent_profit": (
        "net profit contributed to the bank's shareholders",
        "net profit contributed to the banks shareholders",
        "profit attributable to owners of the parent",
        "profit attributable to the parent",
        "loi nhuan sau thue thuoc ve co dong cong ty me",
        "loi nhuan thuoc ve ngan hang",
    ),
    "profit_before_tax": ("profit before tax", "tong loi nhuan truoc thue"),
}

METRIC_NAMES = {
    "total_assets": "Total assets",
    "total_liabilities": "Total liabilities",
    "total_equity": "Total equity (including NCI where reported)",
    "total_liabilities_and_equity": "Total liabilities and equity",
    "net_customer_loans": "Net loans to customers",
    "gross_customer_loans": "Gross loans to customers",
    "loan_provision": "Provision for loans to customers",
    "customer_deposits": "Customer deposits",
    "net_interest_income": "Net interest income",
    "profit_after_tax": "Profit after tax (total)",
    "non_controlling_interests": "Non-controlling interests attribution (signed line as printed)",
    "parent_profit": "Profit attributable to bank/parent shareholders",
    "profit_before_tax": "Profit before tax",
}


@dataclass
class Page:
    ticker: str
    period: str
    source_pdf: str
    page_number: int
    text: str
    ocr_pdf: str = ""


@dataclass
class RowHit:
    page_number: int
    raw_line: str
    amounts: list[int]
    amount_tokens: list[str]
    line_index: int


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def contains_alias(text: str, aliases: Iterable[str]) -> bool:
    normalized = fold(text)
    return any(fold(alias) in normalized for alias in aliases)


def amount_tokens(text: str) -> list[str]:
    return [m.group(0).strip() for m in NUMBER_RE.finditer(text or "")]


def parse_amount(token: str) -> int | None:
    raw = token.strip().replace(" ", "")
    negative = raw.startswith("(") and raw.endswith(")")
    if raw.startswith("(") and raw.endswith(")"):
        raw = raw[1:-1]
    if raw.startswith("-"):
        negative = True
        raw = raw[1:]
    # VND-million statement values use comma/dot as thousands separators.
    digits = re.sub(r"[^0-9]", "", raw)
    if not digits:
        return None
    value = int(digits)
    return -value if negative else value


def extract_amounts(text: str) -> tuple[list[str], list[int]]:
    toks = amount_tokens(text)
    vals = [v for v in (parse_amount(t) for t in toks) if v is not None]
    return toks, vals


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}. Hãy chạy OCR trước.")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pages(path: Path) -> list[Page]:
    records = read_csv(path)
    pages = []
    for r in records:
        try:
            n = int(float(r.get("page_number", "0")))
        except (TypeError, ValueError):
            continue
        if not n:
            continue
        pages.append(Page(
            ticker=(r.get("ticker") or "").upper(),
            period=r.get("period") or "",
            source_pdf=r.get("source_pdf") or "",
            page_number=n,
            text=r.get("text") or "",
            ocr_pdf=r.get("ocr_pdf") or "",
        ))
    return pages


def detect_statement_pages(pages: list[Page]) -> tuple[list[Page], list[Page]]:
    """Find the first primary balance and income statement sections.

    Later notes often repeat phrases such as "statement of financial position";
    only the first true statement block is used. This avoids extracting note tables
    as if they were face statements.
    """
    ordered = sorted(pages, key=lambda p: p.page_number)
    balance_start = next(
        (p for p in ordered if contains_alias(p.text, BALANCE_TITLE)
         and ("as at 30 september 2025" in fold(p.text)
              or "tai ngay 30/09/2025" in fold(p.text)
              or "tai ngay 30 thang 09 nam 2025" in fold(p.text)
              or "b02a/tctd" in fold(p.text))
         and len(extract_amounts(p.text)[1]) >= 2),
        None,
    )
    # Do not mistake the table of contents for the actual profit/loss statement.
    income_candidates = [p for p in ordered if contains_alias(p.text, INCOME_TITLE)]
    income_start = next((p for p in income_candidates if (
        "net interest" in fold(p.text) or "thu nhap" in fold(p.text)
    ) and len(amount_tokens(p.text)) >= 4), None)

    balance_pages: list[Page] = []
    if balance_start:
        balance_pages.append(balance_start)
        next_page = next((p for p in ordered if p.page_number == balance_start.page_number + 1), None)
        if next_page:
            n = fold(next_page.text)
            # The second page usually contains liabilities and equity. Do not include
            # off-balance items, cash flow pages, or later notes.
            if ("liabilities" in n or "no phai tra" in n or "von chu so huu" in n
                    or "shareholders' equity" in n or "von va cac quy" in n):
                balance_pages.append(next_page)

    income_pages = [income_start] if income_start else []
    return balance_pages, income_pages


def find_rows(page: Page, aliases: Iterable[str], max_span: int = 3) -> list[RowHit]:
    """Find a metric only on its own line, with a few explicit wrapped-label rules.

    Older loose window matching accidentally attached the next row's values to a
    label-only line (notably BID assets and TCB parent profit). The stricter logic
    avoids that: same-line amounts are preferred; only known wrapped labels are joined.
    """
    lines = [re.sub(r"\s+", " ", x).strip() for x in page.text.splitlines()]
    aliases = tuple(aliases)
    hits: list[RowHit] = []
    allowed_wrapped = {
        "net interest and similar income": (("net interest and similar",), ("income",)),
        "net profit contributed to the bank's shareholders": (("net profit contributed to the",), ("bank's shareholders", "banks shareholders")),
        "total liabilities and shareholders equity": (("total liabilities and shareholders",), ("equity",)),
    }
    for i, line in enumerate(lines):
        if not line:
            continue
        if contains_alias(line, aliases):
            toks, vals = extract_amounts(line)
            if vals:
                hits.append(RowHit(page.page_number, line, vals, toks, i))
                continue
            # Explicit two-line continuation only, never arbitrary next-line joining.
            for alias_key, (starts, continuations) in allowed_wrapped.items():
                if any(fold(a) in fold(line) for a in aliases) and any(x in fold(line) for x in starts):
                    if i + 1 < len(lines) and any(x in fold(lines[i + 1]) for x in continuations):
                        joined = line + " " + lines[i + 1]
                        toks, vals = extract_amounts(joined)
                        if vals:
                            hits.append(RowHit(page.page_number, joined, vals, toks, i))
                            break
        else:
            # For wrapped labels where the complete alias is split across lines,
            # accept only an explicit known continuation pattern.
            f = fold(line)
            if "net interest and similar" in f and i + 1 < len(lines) and fold(lines[i + 1]).startswith("income"):
                joined = line + " " + lines[i + 1]
                if contains_alias(joined, aliases):
                    toks, vals = extract_amounts(joined)
                    if vals:
                        hits.append(RowHit(page.page_number, joined, vals, toks, i))
            if "total liabilities and shareholders" in f and i + 1 < len(lines) and fold(lines[i + 1]).startswith("equity"):
                joined = line + " " + lines[i + 1]
                if contains_alias(joined, aliases):
                    toks, vals = extract_amounts(joined)
                    if vals:
                        hits.append(RowHit(page.page_number, joined, vals, toks, i))
            if "bank's shareholders" in f and i > 0 and "net profit contributed to the" in fold(lines[i - 1]):
                joined = lines[i - 1] + " " + line
                if contains_alias(joined, aliases):
                    toks, vals = extract_amounts(joined)
                    if vals:
                        hits.append(RowHit(page.page_number, joined, vals, toks, i - 1))
    # Deduplicate repeated wrapped-line hits.
    unique: list[RowHit] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for hit in hits:
        key = (hit.line_index, tuple(hit.amounts))
        if key not in seen:
            unique.append(hit)
            seen.add(key)
    return unique

def select_two_column_amounts(hit: RowHit) -> tuple[int | None, int | None, str]:
    if len(hit.amounts) >= 2:
        return hit.amounts[-2], hit.amounts[-1], "LAST_TWO_AMOUNT_TOKENS"
    if len(hit.amounts) == 1:
        return hit.amounts[0], None, "ONE_AMOUNT_TOKEN_ONLY"
    return None, None, "NO_AMOUNT_TOKEN"


def income_columns(hit: RowHit) -> dict[str, int | None]:
    vals = hit.amounts
    if len(vals) >= 4:
        vals = vals[-4:]
        return {
            "q3_2025": vals[0],
            "q3_2024": vals[1],
            "ytd_9m_2025": vals[2],
            "ytd_9m_2024": vals[3],
            "column_parse": "FOUR_PERIOD_COLUMNS",
        }
    if len(vals) == 2:
        # A 4-column interim income statement can lose middle OCR cells.
        # Two remaining numbers do not reveal their original column positions.
        # Never assume token 1 = Q3/2025 and token 2 = 9M/2025.
        return {
            "q3_2025": None,
            "q3_2024": None,
            "ytd_9m_2025": None,
            "ytd_9m_2024": None,
            "column_parse": "TWO_TOKENS_AMBIGUOUS_COLUMN_ALIGNMENT",
        }
    if len(vals) == 3:
        return {
            "q3_2025": None,
            "q3_2024": None,
            "ytd_9m_2025": vals[-2],
            "ytd_9m_2024": vals[-1],
            "column_parse": "THREE_TOKENS_AMBIGUOUS_FIRST_OMITTED",
        }
    if len(vals) == 1:
        return {
            "q3_2025": vals[0],
            "q3_2024": None,
            "ytd_9m_2025": None,
            "ytd_9m_2024": None,
            "column_parse": "ONE_VALUE_AMBIGUOUS_SCOPE",
        }
    return {
        "q3_2025": None, "q3_2024": None,
        "ytd_9m_2025": None, "ytd_9m_2024": None,
        "column_parse": "NO_VALUES",
    }


def choose_basis(pages: list[Page], status_map: dict[tuple[str, str], dict[str, str]]) -> str:
    # Prefer the detailed OCR status, but confirm it against the statement title too.
    first = pages[0] if pages else None
    if not first:
        return "UNKNOWN"
    stat = status_map.get((first.ticker, first.source_pdf), {})
    candidate = (stat.get("basis_candidate") or "").upper()
    text = " ".join(p.text for p in pages[:8])
    norm = fold(text)
    has_con = "consolidated" in norm or "hop nhat" in norm
    has_sep = "separate" in norm or "rieng le" in norm
    if "CONSOLIDATED_EVIDENCE" in candidate and has_con and not has_sep:
        return "CONSOLIDATED"
    if "SEPARATE_EVIDENCE" in candidate and has_sep and not has_con:
        return "SEPARATE"
    if "CONSOLIDATED_EVIDENCE" in candidate:
        return "CONSOLIDATED"
    if "SEPARATE_EVIDENCE" in candidate:
        return "SEPARATE"
    if has_con and not has_sep:
        return "CONSOLIDATED"
    if has_sep and not has_con:
        return "SEPARATE"
    return "UNKNOWN_REVIEW"


def has_malformed_numeric_grouping(text: str) -> bool:
    """Detect common OCR number corruption: mixed separators, malformed groups,
    dangling separators, or long amounts with all grouping marks lost.
    This is intentionally conservative; it can require manual review but does not
    attempt to repair any number.
    """
    patterns = (
        r"\b\d{1,3}[,.]\d{4,}\b",                 # e.g. 19,652687
        r"\b\d{1,3}\.\d{3},\d{3}\b",          # e.g. 43.359,635
        r"\b\d{1,3},\d{3}\.\d{3}\b",          # mixed separators
        r"\d[,.]\s+[A-Za-zÀ-ỹ]",                    # e.g. 4,780, Sổ
        r"(?<![\d,.])\d{7,}(?![\d,.])",             # long VND amount with separators lost
    )
    return any(re.search(p, text or "") for p in patterns)


def metric_record(page: Page, basis: str, code: str, hit: RowHit, statement: str) -> dict[str, object]:
    malformed = has_malformed_numeric_grouping(hit.raw_line)
    record: dict[str, object] = {
        "ticker": page.ticker,
        "period": page.period,
        "report_basis": basis,
        "statement_type": statement,
        "metric_code": code,
        "metric_name": METRIC_NAMES.get(code, code),
        "unit": "VND_MILLION_CANDIDATE",
        "source_pdf": page.source_pdf,
        "source_page": page.page_number,
        "raw_line": hit.raw_line,
        "amount_tokens": " | ".join(hit.amount_tokens),
        "amounts_parsed": " | ".join(str(x) for x in hit.amounts),
        "extraction_status": "OCR_CANDIDATE_NOT_VERIFIED",
        "extraction_method": "KEYWORD_ROW_AND_POSITIONAL_AMOUNT_PARSE",
        "review_note": "Đối chiếu PDF gốc trước khi chấp nhận; không tự ghi vào dataset chính.",
    }
    if statement == "BALANCE_SHEET":
        current, comparative, method = select_two_column_amounts(hit)
        if malformed:
            current, comparative, method = None, None, "MALFORMED_NUMBER_GROUPING_MANUAL_REVIEW"
        record.update({
            "period_scope": "AS_OF_2025-09-30",
            "value": current,
            "comparative_period": "2024-12-31",
            "comparative_value": comparative,
            "column_parse": method,
        })
    else:
        cols = income_columns(hit)
        if malformed or cols.get("column_parse") in (
            "THREE_TOKENS_AMBIGUOUS_FIRST_OMITTED",
            "TWO_TOKENS_AMBIGUOUS_COLUMN_ALIGNMENT",
        ):
            cols = {
                "q3_2025": None, "q3_2024": None,
                "ytd_9m_2025": None, "ytd_9m_2024": None,
                "column_parse": "MALFORMED_OR_AMBIGUOUS_NUMERIC_ROW_MANUAL_REVIEW",
            }
        record.update({
            "period_scope": "Q3_STANDALONE_AND_9M_YTD",
            "value": cols["q3_2025"],
            "comparative_period": "Q3_2024",
            "comparative_value": cols["q3_2024"],
            "q3_2025": cols["q3_2025"],
            "q3_2024": cols["q3_2024"],
            "ytd_9m_2025": cols["ytd_9m_2025"],
            "ytd_9m_2024": cols["ytd_9m_2024"],
            "column_parse": cols["column_parse"],
        })
    if malformed or (statement == "INCOME_STATEMENT" and record.get("column_parse") == "MALFORMED_OR_AMBIGUOUS_NUMERIC_ROW_MANUAL_REVIEW"):
        record["extraction_status"] = "MANUAL_REVIEW_REQUIRED_AMBIGUOUS_OCR_ROW"
        record["review_note"] = "Định dạng/số lượng chữ số OCR không đáng tin cậy; giá trị số không được chấp nhận tự động."
    return record

def get_first(metrics: list[dict[str, object]], ticker: str, basis: str, code: str,
              source_pdf: str = "") -> dict[str, object] | None:
    return next((m for m in metrics
                 if m["ticker"] == ticker and m["report_basis"] == basis
                 and m["metric_code"] == code
                 and (not source_pdf or m.get("source_pdf") == source_pdf)), None)


def to_int(x: object) -> int | None:
    if x is None or x == "":
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def add_check(checks: list[dict[str, object]], ticker: str, basis: str, code: str,
              status: str, observed: object, expected: object, diff: object,
              detail: str, evidence: str = "", source_pdf: str = "",
              period: str = "2025Q3") -> None:
    checks.append({
        "ticker": ticker,
        "period": period,
        "report_basis": basis,
        "source_pdf": source_pdf,
        "check_code": code,
        "check_status": status,
        "observed_value": observed,
        "expected_value": expected,
        "difference": diff,
        "detail": detail,
        "evidence": evidence,
    })


def reconcile(metrics: list[dict[str, object]], period: str = "2025Q3") -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []
    docs = sorted({(str(m["ticker"]), str(m["report_basis"]), str(m.get("source_pdf", "")))
                   for m in metrics})
    for ticker, basis, source_pdf in docs:
        if basis not in ("CONSOLIDATED", "SEPARATE"):
            continue
        a = get_first(metrics, ticker, basis, "total_assets", source_pdf)
        l = get_first(metrics, ticker, basis, "total_liabilities", source_pdf)
        e = get_first(metrics, ticker, basis, "total_equity", source_pdf)
        le = get_first(metrics, ticker, basis, "total_liabilities_and_equity", source_pdf)
        av, lv, ev = (to_int(x.get("value")) if x else None for x in (a, l, e))
        lev = to_int(le.get("value")) if le else None

        if av is not None and lv is not None and ev is not None:
            delta = av - (lv + ev)
            status = "PASS" if delta == 0 else "FAIL_REVIEW_OCR_OR_BASIS"
            if a and a.get("extraction_status") == "LOW_CONFIDENCE_LAYOUT_FALLBACK" and status == "PASS":
                status = "PASS_ARITHMETIC_BUT_ASSET_VALUE_LOW_CONFIDENCE"
            add_check(checks, ticker, basis, "BALANCE_SHEET_ACCOUNTING_EQUATION", status,
                      av, lv + ev, delta,
                      "Tổng tài sản so với tổng nợ phải trả + tổng vốn chủ sở hữu.",
                      ";".join(str(x.get("source_page")) for x in (a,l,e) if x), source_pdf, period)
        elif av is not None and lev is not None:
            delta = av - lev
            status = "PASS_TOTALS_MATCH_BUT_LIABILITIES_NOT_SEPARATELY_REPORTED" if delta == 0 else "FAIL_REVIEW_OCR"
            add_check(checks, ticker, basis, "ASSETS_VS_LIABILITIES_AND_EQUITY_TOTAL", status,
                      av, lev, delta,
                      "So sánh tổng tài sản với dòng tổng nợ phải trả và vốn chủ sở hữu; không suy diễn nợ phải trả riêng.",
                      ";".join(str(x.get("source_page")) for x in (a,le) if x), source_pdf, period)
        else:
            add_check(checks, ticker, basis, "BALANCE_SHEET_ACCOUNTING_EQUATION", "INSUFFICIENT_DATA",
                      av, None, None,
                      "Thiếu một hoặc nhiều dòng tổng trực tiếp; cần kiểm tra PDF gốc.", source_pdf=source_pdf, period=period)

        # Customer-loan line convention: first matching row is net balance; second is gross.
        net = get_first(metrics, ticker, basis, "net_customer_loans", source_pdf)
        gross = get_first(metrics, ticker, basis, "gross_customer_loans", source_pdf)
        prov = get_first(metrics, ticker, basis, "loan_provision", source_pdf)
        nv, gv, pv = (to_int(x.get("value")) if x else None for x in (net,gross,prov))
        if nv is not None and gv is not None and pv is not None:
            delta = nv - (gv + pv)
            # Allow at most 1 VND million rounding difference; OCR value mismatches remain review.
            status = "PASS" if abs(delta) <= 1 else "FAIL_REVIEW_OCR"
            add_check(checks, ticker, basis, "NET_LOANS_EQUALS_GROSS_PLUS_PROVISION", status,
                      nv, gv + pv, delta,
                      "Kiểm tra cho vay khách hàng ròng = cho vay gộp + dự phòng (dự phòng có dấu âm).",
                      ";".join(str(x.get("source_page")) for x in (net,gross,prov) if x), source_pdf, period)
        else:
            add_check(checks, ticker, basis, "NET_LOANS_EQUALS_GROSS_PLUS_PROVISION", "INSUFFICIENT_DATA",
                      nv, None if gv is None or pv is None else gv+pv, None,
                      "Không trích xuất đủ ba dòng net/gross/provision; không tự bù giá trị.", source_pdf=source_pdf, period=period)

        # Profit attribution check only where all three source rows exist.
        pat = get_first(metrics, ticker, basis, "profit_after_tax", source_pdf)
        nci = get_first(metrics, ticker, basis, "non_controlling_interests", source_pdf)
        parent = get_first(metrics, ticker, basis, "parent_profit", source_pdf)
        if pat and nci and parent:
            for scope in ("q3_2025", "ytd_9m_2025"):
                pval, nval, parentval = (to_int(x.get(scope)) for x in (pat,nci,parent))
                if pval is None or nval is None or parentval is None:
                    continue
                # Financial statements display NCI as a deduction; parent = total PAT + signed NCI.
                delta = parentval - (pval + nval)
                status = "PASS" if abs(delta) <= 1 else "FAIL_REVIEW_OCR_OR_COLUMN_ALIGNMENT"
                add_check(checks, ticker, basis, f"PAT_ATTRIBUTION_{scope.upper()}", status,
                          parentval, pval+nval, delta,
                          "Lợi nhuận thuộc cổ đông ngân hàng = tổng lợi nhuận sau thuế + dòng NCI có dấu như báo cáo.",
                          ";".join(str(x.get("source_page")) for x in (pat,nci,parent) if x), source_pdf, period)
        elif basis == "CONSOLIDATED":
            add_check(checks, ticker, basis, "PAT_ATTRIBUTION", "INSUFFICIENT_DATA",
                      None, None, None,
                      "Thiếu dòng lợi nhuận sau thuế, NCI hoặc lợi nhuận thuộc cổ đông ngân hàng.", source_pdf=source_pdf, period=period)

    return checks


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_metrics_long(metrics: list[dict[str, object]]) -> list[dict[str, object]]:
    """Explode Q3 and YTD values into one observation per metric and time scope."""
    rows: list[dict[str, object]] = []
    for m in metrics:
        base = {
            "ticker": m.get("ticker"), "fiscal_period": m.get("period"),
            "report_basis": m.get("report_basis"), "statement_type": m.get("statement_type"),
            "metric_code": m.get("metric_code"), "metric_name": m.get("metric_name"),
            "unit": m.get("unit"), "source_pdf": m.get("source_pdf"),
            "source_page": m.get("source_page"), "raw_line": m.get("raw_line"),
            "extraction_status": m.get("extraction_status"),
            "column_parse": m.get("column_parse"),
        }
        if m.get("statement_type") == "BALANCE_SHEET":
            if m.get("value") not in (None, ""):
                rows.append({**base, "period_scope": "AS_OF_2025-09-30", "value": m.get("value")})
            if m.get("comparative_value") not in (None, ""):
                rows.append({**base, "period_scope": "AS_OF_2024-12-31_COMPARATIVE", "value": m.get("comparative_value")})
        else:
            for scope, field in (("Q3_STANDALONE_2025", "q3_2025"), ("YTD_9M_2025", "ytd_9m_2025")):
                if m.get(field) not in (None, ""):
                    rows.append({**base, "period_scope": scope, "value": m.get(field)})
    return rows


def build_review_queue(metrics: list[dict[str, object]], checks: list[dict[str, object]]) -> list[dict[str, object]]:
    queue: list[dict[str, object]] = []
    for m in metrics:
        status = str(m.get("extraction_status", ""))
        # Every metric is still an OCR candidate until a reviewer compares it
        # with the original statement. Include even normally parsed rows here.
        queue.append({
            "item_type": "METRIC_CANDIDATE", "ticker": m.get("ticker"),
            "report_basis": m.get("report_basis"), "item_code": m.get("metric_code"),
            "status": status, "source_pdf": m.get("source_pdf"),
            "source_page": m.get("source_page"), "raw_evidence": m.get("raw_line"),
            "review_action": (m.get("review_note") or
                              "Đối chiếu dòng này với trang PDF gốc trước khi sử dụng."),
        })
    for c in checks:
        if not str(c.get("check_status", "")).startswith("PASS"):
            queue.append({
                "item_type": "RECONCILIATION_CHECK", "ticker": c.get("ticker"),
                "report_basis": c.get("report_basis"), "item_code": c.get("check_code"),
                "status": c.get("check_status"), "source_pdf": c.get("source_pdf", ""),
                "source_page": c.get("evidence"), "raw_evidence": c.get("detail"),
                "review_action": "Kiểm tra PDF gốc và đối chiếu dữ liệu nguồn trước khi chấp nhận.",
            })
    return queue


def build_document_summary(doc_summary: list[dict[str, str]], metrics: list[dict[str, object]],
                           checks: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for doc in doc_summary:
        ticker, basis = doc["ticker"], doc["basis"]
        mm = [m for m in metrics if m.get("ticker") == ticker and m.get("report_basis") == basis and m.get("source_pdf") == doc["source_pdf"]]
        cc = [c for c in checks if c.get("ticker") == ticker and c.get("report_basis") == basis
              and c.get("source_pdf", "") == doc["source_pdf"]]
        out.append({
            **doc,
            "metric_candidate_count": len(mm),
            "manual_review_metric_count": sum(m.get("extraction_status") == "MANUAL_REVIEW_REQUIRED_AMBIGUOUS_OCR_ROW" for m in mm),
            "low_confidence_metric_count": sum(m.get("extraction_status") == "LOW_CONFIDENCE_LAYOUT_FALLBACK" for m in mm),
            "check_pass_count": sum(str(c.get("check_status", "")).startswith("PASS") for c in cc),
            "check_fail_count": sum(str(c.get("check_status", "")).startswith("FAIL") for c in cc),
            "check_insufficient_count": sum(c.get("check_status") == "INSUFFICIENT_DATA" for c in cc),
            "production_ready": "NOT_PRODUCTION_READY_REQUIRES_SOURCE_REVIEW",
        })
    return out


def build_report(metrics: list[dict[str, object]], checks: list[dict[str, object]], doc_count: int) -> str:
    lines = [
        "FINANCIAL STATEMENT RECONCILIATION REPORT",
        f"Documents processed: {doc_count}",
        f"Metric rows extracted: {len(metrics)}",
        f"Accounting checks: {len(checks)}",
        "",
        "IMPORTANT: All extracted amounts remain OCR candidates. This report does not approve data for production Parquet.",
        "",
        "CHECK RESULTS",
    ]
    for c in checks:
        lines.append(
            f"- {c['ticker']} {c['report_basis']} | {c['check_code']} | {c['check_status']} | "
            f"observed={c['observed_value']} expected={c['expected_value']} diff={c['difference']}"
        )
        lines.append(f"  {c['detail']}")
    lines += ["", "METRIC CANDIDATES"]
    for m in metrics:
        val = m.get("value")
        ytd = m.get("ytd_9m_2025", "")
        lines.append(
            f"- {m['ticker']} {m['report_basis']} | {m['metric_code']} | "
            f"Q3/as-of={val} | YTD9M={ytd} | page={m['source_page']}"
        )
        lines.append(f"  {m['raw_line']}")
    return "\n".join(lines) + "\n"



def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(output_dir: Path, input_dir: Path, tickers: list[str] | None,
                   period: str, metrics: list[dict[str, object]],
                   checks: list[dict[str, object]]) -> None:
    pages_file = input_dir / "financial_report_ocr_pages.csv"
    status_file = input_dir / "financial_report_ocr_status.csv"
    statuses = defaultdict(int)
    for metric in metrics:
        statuses[str(metric.get("extraction_status", "UNKNOWN"))] += 1
    check_statuses = defaultdict(int)
    for check in checks:
        check_statuses[str(check.get("check_status", "UNKNOWN"))] += 1
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "period": period,
        "tickers_filter": [x.upper() for x in tickers] if tickers else None,
        "inputs": {
            "financial_report_ocr_pages.csv": {"sha256": file_sha256(pages_file), "rows": sum(1 for _ in read_csv(pages_file))},
            "financial_report_ocr_status.csv": ({"sha256": file_sha256(status_file), "rows": sum(1 for _ in read_csv(status_file))}
                                                    if status_file.exists() else None),
        },
        "documents_processed": len({(m.get("ticker"), m.get("source_pdf")) for m in metrics}),
        "metric_candidate_rows": len(metrics),
        "metric_status_counts": dict(statuses),
        "reconciliation_check_rows": len(checks),
        "check_status_counts": dict(check_statuses),
        "production_approval": "NOT_GRANTED_SOURCE_REVIEW_REQUIRED",
        "source_pdfs_modified": False,
        "ocr_csv_inputs_modified": False,
        "existing_parquet_modified": False,
    }
    (output_dir / "financial_statement_reconciliation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run(input_dir: Path = QUALITY, output_dir: Path = QUALITY,
        tickers: list[str] | None = None, period: str = "2025Q3") -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    pages_csv = input_dir / "financial_report_ocr_pages.csv"
    status_csv = input_dir / "financial_report_ocr_status.csv"
    pages = load_pages(pages_csv)
    status_rows = read_csv(status_csv) if status_csv.exists() else []
    status_map = {(r.get("ticker", "").upper(), r.get("source_pdf", "")): r for r in status_rows}

    by_doc: dict[tuple[str, str], list[Page]] = defaultdict(list)
    for p in pages:
        if p.period != period:
            continue
        if tickers and p.ticker not in {x.upper() for x in tickers}:
            continue
        by_doc[(p.ticker, p.source_pdf)].append(p)

    metrics: list[dict[str, object]] = []
    doc_summary: list[dict[str, str]] = []
    for (ticker, source_pdf), doc_pages in sorted(by_doc.items()):
        doc_pages = sorted(doc_pages, key=lambda p: p.page_number)
        basis = choose_basis(doc_pages, status_map)
        bal_pages, inc_pages = detect_statement_pages(doc_pages)
        doc_summary.append({"ticker": ticker, "source_pdf": source_pdf, "basis": basis,
                            "balance_pages": ";".join(str(p.page_number) for p in bal_pages),
                            "income_pages": ";".join(str(p.page_number) for p in inc_pages)})

        # Balance-sheet rows.
        for code in ("total_assets", "total_liabilities", "total_equity", "total_liabilities_and_equity", "customer_deposits", "loan_provision"):
            hits = []
            for page in bal_pages:
                hits.extend(find_rows(page, ALIASES[code]))
            # Do not interpret TOTAL LIABILITIES AND EQUITY as total equity.
            if code == "total_equity":
                hits = [h for h in hits if "total liabilities and" not in fold(h.raw_line)]
            if hits:
                hit = hits[0]
                metrics.append(metric_record(next(p for p in bal_pages if p.page_number == hit.page_number), basis, code, hit, "BALANCE_SHEET"))
            elif code == "total_assets" and bal_pages:
                # Only use this fallback for the English TCB scan where the table
                # layout places a clearly identifiable TOTAL ASSETS row at page end.
                page = bal_pages[0]
                toks, vals = extract_amounts(page.text)
                if len(vals) >= 2 and "total assets" in fold(page.text) and "vnd million" in fold(page.text):
                    tail_vals = vals[-2:]
                    fallback = RowHit(page.page_number, "[PAGE-TAIL FALLBACK] " + page.text[-240:].replace("\n", " "), tail_vals, toks[-2:], 10**9)
                    row = metric_record(page, basis, code, fallback, "BALANCE_SHEET")
                    if row["extraction_status"] == "OCR_CANDIDATE_NOT_VERIFIED":
                        row["extraction_status"] = "LOW_CONFIDENCE_LAYOUT_FALLBACK"
                    row["extraction_method"] = "LAST_TWO_NUMERIC_AMOUNTS_ON_ENGLISH_BALANCE_PAGE"
                    row["review_note"] = "OCR đã tách nhãn khỏi cột số; bắt buộc kiểm tra trang PDF gốc."
                    metrics.append(row)
            elif code == "total_liabilities_and_equity" and bal_pages:
                # BID's scanned separate report has a badly OCR'd last total label;
                # preserve the last row as a low-confidence total candidate only.
                page = bal_pages[-1]
                if ("no phai tra" in fold(page.text) or "liabilities" in fold(page.text)
                        or "von chu so huu" in fold(page.text)):
                    lines = [x.strip() for x in page.text.splitlines() if x.strip()]
                    if lines:
                        last = lines[-1]
                        toks, vals = extract_amounts(last)
                        if len(vals) >= 2:
                            fallback = RowHit(page.page_number, "[LAST-LINE FALLBACK] " + last, vals[-2:], toks[-2:], 10**9)
                            row = metric_record(page, basis, code, fallback, "BALANCE_SHEET")
                            if row["extraction_status"] == "OCR_CANDIDATE_NOT_VERIFIED":
                                row["extraction_status"] = "LOW_CONFIDENCE_LAYOUT_FALLBACK"
                            row["extraction_method"] = "LAST_LINE_TOTAL_CANDIDATE"
                            row["review_note"] = "Nhãn tổng bị OCR sai; chỉ dùng làm ứng viên cần kiểm tra thủ công."
                            metrics.append(row)

        # Customer loans appear as net amount and a detailed gross sub-row.
        loan_hits = []
        for page in bal_pages:
            for h in find_rows(page, ("loans to customers", "cho vay khach hang")):
                norm = fold(h.raw_line)
                if "provision" in norm or "du phong" in norm:
                    continue
                if any(abs(x) >= 10**6 for x in h.amounts):
                    loan_hits.append((page, h))
        # Deduplicate repeated snippets beginning on adjacent lines.
        dedup = []
        seen = set()
        for page, h in sorted(loan_hits, key=lambda x: (x[0].page_number, x[1].line_index)):
            k = (page.page_number, tuple(h.amounts[-2:]))
            if k not in seen:
                dedup.append((page, h)); seen.add(k)
        if dedup:
            page, hit = dedup[0]
            if len(hit.amounts) >= 2:
                metrics.append(metric_record(page, basis, "net_customer_loans", hit, "BALANCE_SHEET"))
        if len(dedup) > 1:
            page, hit = dedup[1]
            if len(hit.amounts) >= 2:
                metrics.append(metric_record(page, basis, "gross_customer_loans", hit, "BALANCE_SHEET"))

        # Income statement rows. The printed 4-column convention is Q3'25, Q3'24, 9M'25, 9M'24.
        for code in ("net_interest_income", "profit_after_tax", "non_controlling_interests", "parent_profit", "profit_before_tax"):
            hits = []
            for page in inc_pages:
                hits.extend(find_rows(page, ALIASES[code], max_span=3))
            if hits:
                hit = hits[0]
                metrics.append(metric_record(next(p for p in inc_pages if p.page_number == hit.page_number), basis, code, hit, "INCOME_STATEMENT"))

    checks = reconcile(metrics, period=period)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = [
        "ticker", "period", "report_basis", "statement_type", "metric_code", "metric_name",
        "unit", "period_scope", "value", "comparative_period", "comparative_value",
        "q3_2025", "q3_2024", "ytd_9m_2025", "ytd_9m_2024", "column_parse",
        "source_pdf", "source_page", "raw_line", "amount_tokens", "amounts_parsed",
        "extraction_status", "extraction_method", "review_note"
    ]
    check_cols = ["ticker", "period", "report_basis", "source_pdf", "check_code", "check_status",
                  "observed_value", "expected_value", "difference", "detail", "evidence"]
    write_csv(output_dir / "financial_statement_metrics_candidates.csv", metrics, metric_cols)
    write_csv(output_dir / "financial_statement_metrics_long.csv", build_metrics_long(metrics))
    write_csv(output_dir / "financial_statement_reconciliation_checks.csv", checks, check_cols)
    write_csv(output_dir / "financial_statement_document_map.csv", doc_summary)
    write_csv(output_dir / "financial_statement_reconciliation_summary.csv",
              build_document_summary(doc_summary, metrics, checks))
    write_csv(output_dir / "financial_statement_review_queue.csv",
              build_review_queue(metrics, checks))
    report_path = output_dir / "financial_statement_reconciliation_report.txt"
    report_path.write_text(build_report(metrics, checks, len(by_doc)), encoding="utf-8")
    write_manifest(output_dir, input_dir, tickers, period, metrics, checks)
    return metrics, checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile OCR-extracted financial statements; read-only on source data.")
    parser.add_argument("--input-dir", type=Path, default=QUALITY)
    parser.add_argument("--output-dir", type=Path, default=QUALITY / "reconciliation_v2")
    parser.add_argument("--tickers", nargs="+", default=["BID", "TCB"])
    parser.add_argument("--period", default="2025Q3")
    args = parser.parse_args()
    if args.period != "2025Q3":
        parser.error("Phiên bản hiện tại chỉ hỗ trợ kỳ 2025Q3; không dùng cho kỳ khác.")
    try:
        metrics, checks = run(args.input_dir, args.output_dir, args.tickers, args.period)
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")
        return 1
    exact_pass = sum(c["check_status"] == "PASS" for c in checks)
    qualified_pass = sum(str(c["check_status"]).startswith("PASS_") for c in checks)
    failed = sum(str(c["check_status"]).startswith("FAIL") for c in checks)
    insufficient = sum(c["check_status"] == "INSUFFICIENT_DATA" for c in checks)
    print("===== FINANCIAL STATEMENT RECONCILIATION =====")
    print("Documents:", len({m["source_pdf"] for m in metrics}))
    print("Metric candidates:", len(metrics))
    print(f"Checks: {len(checks)} | EXACT_PASS={exact_pass} | QUALIFIED_PASS={qualified_pass} | FAIL={failed} | INSUFFICIENT={insufficient}")
    print("Outputs:")
    print(" -", args.output_dir / "financial_statement_metrics_candidates.csv")
    print(" -", args.output_dir / "financial_statement_metrics_long.csv")
    print(" -", args.output_dir / "financial_statement_reconciliation_checks.csv")
    print(" -", args.output_dir / "financial_statement_document_map.csv")
    print(" -", args.output_dir / "financial_statement_reconciliation_summary.csv")
    print(" -", args.output_dir / "financial_statement_review_queue.csv")
    print(" -", args.output_dir / "financial_statement_reconciliation_report.txt")
    print(" -", args.output_dir / "financial_statement_reconciliation_manifest.json")
    print("No source PDFs, OCR files, or existing Parquet datasets were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
