"""Official IR financial-report discovery and PDF downloader.

This module is deliberately separate from fundamentals.py:
- It only discovers/downloads original PDF documents from configured official IR pages.
- It never changes existing Parquet datasets or assigns an announce/available date as verified.
- Every downloaded file is checked for a PDF signature and recorded with URL + SHA-256.

Run from the project root through download_financial_reports.py.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import html as html_lib
import json
import logging
import re
import time
import unicodedata
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import parse_qsl, urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.paths import ROOT_DIR

LOGGER = logging.getLogger("financial_report_collector")

USER_AGENT = "NCKH-FinancialReportCollector/1.0"
DEFAULT_TIMEOUT = 30
DEFAULT_MAX_FILE_BYTES = 60 * 1024 * 1024


@dataclass(frozen=True)
class LinkRecord:
    url: str
    label: str
    context: str
    page_url: str


@dataclass
class DownloadRecord:
    ticker: str
    requested_period: str
    detected_period: str
    report_title: str
    report_basis: str
    document_type: str
    published_date: str
    source_page_url: str
    document_url: str
    file_path: str = ""
    sha256: str = ""
    content_type: str = ""
    content_length: int = 0
    download_status: str = "NOT_ATTEMPTED"
    pdf_text_status: str = "NOT_EXTRACTED"
    pdf_page_count: int = 0
    pdf_text_char_count: int = 0
    validation_status: str = "PENDING_CONTENT_REVIEW"
    error: str = ""
    discovered_at: str = ""
    downloaded_at: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def normalize_text(value: Any) -> str:
    """Remove Vietnamese diacritics and normalize whitespace for matching."""
    text = str(value or "").replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_period(value: str) -> str:
    """Normalize 2025Q3, 2025-Q3, Q3/2025 to YYYYQn."""
    raw = normalize_text(value).upper().replace(" ", "")
    patterns = [
        r"^(20\d{2})[-_./]?Q([1-4])$",
        r"^Q([1-4])[-_./]?(20\d{2})$",
        r"^(20\d{2})[-_./]?([1-4])$",
    ]
    for index, pattern in enumerate(patterns):
        match = re.match(pattern, raw)
        if match:
            if index == 1:
                quarter, year = match.groups()
            else:
                year, quarter = match.groups()
            return f"{year}Q{quarter}"
    raise ValueError(f"Invalid period '{value}'. Use YYYYQ1..YYYYQ4, e.g. 2025Q3.")


def detect_period(text: str) -> str:
    """Detect a single report period from a title/card context; return '' if absent."""
    value = normalize_text(text)
    compact = re.search(r"\b([1-4])q([0-9]{2})\b", value)
    if compact:
        return f"20{compact.group(2)}Q{compact.group(1)}"
    compact = re.search(r"\bq([1-4])([0-9]{2})\b", value)
    if compact:
        return f"20{compact.group(2)}Q{compact.group(1)}"
    compact = re.search(r"\b9m([0-9]{2})\b", value)
    if compact:
        return f"20{compact.group(1)}Q3"
    patterns = [
        (r"\bq\s*([1-4])\s*[-./ ]*\s*(20\d{2})\b", "quarter_year"),
        (r"\b(20\d{2})\s*[-./ ]*\s*q\s*([1-4])\b", "year_quarter"),
        (r"\b(?:quy|quarter)\s*(i{1,3}|iv|[1-4])\s*[./-]*\s*(?:nam|of)?\s*[./-]*\s*(20\d{2})\b", "roman_quarter"),
        (r"\b(first|second|third|fourth)\s+quarter\s+(?:of\s+)?(20\d{2})\b", "word_quarter"),
        (r"\b([1-4])(?:st|nd|rd|th)?\s*quarter\s*(?:of\s*)?(20\d{2})\b", "ordinal_quarter"),
    ]
    for pattern, kind in patterns:
        match = re.search(pattern, value)
        if not match:
            continue
        first, second = match.groups()
        if kind == "quarter_year":
            quarter, year = first, second
        elif kind == "year_quarter":
            year, quarter = first, second
        elif kind == "roman_quarter":
            quarter, year = first, second
            quarter = {"i": "1", "ii": "2", "iii": "3", "iv": "4"}.get(quarter, quarter)
        elif kind == "word_quarter":
            quarter, year = {"first": "1", "second": "2", "third": "3", "fourth": "4"}[first], second
        else:
            quarter, year = first, second
        return f"{year}Q{quarter}"

    # Some banks label a Q3 filing as 9M / nine-month financial statements.
    match = re.search(r"\b(?:9m|nine months?)\s*(?:ended|of|[-./ ]*)?\s*(20\d{2})\b", value)
    if match:
        return f"{match.group(1)}Q3"
    match = re.search(r"\b30[./-]09[./-](20\d{2})\b", value)
    if match:
        return f"{match.group(1)}Q3"
    match = re.search(r"\b30\s+sep(?:tember)?\s+(20\d{2})\b", value)
    if match:
        return f"{match.group(1)}Q3"
    return ""


def period_matches(text: str, requested_period: str) -> bool:
    target = normalize_period(requested_period)
    return detect_period(text) == target


def classify_report_basis(text: str) -> str:
    value = normalize_text(text)
    consolidated = any(token in value for token in ("hop nhat", "consolidated"))
    separate = any(token in value for token in ("rieng le", "bao cao rieng", "separate", "standalone"))
    if consolidated and separate:
        return "UNKNOWN"  # One page may describe both; classify each attachment if possible.
    if consolidated:
        return "CONSOLIDATED"
    if separate:
        return "SEPARATE"
    return "UNKNOWN"


def classify_document_type(text: str) -> str:
    value = normalize_text(text)
    if any(token in value for token in ("bao cao tai chinh", "bctc", "financial statements", "financial statement")):
        return "FINANCIAL_STATEMENT"
    return "OTHER"


def parse_published_date(text: str) -> str:
    """Return a DD/MM/YYYY date found near a publication-date label, otherwise blank."""
    value = normalize_text(text)
    labelled = re.search(
        r"(?:published\s*date|published on|ngay cong bo|ngay dang|ngay phat hanh|posted)"
        r"\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
        value,
    )
    candidate = labelled.group(1) if labelled else ""
    if not candidate:
        # Card context is intentionally short; an unlabelled date in it is still useful metadata,
        # but remains unverified until matched against an official announcement.
        any_date = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b", value)
        candidate = any_date.group(1) if any_date else ""
    if not candidate:
        return ""
    try:
        first, second, year = (int(part) for part in re.split(r"[/-]", candidate))
        # Vietnamese pages usually use DD/MM/YYYY; some English IR pages use MM/DD/YYYY.
        if first > 12:
            day, month = first, second
        elif second > 12:
            month, day = first, second
        else:
            day, month = first, second  # Ambiguous dates default to Vietnamese DD/MM.
        return datetime(year, month, day).date().isoformat()
    except (ValueError, TypeError):
        return ""


def _is_pdf_url(url: str) -> bool:
    parsed = urlparse(url)
    combined = (parsed.path + "?" + parsed.query).casefold()
    return ".pdf" in combined or "format=pdf" in combined


def _is_report_related(text: str) -> bool:
    value = normalize_text(text)
    return any(
        token in value
        for token in (
            "bao cao tai chinh", "bctc", "financial statement", "financial statements", "financial-information",
            "quan he nha dau tu", "investor relations", "cong bo thong tin", "disclosures", "bao-cao",
            "quarter", "quy ", "q1", "q2", "q3", "q4", "9m20", "9m 20",
        )
    )


def _is_pagination_link(link: LinkRecord) -> bool:
    """Follow explicit paging/year-filter links on IR archive pages."""
    label = normalize_text(link.label + " " + link.context)
    query_keys = {key.casefold() for key, _ in parse_qsl(urlparse(link.url).query)}
    return bool(
        query_keys.intersection({"start", "delta", "page", "pageindex", "p", "year", "tab"})
        or any(token in label for token in ("next", "older", "previous", "xem tiep", "trang sau", "nam 2025", "nam 2024"))
    )


def _allowed_host(url: str, domains: Iterable[str]) -> bool:
    host = (urlparse(url).hostname or "").casefold()
    return any(host == d.casefold() or host.endswith("." + d.casefold()) for d in domains)


def _short_context(tag: Any, max_chars: int = 900) -> str:
    chunks: list[str] = []
    node = tag
    for _ in range(4):
        if node is None:
            break
        text = node.get_text(" ", strip=True) if hasattr(node, "get_text") else ""
        if text and len(text) > len(" ".join(chunks)):
            chunks.append(text)
        if len(" ".join(chunks)) >= max_chars:
            break
        node = getattr(node, "parent", None)
    return re.sub(r"\s+", " ", " ".join(chunks))[:max_chars]


def extract_links(html_text: str, page_url: str) -> list[LinkRecord]:
    """Extract anchor/data-attribute/script PDF URLs with local text context."""
    soup = BeautifulSoup(html_text, "html.parser")
    found: dict[str, LinkRecord] = {}

    def add(raw_url: str, label: str = "", context: str = "") -> None:
        raw_url = html_lib.unescape(str(raw_url or "")).replace("\\/", "/").strip().strip("\"' ")
        if not raw_url or raw_url.startswith(("#", "javascript:", "mailto:", "tel:")):
            return
        absolute = urldefrag(urljoin(page_url, raw_url))[0]
        if urlparse(absolute).scheme not in ("http", "https"):
            return
        previous = found.get(absolute)
        if previous is None or len(context) > len(previous.context):
            found[absolute] = LinkRecord(absolute, label[:300], context[:900], page_url)

    for tag in soup.find_all(["a", "button", "iframe", "source"]):
        label = " ".join(
            str(tag.get(attr, ""))
            for attr in ("title", "aria-label", "download", "data-title")
            if tag.get(attr)
        )
        if tag.name == "a":
            label = (tag.get_text(" ", strip=True) + " " + label).strip()
        context = _short_context(tag)
        for attr in ("href", "src", "data-href", "data-url", "data-file", "data-download-url"):
            if tag.get(attr):
                add(str(tag.get(attr)), label, context)
        onclick = str(tag.get("onclick", ""))
        for match in re.findall(r"['\"]([^'\"]+(?:\.pdf|/documents/)[^'\"]*)['\"]", onclick, flags=re.I):
            add(match, label, context)

    # Some CMS templates render attachment URLs inside inline JSON or scripts.
    raw = html_lib.unescape(html_text).replace("\\/", "/")
    embedded_patterns = [
        r"https?://[^\s\"'<>]+?\.pdf(?:\?[^\s\"'<>]*)?",
        r"(?:href|url|file|downloadUrl)\s*[:=]\s*['\"]([^'\"]+\.pdf(?:\?[^'\"]*)?)['\"]",
        r"['\"](/[^\"']+\.pdf(?:\?[^\"']*)?)['\"]",
    ]
    for pattern in embedded_patterns:
        for match in re.findall(pattern, raw, flags=re.I):
            url = match if isinstance(match, str) else match[0]
            add(url, "embedded PDF URL", "URL found in page source")

    return list(found.values())


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
        "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
    })
    retry = Retry(
        total=3,
        connect=3,
        read=2,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class FinancialReportCollector:
    """Crawl official investor-relations pages and download matching PDF reports."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        session: Optional[requests.Session] = None,
        request_delay: Optional[float] = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        render_js: bool = False,
    ) -> None:
        self.config_path = Path(config_path) if config_path else ROOT_DIR / "config" / "financial_report_sources.yaml"
        if not self.config_path.exists():
            raise FileNotFoundError(f"Missing source config: {self.config_path}")
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.session = session or build_session()
        self.request_delay = float(request_delay if request_delay is not None else self.config.get("request_delay_seconds", 1.25))
        self.timeout = timeout
        self.max_file_bytes = max_file_bytes
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self.render_js = bool(render_js)
        self._driver = None
        self._active_period = "2025Q3"
        paths = self.config.get("output_paths", {})
        self.download_root = ROOT_DIR / paths.get("download_root", "data/research/financial_reports")
        quality_root = ROOT_DIR / paths.get("quality_root", "outputs/quality")
        self.candidates_path = ROOT_DIR / paths.get("candidates_csv", "outputs/quality/financial_report_candidates.csv")
        self.metadata_path = ROOT_DIR / paths.get("metadata_csv", "outputs/quality/financial_report_metadata.csv")
        self.log_path = ROOT_DIR / paths.get("download_log_csv", "outputs/quality/financial_report_download_log.csv")
        self.coverage_path = ROOT_DIR / paths.get("coverage_csv", "outputs/quality/financial_report_coverage.csv")
        self.quality_root = quality_root

    def _get(self, url: str) -> requests.Response:
        response = self.session.get(url, timeout=self.timeout, allow_redirects=True, stream=False)
        response.raise_for_status()
        return response

    def _get_rendered_html(self, url: str, requested_period: str) -> Optional[str]:
        """Render a JS-heavy IR page using the user's installed Chrome (optional Selenium)."""
        if not self.render_js:
            return None
        try:
            from selenium import webdriver
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
        except ImportError as exc:
            raise RuntimeError("--render-js requires Selenium. Install with: python -m pip install selenium") from exc

        if self._driver is None:
            options = webdriver.ChromeOptions()
            options.add_argument("--headless=new")
            options.add_argument("--disable-gpu")
            options.add_argument("--no-sandbox")
            options.add_argument("--window-size=1920,1200")
            options.add_argument(f"--user-agent={USER_AGENT}")
            self._driver = webdriver.Chrome(options=options)

        driver = self._driver
        driver.get(url)
        WebDriverWait(driver, 25).until(lambda browser: browser.execute_script("return document.readyState") == "complete")
        time.sleep(2.0)  # Allow client-side report cards to populate.

        # Try year and quarter filter controls where those controls are exposed as buttons.
        year = normalize_period(requested_period)[:4]
        quarter = "Q" + normalize_period(requested_period)[-1]
        for exact_text in (year, quarter):
            try:
                elements = driver.find_elements(
                    By.XPATH,
                    "//*[self::button or self::a or @role='button'][normalize-space(.)=$value]".replace("$value", repr(exact_text)),
                )
                for element in elements[:2]:
                    try:
                        if element.is_displayed() and element.is_enabled():
                            element.click()
                            time.sleep(1.0)
                            break
                    except Exception:
                        continue
            except Exception:
                pass

        # Expand report lists using common localized buttons, with a strict click cap.
        for _ in range(4):
            clicked = False
            try:
                buttons = driver.find_elements(By.XPATH, "//button | //a | //*[@role='button']")
                for element in buttons:
                    label = normalize_text(element.text)
                    if label in ("view more", "load more", "see more", "xem them", "tai them"):
                        if element.is_displayed() and element.is_enabled():
                            element.click()
                            time.sleep(0.8)
                            clicked = True
                            break
            except Exception:
                pass
            if not clicked:
                break
        return driver.page_source

    def close(self) -> None:
        """Close the optional Selenium browser, if it was started."""
        if self._driver is not None:
            try:
                self._driver.quit()
            finally:
                self._driver = None

    def _robots_allowed(self, url: str) -> bool:
        """Fail closed when robots.txt cannot be read; permit URLs not disallowed by it."""
        if not self.config.get("respect_robots_txt", True):
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            try:
                response = self.session.get(robots_url, timeout=self.timeout, allow_redirects=True, stream=False)
                if response.status_code in (404, 410):
                    parser = RobotFileParser()
                    parser.parse(["User-agent: *", "Allow: /"])
                elif response.status_code >= 400:
                    parser = None
                else:
                    parser = RobotFileParser()
                    parser.parse(response.text.splitlines())
                response.close()
                self._robots_cache[origin] = parser
            except requests.RequestException:
                self._robots_cache[origin] = None
        parser = self._robots_cache[origin]
        return bool(parser and parser.can_fetch(USER_AGENT, url))

    def _crawl_ticker(self, ticker: str, max_pages: int, max_depth: int) -> tuple[list[LinkRecord], dict[str, Any]]:
        bank = self.config.get("banks", {}).get(ticker)
        if not bank:
            raise KeyError(f"No official IR source configured for ticker {ticker}.")
        start_urls = list(bank.get("start_urls", []))
        domains = list(bank.get("allowed_domains", []))
        queue: deque[tuple[str, int]] = deque((url, 0) for url in start_urls)
        visited: set[str] = set()
        pdf_links: dict[str, LinkRecord] = {}
        for extra in bank.get("extra_documents", []):
            extra_url = str(extra.get("url", ""))
            if extra_url and _is_pdf_url(extra_url) and _allowed_host(extra_url, domains):
                pdf_links[extra_url] = LinkRecord(
                    extra_url,
                    str(extra.get("label", "")),
                    str(extra.get("context", "")),
                    str(extra.get("source_page_url", start_urls[0] if start_urls else extra_url)),
                )
        pages_ok = 0
        page_errors: list[str] = []

        while queue and pages_ok < max_pages:
            url, depth = queue.popleft()
            if url in visited:
                continue
            visited.add(url)
            if not _allowed_host(url, domains):
                page_errors.append(f"BLOCKED_EXTERNAL_PAGE: {url}")
                continue
            try:
                if not self._robots_allowed(url):
                    page_errors.append(f"ROBOTS_TXT_DISALLOWS_OR_UNAVAILABLE: {url}")
                    continue
                response = self._get(url)
                pages_ok += 1
                content_type = response.headers.get("Content-Type", "").casefold()
                if "pdf" in content_type or response.content[:5] == b"%PDF-":
                    pdf_links[url] = LinkRecord(url, url, url, url)
                    continue
                if "html" not in content_type and not response.text.lstrip().startswith(("<", "<!")):
                    continue
                html_text = response.text
                if self.render_js:
                    try:
                        rendered = self._get_rendered_html(response.url, self._active_period)
                        if rendered:
                            html_text = rendered
                    except Exception as exc:
                        page_errors.append(f"JS_RENDER_FAILED: {url}: {type(exc).__name__}: {exc}")
                        LOGGER.warning("JavaScript rendering failed for %s: %s", url, exc)
                links = extract_links(html_text, response.url)
                for link in links:
                    context = (link.label + " " + link.context + " " + link.url).strip()
                    if _is_pdf_url(link.url):
                        if _allowed_host(link.url, domains):
                            pdf_links[link.url] = link
                        else:
                            page_errors.append(f"PDF_HOST_NOT_ALLOWLISTED: {link.url}")
                        continue
                    if depth < max_depth and _allowed_host(link.url, domains) and (_is_report_related(context) or _is_pagination_link(link)):
                        if link.url not in visited:
                            queue.append((link.url, depth + 1))
                # Parse escaped links that may not be represented as anchors.
                for link in links:
                    if _is_pdf_url(link.url) and _allowed_host(link.url, domains):
                        pdf_links[link.url] = link
            except requests.RequestException as exc:
                page_errors.append(f"REQUEST_ERROR: {url}: {exc}")
            except Exception as exc:  # Keep one broken page from stopping all banks.
                page_errors.append(f"PAGE_ERROR: {url}: {type(exc).__name__}: {exc}")
            if self.request_delay > 0 and queue:
                time.sleep(self.request_delay)

        stats = {
            "ticker": ticker,
            "start_urls": " | ".join(start_urls),
            "pages_crawled": pages_ok,
            "pages_visited": len(visited),
            "pdf_urls_discovered": len(pdf_links),
            "page_errors": " || ".join(page_errors[:20]),
            "crawl_status": "OK" if pages_ok else "NO_PAGES_FETCHED",
        }
        return list(pdf_links.values()), stats

    def _candidate_record(self, ticker: str, requested_period: str, link: LinkRecord) -> DownloadRecord:
        combined = " ".join((link.label, link.context, link.url))
        detected = detect_period(combined)
        generic_labels = ("download", "tai xuong", "here", "details", "view more", "xem them")
        normalized_label = normalize_text(link.label)
        title = link.label if len(normalized_label) >= 12 and not any(token in normalized_label for token in generic_labels) else link.context
        return DownloadRecord(
            ticker=ticker,
            requested_period=requested_period,
            detected_period=detected,
            report_title=(title or link.label or link.url)[:500],
            report_basis=classify_report_basis(combined),
            document_type=classify_document_type(combined),
            published_date=parse_published_date(link.context or link.label),
            source_page_url=link.page_url,
            document_url=link.url,
            discovered_at=_now_iso(),
        )

    def _download_pdf(self, record: DownloadRecord) -> DownloadRecord:
        if not _is_pdf_url(record.document_url):
            record.download_status = "SKIPPED_NOT_PDF_URL"
            return record
        parsed = urlparse(record.document_url)
        bank = self.config["banks"][record.ticker]
        if not _allowed_host(record.document_url, bank.get("allowed_domains", [])):
            record.download_status = "BLOCKED_EXTERNAL_DOMAIN"
            return record

        response: Optional[requests.Response] = None
        temp_path: Optional[Path] = None
        try:
            if not self._robots_allowed(record.document_url):
                record.download_status = "BLOCKED_BY_ROBOTS_TXT"
                return record
            response = self.session.get(record.document_url, timeout=self.timeout, allow_redirects=True, stream=True)
            response.raise_for_status()
            final_url = response.url
            if not _allowed_host(final_url, bank.get("allowed_domains", [])):
                record.download_status = "BLOCKED_EXTERNAL_REDIRECT"
                record.error = final_url
                return record
            content_type = response.headers.get("Content-Type", "")
            record.content_type = content_type
            length_header = response.headers.get("Content-Length")
            if length_header and int(length_header) > self.max_file_bytes:
                record.download_status = "REJECTED_TOO_LARGE"
                record.error = f"Content-Length {length_header} exceeds {self.max_file_bytes} bytes"
                return record

            record_period = record.detected_period or normalize_period(record.requested_period)
            safe_basis = record.report_basis.lower()
            target_dir = self.download_root / record.ticker / record_period
            target_dir.mkdir(parents=True, exist_ok=True)
            temp_path = target_dir / f".download-{hashlib.sha1(record.document_url.encode()).hexdigest()[:12]}.part"
            digest = hashlib.sha256()
            byte_count = 0
            first_bytes = b""
            with temp_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    if not chunk:
                        continue
                    if len(first_bytes) < 16:
                        first_bytes += chunk[: 16 - len(first_bytes)]
                    byte_count += len(chunk)
                    if byte_count > self.max_file_bytes:
                        raise ValueError(f"PDF exceeds configured {self.max_file_bytes} byte limit")
                    digest.update(chunk)
                    output.write(chunk)
            if not first_bytes.startswith(b"%PDF-"):
                raise ValueError("Downloaded response does not start with a PDF signature; refusing to save HTML/error pages")

            sha = digest.hexdigest()
            filename = f"{record.ticker}_{record_period}_{safe_basis}_{sha[:12]}.pdf"
            final_path = target_dir / filename
            if final_path.exists():
                temp_path.unlink(missing_ok=True)
                record.download_status = "ALREADY_EXISTS"
            else:
                temp_path.replace(final_path)
                record.download_status = "DOWNLOADED"
            record.file_path = final_path.relative_to(ROOT_DIR).as_posix()
            record.sha256 = sha
            record.content_length = byte_count
            record.downloaded_at = _now_iso()
            record.validation_status = "PDF_SIGNATURE_VALID; CONTENT_NOT_YET_RECONCILED"
            self._extract_pdf_text(final_path, record)
        except Exception as exc:
            record.download_status = "FAILED"
            record.error = f"{type(exc).__name__}: {exc}"
            if temp_path:
                temp_path.unlink(missing_ok=True)
        finally:
            if response is not None:
                response.close()
        return record

    def _extract_pdf_text(self, pdf_path: Path, record: DownloadRecord) -> None:
        """Optional text-layer extraction; does not OCR scanned PDFs or infer financial values."""
        try:
            from pypdf import PdfReader
        except ImportError:
            record.pdf_text_status = "PYPDF_NOT_INSTALLED"
            return
        try:
            reader = PdfReader(str(pdf_path))
            pages_text = []
            for page in reader.pages:
                pages_text.append(page.extract_text() or "")
            text = "\n\n".join(pages_text)
            record.pdf_page_count = len(reader.pages)
            record.pdf_text_char_count = len(text)
            if text.strip():
                text_path = pdf_path.with_suffix(".txt")
                if not text_path.exists():
                    text_path.write_text(text, encoding="utf-8")
                record.pdf_text_status = "TEXT_EXTRACTED"
            else:
                record.pdf_text_status = "NO_TEXT_LAYER_OCR_REQUIRED"
        except Exception as exc:
            record.pdf_text_status = "EXTRACTION_FAILED"
            record.error = (record.error + " | " if record.error else "") + f"PDF_TEXT: {type(exc).__name__}: {exc}"

    def collect(
        self,
        period: str,
        tickers: Optional[list[str]] = None,
        basis: str = "both",
        dry_run: bool = False,
        max_pages: Optional[int] = None,
        max_depth: Optional[int] = None,
    ) -> dict[str, Any]:
        requested_period = normalize_period(period)
        selected = [ticker.upper() for ticker in (tickers or self.config.get("default_tickers", []))]
        if not selected:
            selected = list(self.config.get("banks", {}).keys())
        unknown = [ticker for ticker in selected if ticker not in self.config.get("banks", {})]
        if unknown:
            raise ValueError(f"No configured IR sources for: {', '.join(unknown)}")
        if basis.casefold() not in ("both", "consolidated", "separate"):
            raise ValueError("basis must be: both, consolidated, or separate")

        page_cap = int(max_pages or self.config.get("max_pages_per_bank", 30))
        depth_cap = int(max_depth if max_depth is not None else self.config.get("max_depth", 2))
        candidate_rows: list[dict[str, Any]] = []
        metadata_rows: list[dict[str, Any]] = []
        coverage_rows: list[dict[str, Any]] = []
        matching_reports_total = 0

        self._active_period = requested_period
        for ticker in selected:
            LOGGER.info("Crawling official IR pages for %s", ticker)
            links, stats = self._crawl_ticker(ticker, page_cap, depth_cap)
            static_match_count = sum(
                1 for link in links
                if classify_document_type(" ".join((link.label, link.context, link.url))) == "FINANCIAL_STATEMENT"
                and detect_period(" ".join((link.label, link.context, link.url))) == requested_period
            )
            # Automatically retry JS-heavy IR pages in Chrome when the static crawl cannot
            # locate both expected statements. Selenium remains optional.
            if (
                not self.render_js
                and self.config.get("auto_render_js_fallback", True)
                and static_match_count < 2
                and importlib.util.find_spec("selenium") is not None
            ):
                LOGGER.info("%s: static crawl found %d target PDF(s); retrying with Chrome/Selenium", ticker, static_match_count)
                self.render_js = True
                try:
                    rendered_links, rendered_stats = self._crawl_ticker(ticker, page_cap, depth_cap)
                    if len(rendered_links) > len(links):
                        links = rendered_links
                    rendered_stats["static_match_count"] = static_match_count
                    rendered_stats["js_fallback_attempted"] = True
                    stats = rendered_stats
                finally:
                    self.render_js = False
                    self.close()
            elif static_match_count < 2:
                stats["js_render_hint"] = "For JS-heavy IR pages install selenium and rerun with --render-js; static crawler may not expose all attachments."
            matches: list[DownloadRecord] = []
            for link in links:
                row = self._candidate_record(ticker, requested_period, link)
                # Use card/page context and URL, but do not infer a period from the current date.
                if row.document_type == "FINANCIAL_STATEMENT" and row.detected_period == requested_period:
                    if basis.casefold() != "both" and row.report_basis != basis.upper():
                        continue
                    matches.append(row)
                else:
                    row.download_status = "NOT_MATCHED_TARGET_PERIOD_OR_REPORT_TYPE"
                    candidate_rows.append(asdict(row))

            downloaded = 0
            matching_reports_total += len(matches)
            for row in matches:
                if dry_run:
                    row.download_status = "NOT_DOWNLOADED_DRY_RUN"
                else:
                    self._download_pdf(row)
                    if row.download_status in ("DOWNLOADED", "ALREADY_EXISTS"):
                        downloaded += 1
                    self._append_log(asdict(row))
                    metadata_rows.append(asdict(row))
                candidate_rows.append(asdict(row))

            stats.update({
                "requested_period": requested_period,
                "financial_statement_candidates_for_period": len(matches),
                "pdfs_downloaded_or_existing": downloaded,
                "run_status": "DRY_RUN" if dry_run else ("MATCHES_FOUND" if matches else "NO_MATCHING_PDF_FOUND"),
                "run_at": _now_iso(),
            })
            coverage_rows.append(stats)
            LOGGER.info(
                "%s: %d matching PDF(s), %d downloaded/already present",
                ticker, len(matches), downloaded,
            )

        self.close()
        self._upsert_csv(self.candidates_path, candidate_rows, ("ticker", "document_url"))
        if metadata_rows:
            self._upsert_csv(self.metadata_path, metadata_rows, ("ticker", "document_url"))
        self._upsert_csv(self.coverage_path, coverage_rows, ("ticker", "requested_period"))

        return {
            "period": requested_period,
            "tickers": selected,
            "candidates": len(candidate_rows),
            "matching_reports": matching_reports_total,
            "coverage": coverage_rows,
            "metadata_csv": str(self.metadata_path),
            "candidates_csv": str(self.candidates_path),
        }

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    @classmethod
    def _upsert_csv(cls, path: Path, rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> None:
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        merged: dict[tuple[str, ...], dict[str, Any]] = {}
        for row in cls._read_csv(path):
            merged[tuple(str(row.get(key, "")) for key in key_fields)] = row
        for row in rows:
            merged[tuple(str(row.get(key, "")) for key in key_fields)] = row
        columns: list[str] = []
        for row in merged.values():
            for key in row:
                if key not in columns:
                    columns.append(key)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(merged.values())
        temp.replace(path)

    def _append_log(self, row: dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.log_path.exists()
        with self.log_path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()), extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def collect_financial_reports(
    period: str,
    tickers: Optional[list[str]] = None,
    basis: str = "both",
    dry_run: bool = False,
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Convenience function for programmatic use from other project modules."""
    collector = FinancialReportCollector(config_path=config_path)
    return collector.collect(period=period, tickers=tickers, basis=basis, dry_run=dry_run)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Download official financial-statement PDFs from Vietnamese bank IR pages.")
    parser.add_argument("--period", required=True, help="Target quarter, e.g. 2025Q3 or 2025-Q3")
    parser.add_argument("--tickers", nargs="+", help="Ticker list; default is from config")
    parser.add_argument("--basis", choices=("both", "consolidated", "separate"), default="both")
    parser.add_argument("--dry-run", action="store_true", help="Discover candidates without downloading files")
    parser.add_argument("--max-pages", type=int, help="Maximum pages crawled per bank")
    parser.add_argument("--max-depth", type=int, help="Maximum internal-link depth")
    parser.add_argument("--delay", type=float, help="Delay between requests in seconds")
    parser.add_argument("--render-js", action="store_true", help="Use installed Chrome through Selenium for JavaScript-heavy IR pages")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    collector = FinancialReportCollector(request_delay=args.delay, render_js=args.render_js)
    result = collector.collect(
        period=args.period,
        tickers=args.tickers,
        basis=args.basis,
        dry_run=args.dry_run,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
