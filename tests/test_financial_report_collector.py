from pathlib import Path

import pytest

from src.data.financial_report_collector import (
    classify_report_basis,
    detect_period,
    extract_links,
    normalize_period,
    parse_published_date,
    period_matches,
)


def test_normalize_period_variants():
    assert normalize_period("2025Q3") == "2025Q3"
    assert normalize_period("2025-Q3") == "2025Q3"
    assert normalize_period("Q3/2025") == "2025Q3"


def test_detect_period_variants():
    assert detect_period("Báo cáo tài chính hợp nhất Quý III/2025") == "2025Q3"
    assert detect_period("Third Quarter of 2025 Financial Statements") == "2025Q3"
    assert detect_period("Financial statements for the nine months ended 30 September 2025") == "2025Q3"
    assert detect_period("Báo cáo tài chính Quý II năm 2026") == "2026Q2"
    assert detect_period("techcombank-vas-consolidated-financial-statements-3q25.pdf") == "2025Q3"
    assert detect_period("techcombank-vas-separate-financial-statements-9m25.pdf") == "2025Q3"


def test_period_matches_is_strict():
    assert period_matches("Financial Statements Q3 2025", "2025Q3")
    assert not period_matches("Financial Statements Q3 2026", "2025Q3")


def test_report_basis_classification():
    assert classify_report_basis("Báo cáo tài chính hợp nhất") == "CONSOLIDATED"
    assert classify_report_basis("Separate Financial Statements") == "SEPARATE"
    assert classify_report_basis("Báo cáo tài chính hợp nhất và riêng lẻ") == "UNKNOWN"


def test_publication_date_vietnamese_format():
    assert parse_published_date("Ngày công bố: 30/10/2025") == "2025-10-30"
    assert parse_published_date("Published date: 01/11/2026") == "2026-11-01"
    assert parse_published_date("Published date: 10/30/2026") == "2026-10-30"
    assert parse_published_date("No explicit date") == ""


def test_extract_links_from_anchor_and_script():
    html = '''
    <html><body>
      <div class="card"><h3>Báo cáo tài chính hợp nhất Quý III năm 2025</h3>
      <p>Ngày công bố: 30/10/2025</p>
      <a href="/files/bctc-hop-nhat-q3-2025.pdf">Tải xuống</a></div>
      <script>window.docUrl = "/files/bctc-rieng-le-q3-2025.pdf";</script>
    </body></html>
    '''
    links = extract_links(html, "https://ir.example.com/reports")
    urls = {link.url for link in links}
    assert "https://ir.example.com/files/bctc-hop-nhat-q3-2025.pdf" in urls
    assert "https://ir.example.com/files/bctc-rieng-le-q3-2025.pdf" in urls
    anchor = next(link for link in links if "hop-nhat" in link.url)
    assert "Quý III năm 2025" in anchor.context


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    import src.data.financial_report_collector as module
    monkeypatch.setattr(module, "ROOT_DIR", tmp_path)
    (tmp_path / "config").mkdir()
    config = tmp_path / "config" / "financial_report_sources.yaml"
    config.write_text(
        """
request_delay_seconds: 0
max_pages_per_bank: 2
max_depth: 1
default_tickers: [ABC]
output_paths:
  download_root: data/research/financial_reports
  quality_root: outputs/quality
  candidates_csv: outputs/quality/candidates.csv
  metadata_csv: outputs/quality/metadata.csv
  download_log_csv: outputs/quality/log.csv
  coverage_csv: outputs/quality/coverage.csv
banks:
  ABC:
    allowed_domains: [example.com]
    start_urls: [https://ir.example.com/reports]
""",
        encoding="utf-8",
    )
    return config


def test_source_config_is_loaded(project_root):
    from src.data.financial_report_collector import FinancialReportCollector
    collector = FinancialReportCollector(config_path=project_root, request_delay=0)
    assert collector.config["banks"]["ABC"]["allowed_domains"] == ["example.com"]


class FakeResponse:
    def __init__(self, url, body, content_type="text/html", status_code=200):
        self.url = url
        self.content = body
        self.text = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.status_code = status_code
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        yield self._body

    def close(self):
        return None


class FakeSession:
    def __init__(self, routes):
        self.routes = routes

    def get(self, url, **kwargs):
        if url.endswith("/robots.txt") and url not in self.routes:
            return FakeResponse(url, b"", "text/plain", status_code=404)
        route = self.routes[url]
        return FakeResponse(url, route[0], route[1])


def test_collect_dry_run_discovers_period_and_basis(project_root):
    from src.data.financial_report_collector import FinancialReportCollector

    listing_url = "https://ir.example.com/reports"
    pdf_url = "https://ir.example.com/files/abc-consolidated-q3-2025.pdf"
    html = b'''<html><body><article>
      <h2>ABC Consolidated Financial Statements Q3 2025</h2>
      <p>Published date: 30/10/2025</p>
      <a href="/files/abc-consolidated-q3-2025.pdf">Download PDF</a>
    </article></body></html>'''
    session = FakeSession({listing_url: (html, "text/html")})
    collector = FinancialReportCollector(config_path=project_root, session=session, request_delay=0)
    result = collector.collect("2025Q3", tickers=["ABC"], dry_run=True)

    assert result["matching_reports"] == 1
    candidates = project_root.parent.parent / "outputs/quality/candidates.csv"
    metadata = project_root.parent.parent / "outputs/quality/metadata.csv"
    assert candidates.exists()
    saved = candidates.read_text(encoding="utf-8-sig")
    assert "2025Q3" in saved
    assert "CONSOLIDATED" in saved
    assert "NOT_DOWNLOADED_DRY_RUN" in saved
    # A dry-run must not overwrite the successful-download metadata manifest.
    assert not metadata.exists()


def test_download_pdf_checks_signature_and_hash(project_root):
    from src.data.financial_report_collector import DownloadRecord, FinancialReportCollector

    pdf_url = "https://ir.example.com/files/abc-separate-q3-2025.pdf"
    fake_pdf = b"%PDF-1.4\nmock test pdf body\n%%EOF"
    session = FakeSession({pdf_url: (fake_pdf, "application/pdf")})
    collector = FinancialReportCollector(config_path=project_root, session=session, request_delay=0)
    record = DownloadRecord(
        ticker="ABC",
        requested_period="2025Q3",
        detected_period="2025Q3",
        report_title="ABC Separate Financial Statements Q3 2025",
        report_basis="SEPARATE",
        document_type="FINANCIAL_STATEMENT",
        published_date="2025-10-30",
        source_page_url="https://ir.example.com/reports",
        document_url=pdf_url,
    )
    result = collector._download_pdf(record)

    assert result.download_status == "DOWNLOADED"
    assert result.sha256
    assert result.content_length == len(fake_pdf)
    assert result.file_path.endswith(".pdf")
    assert (project_root.parent.parent / result.file_path).read_bytes().startswith(b"%PDF-")


def test_download_rejects_html_disguised_as_pdf(project_root):
    from src.data.financial_report_collector import DownloadRecord, FinancialReportCollector

    pdf_url = "https://ir.example.com/files/not-a-pdf-q3-2025.pdf"
    session = FakeSession({pdf_url: (b"<html>access denied</html>", "text/html")})
    collector = FinancialReportCollector(config_path=project_root, session=session, request_delay=0)
    record = DownloadRecord(
        ticker="ABC", requested_period="2025Q3", detected_period="2025Q3",
        report_title="ABC Financial Statements Q3 2025", report_basis="UNKNOWN",
        document_type="FINANCIAL_STATEMENT", published_date="", source_page_url="https://ir.example.com/reports",
        document_url=pdf_url,
    )
    result = collector._download_pdf(record)
    assert result.download_status == "FAILED"
    assert "PDF signature" in result.error
