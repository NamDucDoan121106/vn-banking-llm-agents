"""Local HTTP Web Server for the Grounded HOSE Banking AI Investment Advisor."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse
import webbrowser

from src.utils.logger import setup_logger
from src.web.advisor_engine import InvestmentAdvisorService

logger = setup_logger("web_server")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AdvisorHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared `InvestmentAdvisorService`."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], service: InvestmentAdvisorService):
        self.service = service
        super().__init__(server_address, handler_cls)


class AdvisorRequestHandler(BaseHTTPRequestHandler):
    """REST + Static asset handler for the AI Investment Advisor web UI."""

    server_version = "HOSEAdvisorWeb/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - %s", self.address_string(), format % args)

    def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _serve_file(self, file_path: Path) -> None:
        try:
            resolved = file_path.resolve()
            static_root = STATIC_DIR.resolve()
            if not resolved.is_relative_to(static_root) or not resolved.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
        except OSError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        mime, _ = mimetypes.guess_type(str(resolved))
        ctype = mime or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, ctype, resolved.read_bytes())

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            return None
        if length < 0 or length > 1_048_576:
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        svc: InvestmentAdvisorService = self.server.service  # type: ignore[attr-defined]

        if path == "/" or path == "/index.html":
            self._serve_file(STATIC_DIR / "index.html")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            if not rel or ".." in rel or "\\" in rel:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            self._serve_file(STATIC_DIR / rel)
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "as_of": svc.as_of,
                "data_source_mode": svc.data_source_mode,
                "syncing": svc.is_syncing,
            })
            return

        if path == "/api/state":
            cap = qs.get("capital", ["500000000"])[0]
            risk = qs.get("risk", ["balanced"])[0]
            p0_flag = str(qs.get("p0", ["1"])[0]).lower() not in {"0", "false", "no"}
            self._send_json(HTTPStatus.OK, svc.get_dashboard_state(capital_vnd=cap, risk_profile=risk, p0_guard=p0_flag))
            return

        if path.startswith("/api/ticker/"):
            ticker = path[len("/api/ticker/"):].strip("/")
            days_str = qs.get("days", ["90"])[0]
            try:
                days = int(days_str)
            except ValueError:
                days = 90
            detail = svc.get_ticker_detail(ticker=ticker, days=days)
            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown ticker: {ticker}"})
                return
            self._send_json(HTTPStatus.OK, detail)
            return

        if path == "/api/news":
            ticker = qs.get("ticker", ["ALL"])[0]
            query = qs.get("q", [""])[0]
            mat = qs.get("materiality", ["ALL"])[0]
            lim_str = qs.get("limit", ["30"])[0]
            try:
                limit = int(lim_str)
            except ValueError:
                limit = 30
            self._send_json(HTTPStatus.OK, svc.get_news_feed(ticker=ticker, query=query, materiality=mat, limit=limit))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        svc: InvestmentAdvisorService = self.server.service  # type: ignore[attr-defined]
        body = self._read_json_body()
        if body is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON request body."})
            return

        if path == "/api/chat":
            msg = str(body.get("message", "")).strip()
            if not msg:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Trường 'message' không được để trống."})
                return
            history = body.get("history") if isinstance(body.get("history"), list) else None
            use_llm = bool(body.get("use_llm", True))
            provider = str(body.get("provider", "gemini"))
            model = str(body.get("model", "gemini-3.1-flash-lite"))
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            try:
                res = svc.chat(
                    message=msg,
                    history=history,
                    capital_vnd=cap,
                    risk_profile=risk,
                    p0_guard=p0_guard,
                    use_llm=use_llm,
                    provider=provider,
                    model=model,
                )
                self._send_json(HTTPStatus.OK, res)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                logger.error(f"/api/chat error: {exc}")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Lỗi xử lý chatbot: {exc}"})
            return

        if path == "/api/sync":
            mode = str(body.get("mode", "online_hedge"))
            max_news = int(body.get("max_new_news", 15) or 15)
            cap = body.get("capital", 500_000_000.0)
            risk = str(body.get("risk", "balanced"))
            p0_guard = bool(body.get("p0_guard", True))
            provider = str(body.get("provider", "gemini"))
            model = str(body.get("model", "gemini-3.1-flash-lite"))
            status, payload = svc.sync_from_internet(
                mode=mode,
                max_new_news=max_news,
                capital_vnd=cap,
                risk_profile=risk,
                p0_guard=p0_guard,
                provider=provider,
                model=model,
            )
            self._send_json(status, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8501,
    service: Optional[InvestmentAdvisorService] = None,
) -> AdvisorHTTPServer:
    """Create and bind an `AdvisorHTTPServer` ready to call `serve_forever()`."""
    svc = service or InvestmentAdvisorService()
    return AdvisorHTTPServer((host, int(port)), AdvisorRequestHandler, svc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grounded HOSE AI Investment Advisor Web App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    httpd = create_web_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}"
    logger.info(f"HOSE AI Investment Advisor Web đang chạy tại: {url}")
    print(f"HOSE AI Investment Advisor Web listening on {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Đang dừng Web Server...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
