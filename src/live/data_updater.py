"""Incremental Real-Time Data Updater for HOSE Prices, News/CBTT, and Quarterly BCTC.

Strictly isolates all live updates into `data/live/` so frozen BM02 research
datasets (`data/research/` and `data/raw/`) remain untouched.
"""

from __future__ import annotations

from email.utils import parsedate_to_datetime
import html
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from src.data.events import classify_event_type
from src.data.news import (
    CafeFSymbolNewsClient,
    clean_and_deduplicate_news,
    clean_text,
    generate_article_id,
    parse_dotnet_epoch_ms,
)
from src.data.prices import init_vnstock
from src.data.vnstock_adapter import detect_vnstock_runtime
from src.experiments.track_b_fundamental import build_track_b_pit_fundamental_tables
from src.features.news_extractor import (
    extract_structured_news,
    merge_structured_news,
    prepare_pit_news_table,
)
from src.features.technical import build_technical_features
from src.llm.client import LLMClient
from src.regime.detector import detect_market_regimes
from src.utils.logger import setup_logger
from src.utils.paths import DATA_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR, RESEARCH_DATA_DIR

logger = setup_logger("live_data_updater")

DEFAULT_BANK_TICKERS: Tuple[str, ...] = ("VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB")
BANK_GROUPS: Dict[str, str] = {
    "VCB": "state_owned",
    "BID": "state_owned",
    "CTG": "state_owned",
    "MBB": "private",
    "ACB": "private",
    "TCB": "private",
    "VPB": "private",
}
DEFAULT_RSS_FEEDS: Tuple[Tuple[str, str], ...] = (
    ("cafef_rss_ck", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("cafef_rss_tcnh", "https://cafef.vn/tai-chinh-ngan-hang.rss"),
    ("vietstock_rss_cp", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
    ("vietstock_rss_tc", "https://vietstock.vn/737/kinh-doanh/tai-chinh.rss"),
    ("vnexpress_rss_kd", "https://vnexpress.net/rss/kinh-doanh.rss"),
)


def _parse_rss_xml_items(
    xml_text: str,
    source_name: str,
    crawled_at: Optional[pd.Timestamp] = None,
) -> List[Dict[str, Any]]:
    """Parse RSS 2.0 XML feed into normalized raw article dicts compatible with `clean_and_deduplicate_news`."""
    if not xml_text or not str(xml_text).strip():
        return []
    crawl_ts = crawled_at or pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError:
        return []

    parsed: List[Dict[str, Any]] = []
    for item_el in root.findall(".//item"):
        title_raw = (item_el.findtext("title") or "").strip()
        link_raw = (item_el.findtext("link") or "").strip()
        desc_raw = (item_el.findtext("description") or "").strip()
        pub_raw = (item_el.findtext("pubDate") or "").strip()
        if not title_raw or not link_raw:
            continue

        title = clean_text(html.unescape(title_raw))
        desc = clean_text(html.unescape(desc_raw))
        pub_dt: Optional[pd.Timestamp] = None
        if pub_raw:
            try:
                dt_obj = parsedate_to_datetime(pub_raw)
                ts = pd.Timestamp(dt_obj)
                pub_dt = (
                    ts.tz_localize("Asia/Ho_Chi_Minh")
                    if ts.tzinfo is None
                    else ts.tz_convert("Asia/Ho_Chi_Minh")
                )
            except Exception:
                pub_dt = pd.to_datetime(pub_raw, errors="coerce")
                if pd.notna(pub_dt):
                    pub_dt = (
                        pub_dt.tz_localize("Asia/Ho_Chi_Minh")
                        if pub_dt.tzinfo is None
                        else pub_dt.tz_convert("Asia/Ho_Chi_Minh")
                    )
                else:
                    pub_dt = None

        if pub_dt is None or pd.isna(pub_dt):
            continue

        parsed.append({
            "article_id": generate_article_id(link_raw),
            "url": link_raw,
            "source": source_name,
            "title": title,
            "lead": desc[:400],
            "body": desc if len(desc) >= 20 else title,
            "published_at": pub_dt,
            "crawled_at": crawl_ts,
        })
    return parsed


def fetch_multi_source_rss_news(
    feeds: Tuple[Tuple[str, str], ...] = DEFAULT_RSS_FEEDS,
    timeout: float = 10.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], List[str]]:
    """Fetch banking-relevant news from multiple public Vietnamese financial RSS feeds."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    crawled_at = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")
    all_items: List[Dict[str, Any]] = []
    per_source_counts: Dict[str, int] = {}
    errors: List[str] = []

    for source_name, feed_url in feeds:
        try:
            res = requests.get(feed_url, headers=headers, timeout=timeout)
            res.raise_for_status()
            res.encoding = res.encoding or "utf-8"
            items = _parse_rss_xml_items(res.text, source_name=source_name, crawled_at=crawled_at)
            per_source_counts[source_name] = len(items)
            all_items.extend(items)
        except Exception as exc:
            per_source_counts[source_name] = 0
            errors.append(f"{source_name}: {exc}")

    return all_items, per_source_counts, errors


def _normalize_ohlcv_frame(df_raw: pd.DataFrame, is_index: bool = False) -> pd.DataFrame:
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()
    df = df_raw.copy()
    df = df.rename(columns={str(c): str(c).lower() for c in df.columns})
    time_col = "time" if "time" in df.columns else ("date" if "date" in df.columns else None)
    if not time_col:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df[time_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["date"]).drop_duplicates("date", keep="last").sort_values("date")

    rename = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    for old_c, new_c in rename.items():
        if old_c in df.columns:
            df[new_c] = pd.to_numeric(df[old_c], errors="coerce")
        elif new_c not in df.columns:
            df[new_c] = np.nan

    # Match `market_merged.parquet` convention: stock prices are in thousands of VND (e.g. 58.0)
    if not is_index and not df["Close"].dropna().empty:
        med = float(df["Close"].dropna().median())
        if med > 500.0:
            for c in ("Open", "High", "Low", "Close"):
                df[c] = df[c] / 1000.0

    return df[["date", "Open", "High", "Low", "Close", "Volume"]].reset_index(drop=True)


def _fetch_cafef_ohlcv(
    symbol: str,
    start: str,
    end: str,
    is_index: bool = False,
    delay: float = 0.35,
    timeout: float = 15.0,
) -> Tuple[pd.DataFrame, str]:
    """Fetch daily OHLCV from CafeF public DataHistory JSON endpoint."""
    url = "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    s_cafef = pd.to_datetime(start).strftime("%d/%m/%Y")
    e_cafef = pd.to_datetime(end).strftime("%d/%m/%Y")

    all_rows: List[Dict[str, Any]] = []
    page_idx = 1
    page_size = 100

    while page_idx <= 10:
        try:
            if delay > 0:
                time.sleep(delay)
            res = requests.get(
                url,
                params={
                    "Symbol": symbol,
                    "StartDate": s_cafef,
                    "EndDate": e_cafef,
                    "PageIndex": page_idx,
                    "PageSize": page_size,
                },
                headers=headers,
                timeout=timeout,
            )
            res.raise_for_status()
            payload = res.json()
            data_obj = payload.get("Data") or {}
            items = data_obj.get("Data") or []
            if not items:
                break
            for it in items:
                cl = pd.to_numeric(it.get("GiaDongCua"), errors="coerce")
                op = pd.to_numeric(it.get("GiaMoCua"), errors="coerce")
                hi = pd.to_numeric(it.get("GiaCaoNhat"), errors="coerce")
                lo = pd.to_numeric(it.get("GiaThapNhat"), errors="coerce")
                vol = pd.to_numeric(it.get("KhoiLuongKhopLenh"), errors="coerce")
                if pd.isna(op) or op <= 0:
                    op = cl
                if pd.isna(hi) or hi <= 0:
                    hi = max(op, cl) if (pd.notna(op) and pd.notna(cl)) else cl
                if pd.isna(lo) or lo <= 0:
                    lo = min(op, cl) if (pd.notna(op) and pd.notna(cl)) else cl
                all_rows.append({
                    "date": pd.to_datetime(it.get("Ngay"), dayfirst=True, errors="coerce"),
                    "Open": op,
                    "High": hi,
                    "Low": lo,
                    "Close": cl,
                    "Volume": vol,
                })
            total_cnt = int(data_obj.get("TotalCount") or len(items))
            if page_idx * page_size >= total_cnt or len(items) < page_size:
                break
            page_idx += 1
        except Exception as exc:
            logger.debug(f"CafeF OHLCV fetch {symbol} page {page_idx} failed: {exc}")
            break

    if not all_rows:
        return pd.DataFrame(), "UNAVAILABLE"

    df = pd.DataFrame(all_rows).dropna(subset=["date"])
    s_ts = pd.to_datetime(start).normalize()
    e_ts = pd.to_datetime(end).normalize()
    df["date"] = df["date"].dt.normalize()
    df = df[(df["date"] >= s_ts) & (df["date"] <= e_ts)]
    norm = _normalize_ohlcv_frame(df, is_index=is_index)
    return (norm, "CAFEF") if not norm.empty else (pd.DataFrame(), "UNAVAILABLE")


def _default_live_ohlcv_fetch(
    symbol: str,
    start: str,
    end: str,
    is_index: bool = False,
    sources: Tuple[str, ...] = ("kbs", "vci"),
    delay: float = 0.8,
) -> Tuple[pd.DataFrame, str]:
    # 1. Try public CafeF PriceHistory endpoint first (no broker key / no v5 sunset)
    cf_df, cf_src = _fetch_cafef_ohlcv(symbol=symbol, start=start, end=end, is_index=is_index)
    if not cf_df.empty:
        return cf_df, cf_src

    # 2. Fallback to vnstock only when installed generation supports public/configured providers
    rt = detect_vnstock_runtime()
    if not rt.installed or (rt.major_generation == 5) or (rt.major_generation >= 6 and not rt.available_v6_providers):
        return pd.DataFrame(), "UNAVAILABLE"

    from vnstock import Market

    mkt = Market()
    for src in sources:
        try:
            time.sleep(delay)
            raw = (
                mkt.index(symbol).ohlcv(start=start, end=end, interval="1D", source=src)
                if is_index
                else mkt.equity(symbol).ohlcv(start=start, end=end, interval="1D", source=src)
            )
            norm = _normalize_ohlcv_frame(raw, is_index=is_index)
            if not norm.empty:
                return norm, src.upper()
        except Exception as exc:
            logger.debug(f"vnstock fetch {symbol} ({src}) failed: {exc}")
    return pd.DataFrame(), "UNAVAILABLE"


def sync_live_ohlcv(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    live_dir: Optional[Path] = None,
    base_market_path: Optional[Path] = None,
    sources: Tuple[str, ...] = ("kbs", "vci"),
    fetch_fn: Optional[Callable[[str, str, str, bool], Tuple[pd.DataFrame, str]]] = None,
    as_of_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Incrementally fetch latest daily OHLCV + VNINDEX and rebuild live technical features."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    l_dir.mkdir(parents=True, exist_ok=True)
    live_mkt_path = l_dir / "live_market_merged.parquet"
    live_tech_path = l_dir / "live_technical_features.parquet"

    seed_path = live_mkt_path if live_mkt_path.is_file() else (
        Path(base_market_path) if base_market_path else (RESEARCH_DATA_DIR / "market_merged.parquet")
    )
    base_df = pd.read_parquet(seed_path).copy()
    base_df["date"] = pd.to_datetime(base_df["date"]).dt.normalize()
    if "stock_data_source" not in base_df.columns:
        base_df["stock_data_source"] = "KBS"
    if "vni_data_source" not in base_df.columns:
        base_df["vni_data_source"] = base_df.get("data_source", "KBS")

    last_date = pd.to_datetime(base_df["date"].max()).normalize()
    today_ts = pd.to_datetime(as_of_date).normalize() if as_of_date else pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()

    fetcher = fetch_fn or (lambda sym, st, en, idx: _default_live_ohlcv_fetch(sym, st, en, idx, sources=sources))

    t_list = [str(t).upper().strip() for t in tickers]
    new_rows_added = 0
    errors: List[str] = []

    if today_ts > last_date:
        start_s = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        end_s = today_ts.strftime("%Y-%m-%d")

        # Include a short lookback for VNI so daily return VNI_ret computes cleanly on the boundary
        vni_start = (last_date - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        vni_raw, vni_src = fetcher("VNINDEX", vni_start, end_s, True)
        vni_df = _normalize_ohlcv_frame(vni_raw, is_index=True)
        if not vni_df.empty:
            vni_df = vni_df.sort_values("date").reset_index(drop=True)
            vni_df["VNI_ret"] = vni_df["Close"].pct_change(fill_method=None)
            vni_new = vni_df[vni_df["date"] > last_date].set_index("date")
        else:
            vni_new = pd.DataFrame()
            errors.append("VNINDEX fetch returned empty")

        if not vni_new.empty:
            add_chunks: List[pd.DataFrame] = []
            for t in t_list:
                eq_raw, eq_src = fetcher(t, start_s, end_s, False)
                eq_df = _normalize_ohlcv_frame(eq_raw, is_index=False)
                if eq_df.empty:
                    errors.append(f"{t} fetch returned empty")
                    continue
                eq_df = eq_df[eq_df["date"].isin(vni_new.index)].copy()
                if eq_df.empty:
                    continue
                eq_df["ticker"] = t
                eq_df["group"] = BANK_GROUPS.get(t, "private")
                eq_df["Adj Close"] = np.nan
                eq_df["VNI_Open"] = eq_df["date"].map(vni_new["Open"])
                eq_df["VNI_High"] = eq_df["date"].map(vni_new["High"])
                eq_df["VNI_Low"] = eq_df["date"].map(vni_new["Low"])
                eq_df["VNI_Close"] = eq_df["date"].map(vni_new["Close"])
                eq_df["VNI_Volume"] = eq_df["date"].map(vni_new["Volume"])
                eq_df["VNI_ret"] = eq_df["date"].map(vni_new["VNI_ret"])
                eq_df["data_source"] = vni_src
                eq_df["vni_data_source"] = vni_src
                eq_df["stock_data_source"] = eq_src
                add_chunks.append(eq_df)

            if add_chunks:
                appended = pd.concat(add_chunks, ignore_index=True)
                combined = pd.concat([base_df, appended], ignore_index=True)
                combined = (
                    combined.drop_duplicates(subset=["ticker", "date"], keep="last")
                    .sort_values(["ticker", "date"])
                    .reset_index(drop=True)
                )
                new_rows_added = int(len(combined) - len(base_df))
                base_df = combined

    # Ensure VNI_ret matches unique VNI_Close calendar strictly (avoids stitch drift)
    vni_cal = (
        base_df[["date", "VNI_Close"]]
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    vni_cal["VNI_ret"] = pd.to_numeric(vni_cal["VNI_Close"], errors="coerce").pct_change(fill_method=None)
    base_df["VNI_ret"] = base_df["date"].map(vni_cal.set_index("date")["VNI_ret"])

    base_df.to_parquet(live_mkt_path, index=False)
    tech_df = detect_market_regimes(build_technical_features(base_df))
    tech_df.to_parquet(live_tech_path, index=False)

    new_last_date = pd.to_datetime(base_df["date"].max()).strftime("%Y-%m-%d")
    meta = {
        "prev_last_date": last_date.strftime("%Y-%m-%d"),
        "latest_date": new_last_date,
        "total_rows": int(len(base_df)),
        "new_rows_added": int(new_rows_added),
        "errors": errors,
    }
    logger.info(
        f"Live OHLCV sync: latest_date={new_last_date}, new_rows={new_rows_added}, total_rows={len(base_df)}"
    )
    return tech_df, meta


_VN_EARNINGS_PAT = re.compile(r"bctc|báo\s+cáo\s+tài\s+chính|lợi\s+nhuận|lnst|lãi\s+ròng|kqkd|kết\s+quả\s+kinh\s+doanh", re.I)
_VN_DIVIDEND_PAT = re.compile(r"cổ\s+tức|tăng\s+vốn|chào\s+bán|phát\s+hành|thưởng\s+cổ\s+phiếu|esop|gdkhq|chốt\s+quyền", re.I)
_VN_GOV_PAT = re.compile(r"hđqt|đhđcđ|nghị\s+quyết|bổ\s+nhiệm|miễn\s+nhiệm|nhân\s+sự|chủ\s+tịch|tổng\s+giám\s+đốc|cbtt", re.I)
_VN_CREDIT_PAT = re.compile(r"tín\s+dụng|lãi\s+suất|nhnn|ngân\s+hàng\s+nhà\s+nước|tỷ\s+giá|trái\s+phiếu|huy\s+động|casa|room", re.I)
_VN_RISK_PAT = re.compile(r"nợ\s+xấu|xử\s+phạt|vi\s+phạm|thanh\s+tra|khởi\s+tố|kiện|rủi\s+ro|thu\s+hồi|thua\s+lỗ|sụt\s+giảm", re.I)

_VN_POS_HINTS = (
    "báo lãi", "lãi kỷ lục", "lãi tăng", "lợi nhuận tăng", "tăng trưởng", "vượt kế hoạch",
    "chia cổ tức", "trả cổ tức", "tăng vốn", "chấp thuận", "phê duyệt", "nâng hạng",
    "hạ lãi suất", "giảm lãi suất", "casa tăng", "tích cực", "bứt phá", "tăng mạnh",
)
_VN_NEG_HINTS = (
    "lỗ", "sụt giảm", "giảm mạnh", "lợi nhuận giảm", "lãi giảm", "nợ xấu tăng",
    "xử phạt", "vi phạm", "khởi tố", "bị phạt", "bán ròng", "giảm sàn", "thu hẹp",
)


def _enrich_pending_news_with_vn_rules(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Enrich `PENDING_LLM_EXTRACTION` news rows deterministically (0 tokens) without touching LLM/Admin rows."""
    if df is None or df.empty or "extraction_status" not in df.columns:
        return df, 0
    out = df.copy()
    mask = out["extraction_status"].astype(str) == "PENDING_LLM_EXTRACTION"
    if not mask.any():
        return out, 0

    enriched_cnt = 0
    for idx in out.index[mask]:
        title = str(out.at[idx, "title"] if "title" in out.columns else "")
        lead = str(out.at[idx, "lead"] if "lead" in out.columns else "")
        text = f"{title} {lead}".strip()
        low = text.lower()

        if _VN_RISK_PAT.search(low):
            ev_type = "risk_legal"
            mat = "high" if any(k in low for k in ("nợ xấu", "xử phạt", "khởi tố", "thua lỗ")) else "medium"
        elif _VN_EARNINGS_PAT.search(low):
            ev_type = "earnings"
            mat = "high"
        elif _VN_DIVIDEND_PAT.search(low):
            ev_type = "dividend_capital"
            mat = "high" if any(k in low for k in ("cổ tức", "tăng vốn", "chào bán")) else "medium"
        elif _VN_CREDIT_PAT.search(low):
            ev_type = "credit_macro_policy"
            mat = "medium"
        elif _VN_GOV_PAT.search(low):
            ev_type = "governance_management"
            mat = "medium"
        else:
            ev_type = "market_commentary"
            mat = "low"

        # Explicit guard: "giảm lãi suất" / "hạ lãi suất" is macro easing, NOT profit decline
        pos_hits = sum(1 for h in _VN_POS_HINTS if h in low)
        low_clean = re.sub(r"(?:giảm|hạ)\s+lãi\s+suất", "ha_lai_suat_macro", low)
        neg_hits = sum(1 for h in _VN_NEG_HINTS if h in low_clean)

        if pos_hits > neg_hits:
            sent = "positive"
            score = round(min(0.85, 0.35 + 0.15 * (pos_hits - neg_hits)), 2)
        elif neg_hits > pos_hits:
            sent = "negative"
            score = round(max(-0.85, -0.35 - 0.15 * (neg_hits - pos_hits)), 2)
        else:
            sent = "neutral"
            score = 0.0

        out.at[idx, "event_type"] = ev_type
        out.at[idx, "materiality"] = mat
        out.at[idx, "sentiment"] = sent
        out.at[idx, "sentiment_score"] = float(score)
        out.at[idx, "extraction_status"] = "RULE_VN_LEXICON"
        enriched_cnt += 1

    return out, enriched_cnt


def sync_live_news(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    market_df: Optional[pd.DataFrame] = None,
    live_dir: Optional[Path] = None,
    base_news_path: Optional[Path] = None,
    llm_provider: str = "gemini",
    llm_model: str = "gemini-3.1-flash-lite",
    max_new_llm: int = 15,
    extract_with_llm: bool = True,
    fetch_pages_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    llm_client: Optional[LLMClient] = None,
    include_rss: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch latest CafeF news/CBTT and multi-source RSS per bank, clean/map PIT effective_date, and extract delta."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    l_dir.mkdir(parents=True, exist_ok=True)
    live_news_path = l_dir / "live_news_structured.parquet"

    seed_path = live_news_path if live_news_path.is_file() else (
        Path(base_news_path) if base_news_path else (RESEARCH_DATA_DIR / "news_structured_pit.parquet")
    )
    existing_df = pd.read_parquet(seed_path).copy() if seed_path.is_file() else pd.DataFrame()
    known_ids = set(existing_df["article_id"].astype(str)) if not existing_df.empty else set()

    t_list = [str(t).upper().strip() for t in tickers]
    client_cafef = CafeFSymbolNewsClient(rate_limit_delay=0.35, timeout=15.0) if fetch_pages_fn is None else None
    raw_articles: List[Dict[str, Any]] = []
    errors: List[str] = []

    for t in t_list:
        try:
            items = fetch_pages_fn(t) if fetch_pages_fn is not None else client_cafef.fetch_page(t, page_index=1, page_size=20)
            for it in items:
                if not it.get("source_symbol"):
                    it["source_symbol"] = t
            raw_articles.extend(items)
        except Exception as exc:
            errors.append(f"{t}: {exc}")

    per_source_counts: Dict[str, int] = {"cafef_symbol_ajax": len(raw_articles)}
    sources_queried: List[str] = ["cafef_symbol_ajax"]
    if fetch_pages_fn is None and include_rss:
        rss_items, rss_counts, rss_errors = fetch_multi_source_rss_news()
        raw_articles.extend(rss_items)
        per_source_counts.update(rss_counts)
        sources_queried.extend([name for name, _ in DEFAULT_RSS_FEEDS])
        errors.extend(rss_errors)

    valid_raw, _ = clean_and_deduplicate_news(raw_articles)
    new_only = valid_raw[~valid_raw["article_id"].astype(str).isin(known_ids)].copy() if not valid_raw.empty else pd.DataFrame()

    llm_extracted_now = 0
    new_admin_now = 0
    new_structured_count = 0

    if not new_only.empty:
        if market_df is None:
            mkt_src = (l_dir / "live_market_merged.parquet") if (l_dir / "live_market_merged.parquet").is_file() else (RESEARCH_DATA_DIR / "market_merged.parquet")
            market_df = pd.read_parquet(mkt_src, columns=["date"])
        trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(market_df["date"]).dt.normalize().unique()))

        if "source_symbol" not in new_only.columns:
            new_only["source_symbol"] = np.nan
        missing_sym = new_only["source_symbol"].isna() | (new_only["source_symbol"].astype(str).str.strip() == "")
        if missing_sym.any():
            if "ticker" in new_only.columns:
                new_only.loc[missing_sym, "source_symbol"] = (
                    new_only.loc[missing_sym, "ticker"].astype(str).str.upper().str.strip()
                )
            elif "ticker_candidates" in new_only.columns:
                new_only.loc[missing_sym, "source_symbol"] = new_only.loc[missing_sym, "ticker_candidates"].apply(
                    lambda c: str(c[0]).upper() if isinstance(c, (list, tuple, np.ndarray)) and len(c) > 0 else str(c).upper()
                )
        new_only["source_symbol"] = new_only["source_symbol"].astype(str).str.upper().str.strip()
        new_only = new_only[new_only["source_symbol"].isin(t_list)].reset_index(drop=True)

        prepared = prepare_pit_news_table(new_only, trading_days=trading_dates)
        if not prepared.empty:
            non_admin = prepared[prepared["doc_category"] != "DISCLOSURE_ADMIN"]
            skip_ids: set[str] = set()
            if max_new_llm > 0 and len(non_admin) > max_new_llm:
                newest_ids = set(
                    non_admin.sort_values("published_at", ascending=False).head(max_new_llm)["article_id"].astype(str)
                )
                skip_ids = set(non_admin["article_id"].astype(str)) - newest_ids

            if extract_with_llm and len(non_admin) > 0:
                eff_client = llm_client or LLMClient(
                    provider=llm_provider,
                    model_name=llm_model,
                    cache_dir=OUTPUTS_DIR / "cache" / "news_extract",
                    temperature=0.0,
                    seed=42,
                    num_ctx=4096,
                    num_predict=None,
                )
                extracted_new = extract_structured_news(
                    prepared,
                    client=eff_client,
                    batch_size=5,
                    skip_article_ids=skip_ids,
                )
            else:
                extracted_new = prepared.copy()
                extracted_new["sentiment"] = "neutral"
                extracted_new["sentiment_score"] = 0.0
                extracted_new["event_type"] = np.where(
                    extracted_new["doc_category"] == "DISCLOSURE_ADMIN", "routine_admin", "market_commentary"
                )
                extracted_new["materiality"] = "low"
                extracted_new["summary_en"] = extracted_new["title"].astype(str).str.slice(0, 200)
                extracted_new["extraction_status"] = np.where(
                    extracted_new["doc_category"] == "DISCLOSURE_ADMIN", "RULE_ROUTINE_ADMIN", "PENDING_LLM_EXTRACTION"
                )

            llm_extracted_now = int((extracted_new["extraction_status"] == "LLM_EXTRACTED").sum())
            new_admin_now = int((extracted_new["extraction_status"] == "RULE_ROUTINE_ADMIN").sum())
            new_structured_count = int(len(extracted_new))

            merged_news = merge_structured_news(existing_df, extracted_new) if not existing_df.empty else extracted_new
            # Preserve existing rows alongside newly appended rows cleanly
            if not existing_df.empty:
                merged_news = (
                    pd.concat([existing_df, extracted_new], ignore_index=True)
                    .drop_duplicates(subset=["article_id", "ticker"], keep="last")
                    .sort_values(["ticker", "effective_date", "published_at"])
                    .reset_index(drop=True)
                )
            existing_df = merged_news

    if not existing_df.empty:
        existing_df, vn_rule_enriched_now = _enrich_pending_news_with_vn_rules(existing_df)
        if "ticker_candidates" in existing_df.columns:
            existing_df["ticker_candidates"] = existing_df["ticker_candidates"].apply(
                lambda x: list(x) if isinstance(x, (list, tuple, set, np.ndarray)) else ([str(x)] if pd.notna(x) else [])
            )
        existing_df.to_parquet(live_news_path, index=False)
    else:
        vn_rule_enriched_now = 0

    max_pub = (
        str(pd.to_datetime(existing_df["published_at"], utc=True, errors="coerce").max())
        if not existing_df.empty
        else "N/A"
    )
    meta = {
        "fetched_raw_count": int(len(raw_articles)),
        "new_unique_rows_added": int(new_structured_count),
        "llm_extracted_now": int(llm_extracted_now),
        "rule_admin_now": int(new_admin_now),
        "vn_rule_enriched_now": int(vn_rule_enriched_now),
        "total_live_news_rows": int(len(existing_df)),
        "latest_published_at": max_pub,
        "sources_queried": sources_queried,
        "per_source_counts": per_source_counts,
        "errors": errors,
    }
    logger.info(
        f"Live News sync: new_rows={new_structured_count} (LLM={llm_extracted_now}, admin={new_admin_now}), "
        f"total={len(existing_df)}"
    )
    return existing_df, meta


def _parse_quarter_label(col_name: Any) -> Optional[str]:
    s = str(col_name).strip().upper()
    m = re.search(r"(20\d{2})[-_/ ]?Q([1-4])", s)
    if m:
        return f"{m.group(1)}-Q{m.group(2)}"
    m2 = re.search(r"Q([1-4])[-_/ ]?(20\d{2})", s)
    if m2:
        return f"{m2.group(2)}-Q{m2.group(1)}"
    return None


def _quarter_end_timestamp(fiscal_period: str) -> pd.Timestamp:
    m = re.match(r"^(20\d{2})-Q([1-4])$", str(fiscal_period).strip())
    if not m:
        return pd.NaT
    yr = int(m.group(1))
    q = int(m.group(2))
    month_day = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[q]
    return pd.Timestamp(f"{yr}-{month_day}")


def _next_strict_trading_session(
    dt_val: Any,
    sorted_cal: Optional[pd.DatetimeIndex],
) -> pd.Timestamp:
    if pd.isna(dt_val) or str(dt_val).strip() == "":
        return pd.NaT
    ts = pd.to_datetime(dt_val, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    ts = ts.tz_localize(None).normalize() if ts.tzinfo else ts.normalize()
    if sorted_cal is not None and len(sorted_cal) > 0:
        idx = int(np.searchsorted(sorted_cal, ts, side="right"))
        if idx < len(sorted_cal):
            return pd.Timestamp(sorted_cal[idx]).normalize()
    nxt = ts + pd.Timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += pd.Timedelta(days=1)
    return nxt


def _extract_bctc_quarter_from_title(title: str) -> Optional[str]:
    t = str(title or "")
    # Arabic or Roman quarter (e.g. "Quý 3/2025", "quý III năm 2025", "Q4/2026")
    m_ar = re.search(r"(?:quý|q)\s*([1-4])\s*[/\- năm]*\s*(20\d{2})", t, re.I)
    if m_ar:
        return f"{m_ar.group(2)}-Q{m_ar.group(1)}"
    m_yr_q = re.search(r"(20\d{2})\s*[-/ ]?q([1-4])", t, re.I)
    if m_yr_q:
        return f"{m_yr_q.group(1)}-Q{m_yr_q.group(2)}"
    m_rom = re.search(r"quý\s*(IV|III|II|I)\s*[/\- năm]*\s*(20\d{2})", t, re.I)
    if m_rom:
        rom_map = {"I": "1", "II": "2", "III": "3", "IV": "4"}
        return f"{m_rom.group(2)}-Q{rom_map[m_rom.group(1).upper()]}"
    m_6m = re.search(r"(?:bán\s+niên|6\s+tháng)\D{0,20}(20\d{2})", t, re.I)
    if m_6m:
        return f"{m_6m.group(1)}-Q2"
    m_9m = re.search(r"9\s+tháng\D{0,20}(20\d{2})", t, re.I)
    if m_9m:
        return f"{m_9m.group(1)}-Q3"
    m_yr = re.search(r"(?:cả\s+năm|kiểm\s+toán\s+năm|tài\s+chính\s+năm)\D{0,15}(20\d{2})", t, re.I)
    if m_yr:
        return f"{m_yr.group(1)}-Q4"
    return None


def _parse_cafef_bctc_payload(
    ticker: str,
    inc_payload: Dict[str, Any],
    bs_payload: Dict[str, Any],
    min_period: str = "2019-Q1",
) -> pd.DataFrame:
    """Parse CafeF `FinanceReport.ashx` Income (Type=1) and Balance Sheet (Type=2) JSON into billion VND."""
    by_period: Dict[str, Dict[str, Any]] = {}

    def _ingest(payload: Optional[Dict[str, Any]]) -> None:
        if not isinstance(payload, dict):
            return
        vals = (payload.get("Data") or {}).get("Value") or []
        for entry in vals:
            try:
                yr = int(entry.get("Year"))
                q = int(entry.get("Quater"))
            except (TypeError, ValueError):
                continue
            if q not in (1, 2, 3, 4):
                continue
            fp = f"{yr}-Q{q}"
            if fp < min_period:
                continue
            rec = by_period.setdefault(fp, {"ticker": ticker, "fiscal_period": fp})
            for item in entry.get("Value") or []:
                code = str(item.get("Code") or "").strip()
                raw_v = item.get("Value")
                try:
                    num = float(raw_v) / 1_000_000.0 if raw_v is not None else np.nan
                except (TypeError, ValueError):
                    num = np.nan
                if code:
                    rec[code] = num

    _ingest(inc_payload)
    _ingest(bs_payload)
    if not by_period:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for fp in sorted(by_period.keys()):
        r = by_period[fp]
        tot_inc = r.get("TotalIncome", np.nan)
        tot_exp = r.get("TongChiPhi", np.nan)
        nii_proxy = (
            max(0.0, float(tot_inc) - float(tot_exp))
            if (pd.notna(tot_inc) and pd.notna(tot_exp))
            else np.nan
        )
        net_loans = r.get("TienChoVay", np.nan)
        net_inc = r.get("NetIncome", np.nan)
        rows.append({
            "ticker": ticker,
            "fiscal_period": fp,
            "fiscal_period_end": _quarter_end_timestamp(fp),
            "announce_date": pd.NaT,
            "available_date": pd.NaT,
            "report_basis": "consolidated",
            "pit_status": "CAFEF_RAW_HISTORICAL",
            "pit_eligible": False,
            "pit_mode": "BLOCKED_UNDATED",
            "total_assets_bil": r.get("TotalAsset", np.nan),
            "equity_bil": r.get("VonQui", np.nan),
            "net_loans_bil": net_loans,
            "gross_loans_bil": net_loans,
            "customer_deposits_bil": r.get("TienGui", np.nan),
            "securities_bil": r.get("DauTuCK", np.nan),
            "loan_loss_provision_bil": np.nan,
            "net_interest_income_bil": nii_proxy,
            "total_income_bil": tot_inc,
            "total_expense_bil": tot_exp,
            "profit_before_tax_bil": r.get("TotalProfit", np.nan),
            "profit_after_tax_bil": net_inc,
            "parent_profit_bil": net_inc,
            "is_full_ttm": False,
        })
    return pd.DataFrame(rows)


def fetch_cafef_quarterly_bctc(
    ticker: str,
    total_rows: int = 36,
    timeout: float = 12.0,
) -> pd.DataFrame:
    """Fetch quarterly Income Statement + Balance Sheet from CafeF `FinanceReport.ashx`."""
    url = "https://cafef.vn/du-lieu/Ajax/PageNew/FinanceReport.ashx"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    now_vn = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh")
    cur_q = (now_vn.month - 1) // 3 + 1
    end_date_param = f"{cur_q}-{now_vn.year}"

    payloads: Dict[int, Dict[str, Any]] = {}
    for typ in (1, 2):
        time.sleep(0.2)
        res = requests.get(
            url,
            params={
                "Symbol": ticker,
                "Type": typ,
                "TotalRow": int(total_rows),
                "EndDate": end_date_param,
                "ReportType": "Q",
                "Sort": "DESC",
            },
            headers=headers,
            timeout=timeout,
        )
        res.raise_for_status()
        payloads[typ] = res.json()

    return _parse_cafef_bctc_payload(ticker=ticker, inc_payload=payloads[1], bs_payload=payloads[2])


def _recompute_bctc_ratios_and_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing TTM ratios & YoY/QoQ growth across merged 2019..2026 history, keeping V12 ratios intact."""
    if df is None or df.empty:
        return df

    out_parts: List[pd.DataFrame] = []
    for _, g in df.groupby("ticker", sort=False):
        g = g.sort_values("fiscal_period").reset_index(drop=True).copy()

        for col in (
            "profit_after_tax_bil", "equity_bil", "total_assets_bil",
            "net_loans_bil", "customer_deposits_bil", "net_interest_income_bil",
            "total_income_bil", "total_expense_bil", "securities_bil",
            "roa_ttm", "roe_ttm", "nim_ttm", "cir_proxy", "ldr_proxy",
            "equity_to_assets", "financial_leverage", "loans_to_assets", "securities_to_assets",
            "asset_growth_qoq", "credit_growth_qoq", "equity_growth_qoq", "profit_growth_qoq",
            "asset_growth_yoy", "credit_growth_yoy", "equity_growth_yoy", "profit_growth_yoy",
        ):
            if col not in g.columns:
                g[col] = np.nan

        pat = pd.to_numeric(g["profit_after_tax_bil"], errors="coerce")
        eq = pd.to_numeric(g["equity_bil"], errors="coerce")
        assets = pd.to_numeric(g["total_assets_bil"], errors="coerce")
        loans = pd.to_numeric(g["net_loans_bil"], errors="coerce")
        dep = pd.to_numeric(g["customer_deposits_bil"], errors="coerce")
        nii = pd.to_numeric(g["net_interest_income_bil"], errors="coerce")
        sec = pd.to_numeric(g["securities_bil"], errors="coerce").fillna(0.0)
        tot_inc = pd.to_numeric(g["total_income_bil"], errors="coerce")
        tot_exp = pd.to_numeric(g["total_expense_bil"], errors="coerce")

        pat_ttm = pat.rolling(4, min_periods=4).sum()
        nii_ttm = nii.rolling(4, min_periods=4).sum()
        avg_eq = eq.rolling(4, min_periods=4).mean()
        avg_ast = assets.rolling(4, min_periods=4).mean()
        avg_earn_ast = (loans.fillna(0.0) + sec).rolling(4, min_periods=4).mean()

        g["roe_ttm"] = pd.to_numeric(g["roe_ttm"], errors="coerce").fillna(pat_ttm / avg_eq.replace(0.0, np.nan))
        g["roa_ttm"] = pd.to_numeric(g["roa_ttm"], errors="coerce").fillna(pat_ttm / avg_ast.replace(0.0, np.nan))
        g["nim_ttm"] = pd.to_numeric(g["nim_ttm"], errors="coerce").fillna(nii_ttm / avg_earn_ast.replace(0.0, np.nan))
        cir_calc = tot_exp.rolling(4, min_periods=4).sum() / tot_inc.rolling(4, min_periods=4).sum().replace(0.0, np.nan)
        g["cir_proxy"] = pd.to_numeric(g["cir_proxy"], errors="coerce").fillna(cir_calc)
        g["ldr_proxy"] = pd.to_numeric(g["ldr_proxy"], errors="coerce").fillna(loans / dep.replace(0.0, np.nan))
        g["equity_to_assets"] = pd.to_numeric(g["equity_to_assets"], errors="coerce").fillna(eq / assets.replace(0.0, np.nan))
        g["financial_leverage"] = pd.to_numeric(g["financial_leverage"], errors="coerce").fillna(assets / eq.replace(0.0, np.nan))
        g["loans_to_assets"] = pd.to_numeric(g["loans_to_assets"], errors="coerce").fillna(loans / assets.replace(0.0, np.nan))
        g["securities_to_assets"] = pd.to_numeric(g["securities_to_assets"], errors="coerce").fillna(sec / assets.replace(0.0, np.nan))

        if "is_full_ttm" in g.columns:
            g["is_full_ttm"] = g["is_full_ttm"].fillna(False).astype(bool) | pat_ttm.notna()

        # QoQ & YoY growth (fills all 2024-Q4..2025-Q3 missing YoY values when 2019..2024-Q3 are present!)
        def _safe_pct(s: pd.Series, periods: int) -> pd.Series:
            prev = s.shift(periods)
            return np.where(prev.notna() & (prev.abs() > 1e-6), (s - prev) / prev.abs(), np.nan)

        g["asset_growth_qoq"] = pd.to_numeric(g["asset_growth_qoq"], errors="coerce").fillna(pd.Series(_safe_pct(assets, 1), index=g.index))
        g["credit_growth_qoq"] = pd.to_numeric(g["credit_growth_qoq"], errors="coerce").fillna(pd.Series(_safe_pct(loans, 1), index=g.index))
        g["equity_growth_qoq"] = pd.to_numeric(g["equity_growth_qoq"], errors="coerce").fillna(pd.Series(_safe_pct(eq, 1), index=g.index))
        g["profit_growth_qoq"] = pd.to_numeric(g["profit_growth_qoq"], errors="coerce").fillna(pd.Series(_safe_pct(pat, 1), index=g.index))

        g["asset_growth_yoy"] = pd.to_numeric(g["asset_growth_yoy"], errors="coerce").fillna(pd.Series(_safe_pct(assets, 4), index=g.index))
        g["credit_growth_yoy"] = pd.to_numeric(g["credit_growth_yoy"], errors="coerce").fillna(pd.Series(_safe_pct(loans, 4), index=g.index))
        g["equity_growth_yoy"] = pd.to_numeric(g["equity_growth_yoy"], errors="coerce").fillna(pd.Series(_safe_pct(eq, 4), index=g.index))
        g["profit_growth_yoy"] = pd.to_numeric(g["profit_growth_yoy"], errors="coerce").fillna(pd.Series(_safe_pct(pat, 4), index=g.index))

        out_parts.append(g)

    merged = pd.concat(out_parts, ignore_index=True)
    return merged.sort_values(["ticker", "fiscal_period"]).reset_index(drop=True)


def _default_vnstock_fund_fetch(ticker: str) -> Dict[str, pd.DataFrame]:
    from vnstock import Fundamental

    f = Fundamental()
    time.sleep(0.6)
    inc = f.equity(ticker).income_statement(period="quarter")
    time.sleep(0.4)
    bal = f.equity(ticker).balance_sheet(period="quarter")
    return {"income": inc, "balance": bal}


def sync_live_fundamentals(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    market_calendar: Optional[pd.DatetimeIndex] = None,
    live_dir: Optional[Path] = None,
    news_df: Optional[pd.DataFrame] = None,
    fund_fetch_fn: Optional[Callable[[str], Dict[str, pd.DataFrame]]] = None,
    include_cafef_bctc: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sync multi-year BCTC (2020->latest via CafeF + V12 PIT), unlock confirmed dates, and detect new filings."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    l_dir.mkdir(parents=True, exist_ok=True)
    live_fund_path = l_dir / "live_fundamentals_pit.parquet"

    if live_fund_path.is_file():
        fund_df = pd.read_parquet(live_fund_path).copy()
    else:
        strict_df, _ = build_track_b_pit_fundamental_tables(market_calendar=market_calendar)
        fund_df = strict_df.copy()

    t_list = [str(t).upper().strip() for t in tickers]
    today_ts = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()
    sorted_cal = (
        pd.DatetimeIndex(sorted(pd.to_datetime(market_calendar).normalize().unique()))
        if market_calendar is not None and len(market_calendar) > 0
        else None
    )

    latest_per_ticker: Dict[str, str] = {}
    new_quarters_found: List[str] = []
    detected_bctc_disclosures: List[str] = []
    cafef_historical_added = 0
    errors: List[str] = []

    # 0. Fix V12 rows marked CONFIRMED_* with valid announce_date whose available_date remained NaT (e.g. VCB 2026-Q3)
    if not fund_df.empty and "pit_status" in fund_df.columns and "announce_date" in fund_df.columns:
        conf_fix_mask = (
            (~fund_df["pit_eligible"].fillna(False))
            & fund_df["pit_status"].astype(str).str.startswith("CONFIRMED_")
            & pd.to_datetime(fund_df["announce_date"], errors="coerce").notna()
        )
        for idx in fund_df.index[conf_fix_mask]:
            avail_ts = _next_strict_trading_session(fund_df.at[idx, "announce_date"], sorted_cal)
            if pd.notna(avail_ts):
                fund_df.at[idx, "available_date"] = avail_ts
                fund_df.at[idx, "pit_eligible"] = True
                fund_df.at[idx, "pit_mode"] = "V12_CONFIRMED_IR_NEXT_SESSION"
                detected_bctc_disclosures.append(
                    f"{fund_df.at[idx, 'ticker']}:{fund_df.at[idx, 'fiscal_period']}@{avail_ts.strftime('%Y-%m-%d')}"
                )

    # 1. Fetch CafeF multi-year quarterly BCTC (2019-Q1 .. latest) when running live without mocked fetcher
    used_cafef_bctc = False
    if fund_fetch_fn is None and include_cafef_bctc:
        cafef_frames: List[pd.DataFrame] = []
        for t in t_list:
            try:
                cf_df = fetch_cafef_quarterly_bctc(t)
                if not cf_df.empty:
                    cafef_frames.append(cf_df)
            except Exception as exc:
                errors.append(f"cafef_bctc_{t}: {exc}")

        if cafef_frames:
            used_cafef_bctc = True
            cf_all = pd.concat(cafef_frames, ignore_index=True)
            existing_keys = set(
                zip(fund_df["ticker"].astype(str), fund_df["fiscal_period"].astype(str))
            ) if not fund_df.empty else set()
            max_existing_by_t = (
                fund_df.groupby("ticker")["fiscal_period"].max().to_dict()
                if not fund_df.empty
                else {}
            )
            has_2020_base = any(fp >= "2020-Q1" and fp < "2024-Q4" for _, fp in existing_keys)
            add_rows = cf_all[
                ~cf_all.apply(lambda r: (str(r["ticker"]), str(r["fiscal_period"])) in existing_keys, axis=1)
            ].copy()
            if has_2020_base and not add_rows.empty:
                add_rows = add_rows[add_rows["fiscal_period"].astype(str) >= "2020-Q1"].copy()
            if not add_rows.empty:
                for _, nr in add_rows.iterrows():
                    tk = str(nr["ticker"])
                    fp = str(nr["fiscal_period"])
                    if fp > str(max_existing_by_t.get(tk, "0000-Q0")):
                        new_quarters_found.append(f"{tk}:{fp}")
                    elif fp >= "2020-Q1":
                        cafef_historical_added += 1
                fund_df = pd.concat([fund_df, add_rows], ignore_index=True)

            fund_df = _recompute_bctc_ratios_and_growth(fund_df)
            # Drop 2019 warmup rows after 4Q TTM & YoY are computed
            fund_df = fund_df[fund_df["fiscal_period"].astype(str) >= "2020-Q1"].reset_index(drop=True)

    # 2. Inspect CafeF news/disclosures for official BCTC filings across all quarters
    bctc_pat = re.compile(r"\bbctc\b|báo\s+cáo\s+tài\s+chính|kết\s+quả\s+kinh\s+doanh", re.IGNORECASE)
    if news_df is not None and not news_df.empty and "title" in news_df.columns:
        nd = news_df.copy()
        nd["ticker_up"] = nd["ticker"].astype(str).str.upper().str.strip()
        bctc_rows = nd[nd["ticker_up"].isin(t_list) & nd["title"].fillna("").str.contains(bctc_pat)]
        for _, nrow in bctc_rows.iterrows():
            title = str(nrow.get("title") or "")
            tk = str(nrow["ticker_up"])
            fp = _extract_bctc_quarter_from_title(title)
            if not fp:
                continue
            eff_dt = pd.to_datetime(nrow.get("effective_date"), errors="coerce")
            if pd.isna(eff_dt):
                eff_dt = today_ts
            else:
                eff_dt = eff_dt.tz_localize(None).normalize() if eff_dt.tzinfo else eff_dt.normalize()

            mask = (fund_df["ticker"] == tk) & (fund_df["fiscal_period"] == fp)
            if mask.any():
                cur_status = str(fund_df.loc[mask, "pit_status"].iloc[0])
                is_elig = bool(fund_df.loc[mask, "pit_eligible"].all())
                if (not is_elig) or cur_status in {"CAFEF_RAW_HISTORICAL", "STATUTORY_DEADLINE_CONSERVATIVE_PIT"}:
                    fund_df.loc[mask, "pit_eligible"] = True
                    fund_df.loc[mask, "announce_date"] = eff_dt.strftime("%Y-%m-%d")
                    fund_df.loc[mask, "available_date"] = eff_dt
                    fund_df.loc[mask, "pit_status"] = "VERIFIED_PIT" if not is_elig else "VERIFIED_CAFEF_CBTT"
                    fund_df.loc[mask, "pit_mode"] = "CAFEF_LIVE_BCTC_DISCLOSURE_OBSERVED"
                    detected_bctc_disclosures.append(f"{tk}:{fp}@{eff_dt.strftime('%Y-%m-%d')}")
            else:
                t_sub = fund_df[fund_df["ticker"] == tk]
                cur_max = str(t_sub["fiscal_period"].max()) if not t_sub.empty else "0000-Q0"
                if fp > cur_max:
                    base_row = t_sub.sort_values("fiscal_period").iloc[-1].to_dict() if not t_sub.empty else {"ticker": tk}
                    base_row["fiscal_period"] = fp
                    base_row["fiscal_period_end"] = _quarter_end_timestamp(fp)
                    base_row["announce_date"] = eff_dt.strftime("%Y-%m-%d")
                    base_row["available_date"] = eff_dt
                    base_row["pit_eligible"] = True
                    base_row["pit_status"] = "VERIFIED_LIVE_CAFEF_DISCLOSURE"
                    base_row["pit_mode"] = "CAFEF_LIVE_BCTC_DISCLOSURE_OBSERVED"
                    fund_df = pd.concat([fund_df, pd.DataFrame([base_row])], ignore_index=True)
                    new_quarters_found.append(f"{tk}:{fp}")
                    detected_bctc_disclosures.append(f"{tk}:{fp}@{eff_dt.strftime('%Y-%m-%d')}")

    # 3. Conservative statutory deadline PIT unlock for remaining historical/past quarters (live enrichment mode only)
    if used_cafef_bctc and not fund_df.empty:
        rem_mask = ~fund_df["pit_eligible"].fillna(False)
        for idx in fund_df.index[rem_mask]:
            fp = str(fund_df.at[idx, "fiscal_period"])
            f_end = pd.to_datetime(fund_df.at[idx, "fiscal_period_end"], errors="coerce")
            if pd.isna(f_end):
                f_end = _quarter_end_timestamp(fp)
                fund_df.at[idx, "fiscal_period_end"] = f_end
            if pd.isna(f_end):
                continue
            lag_days = 90 if fp.endswith("-Q4") else 45
            deadline = f_end + pd.Timedelta(days=lag_days)
            if deadline <= today_ts:
                avail_ts = _next_strict_trading_session(deadline, sorted_cal)
                if pd.isna(fund_df.at[idx, "announce_date"]) or str(fund_df.at[idx, "announce_date"]).strip() in {"", "nan", "NaT", "None"}:
                    fund_df.at[idx, "announce_date"] = deadline.strftime("%Y-%m-%d")
                fund_df.at[idx, "available_date"] = avail_ts
                fund_df.at[idx, "pit_eligible"] = True
                fund_df.at[idx, "pit_status"] = "STATUTORY_DEADLINE_CONSERVATIVE_PIT"
                fund_df.at[idx, "pit_mode"] = "STATUTORY_DEADLINE_CONSERVATIVE_PIT"

    # 4. Check vnstock Fundamental ONLY when running v6 with configured fhsc key (or mocked fetch_fn)
    rt = detect_vnstock_runtime()
    can_vnstock_fund = (fund_fetch_fn is not None) or (
        rt.installed and rt.major_generation >= 6 and "fhsc" in rt.available_v6_providers
    )
    fetcher = fund_fetch_fn or _default_vnstock_fund_fetch

    for t in t_list:
        t_sub = fund_df[fund_df["ticker"] == t]
        cur_latest = str(t_sub["fiscal_period"].max()) if not t_sub.empty else "0000-Q0"
        latest_per_ticker[t] = cur_latest
        if not can_vnstock_fund:
            continue
        try:
            res = fetcher(t)
            inc = res.get("income", pd.DataFrame())
            bal = res.get("balance", pd.DataFrame())
            remote_periods: set[str] = set()
            for df_part in (inc, bal):
                if df_part is None or df_part.empty:
                    continue
                for col in df_part.columns:
                    qlab = _parse_quarter_label(col)
                    if qlab:
                        remote_periods.add(qlab)
                if "fiscal_period" in df_part.columns or "period" in df_part.columns:
                    pcol = "fiscal_period" if "fiscal_period" in df_part.columns else "period"
                    for val in df_part[pcol].dropna():
                        qlab = _parse_quarter_label(val)
                        if qlab:
                            remote_periods.add(qlab)

            newer = sorted([p for p in remote_periods if p > cur_latest])
            for np_q in newer:
                if not t_sub.empty:
                    base_row = t_sub.sort_values("fiscal_period").iloc[-1].to_dict()
                else:
                    base_row = {"ticker": t}
                base_row["fiscal_period"] = np_q
                base_row["available_date"] = today_ts
                base_row["pit_eligible"] = True
                base_row["pit_status"] = "VERIFIED_LIVE_VNSTOCK"
                base_row["pit_mode"] = "LIVE_REALTIME_OBSERVED"
                fund_df = pd.concat([fund_df, pd.DataFrame([base_row])], ignore_index=True)
                new_quarters_found.append(f"{t}:{np_q}")
                latest_per_ticker[t] = np_q
        except Exception as exc:
            errors.append(f"{t}: {exc}")

    fund_df = fund_df.sort_values(["ticker", "fiscal_period"]).reset_index(drop=True)
    if "announce_date" in fund_df.columns:
        fund_df["announce_date"] = fund_df["announce_date"].fillna("").astype(str).str.slice(0, 10)
    fund_df.to_parquet(live_fund_path, index=False)

    primary_statuses = {
        "CONFIRMED_HOSE_DISCLOSURE", "CONFIRMED_IR_PORTAL", "CONFIRMED_OFFICIAL_PDF",
        "VERIFIED_PIT", "VERIFIED_CAFEF_CBTT", "VERIFIED_LIVE_CAFEF_DISCLOSURE", "VERIFIED_LIVE_VNSTOCK",
    }
    meta = {
        "first_quarter": str(fund_df["fiscal_period"].min()) if not fund_df.empty else "",
        "latest_quarter": str(fund_df["fiscal_period"].max()) if not fund_df.empty else "",
        "latest_quarter_by_ticker": latest_per_ticker,
        "new_quarters_found": new_quarters_found,
        "cafef_historical_added": int(cafef_historical_added),
        "detected_bctc_disclosures": detected_bctc_disclosures,
        "verified_primary_rows": int(fund_df["pit_status"].isin(primary_statuses).sum()) if "pit_status" in fund_df.columns else 0,
        "statutory_pit_rows": int((fund_df["pit_status"] == "STATUTORY_DEADLINE_CONSERVATIVE_PIT").sum()) if "pit_status" in fund_df.columns else 0,
        "total_rows": int(len(fund_df)),
        "eligible_rows": int(fund_df["pit_eligible"].sum()) if "pit_eligible" in fund_df.columns else 0,
        "errors": errors,
    }
    logger.info(
        f"Live BCTC sync: span={meta['first_quarter']}..{meta['latest_quarter']}, "
        f"eligible={meta['eligible_rows']}/{meta['total_rows']}, new={new_quarters_found or 'none'}"
    )
    return fund_df, meta


def _parse_cafef_events_payload(ticker: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse CafeF `LichSuKien.ashx` JSON into standardized corporate event records."""
    if not isinstance(payload, dict):
        return []
    items = payload.get("Data") or []
    records: List[Dict[str, Any]] = []
    for it in items:
        dt_vn = parse_dotnet_epoch_ms(it.get("Time"))
        if dt_vn is None or pd.isna(dt_vn):
            continue
        ex_dt = dt_vn.tz_localize(None).normalize() if dt_vn.tzinfo else dt_vn.normalize()
        ann_dt = ex_dt - pd.Timedelta(days=15)
        texts = it.get("Text") or []
        if isinstance(texts, str):
            texts = [texts]
        for raw_txt in texts:
            txt = clean_text(str(raw_txt))
            if not txt:
                continue
            ev_type = classify_event_type("", txt)
            m_val = re.search(r"([0-9]+(?::[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)?%?)", txt)
            val_txt = m_val.group(1) if m_val else ""
            val_num = np.nan
            if "%" in val_txt:
                try:
                    val_num = float(val_txt.replace("%", "").replace(",", "."))
                except ValueError:
                    val_num = np.nan
            elif ":" in val_txt:
                parts = val_txt.split(":")
                try:
                    a = float(parts[0].replace(",", "."))
                    b = float(parts[1].replace(",", "."))
                    if a > 0:
                        val_num = round(b / a * 100.0, 2)
                except ValueError:
                    val_num = np.nan

            records.append({
                "ticker": str(ticker).upper().strip(),
                "event_type": ev_type,
                "announce_date": ann_dt,
                "ex_date": ex_dt,
                "record_date": pd.NaT,
                "value": val_num,
                "value_text": val_txt,
                "raw_text": txt,
                "source": "cafef_lichsukien",
            })
    return records


def sync_live_corporate_events(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    live_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    fetch_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sync dividends, stock splits, rights & share issuance events from CafeF `LichSuKien.ashx`."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
    l_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    live_ev_path = l_dir / "live_corporate_events.parquet"
    proc_ev_path = p_dir / "corporate_events.parquet"

    url = "https://cafef.vn/du-lieu/Ajax/PageNew/LichSuKien.ashx"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}

    all_records: List[Dict[str, Any]] = []
    errors: List[str] = []
    t_list = [str(t).upper().strip() for t in tickers]

    for tk in t_list:
        try:
            if fetch_fn is not None:
                payload = fetch_fn(tk)
            else:
                time.sleep(0.2)
                res = requests.get(url, params={"Symbol": tk}, headers=headers, timeout=12.0)
                res.raise_for_status()
                payload = res.json()
            all_records.extend(_parse_cafef_events_payload(tk, payload))
        except Exception as exc:
            errors.append(f"{tk}: {exc}")

    existing_df = pd.read_parquet(live_ev_path) if live_ev_path.is_file() else pd.DataFrame()
    new_df = pd.DataFrame(all_records)
    if not existing_df.empty and not new_df.empty:
        ev_df = pd.concat([existing_df, new_df], ignore_index=True)
    elif not new_df.empty:
        ev_df = new_df
    else:
        ev_df = existing_df

    if not ev_df.empty:
        ev_df["ex_date"] = pd.to_datetime(ev_df["ex_date"], errors="coerce").dt.normalize()
        ev_df["announce_date"] = pd.to_datetime(ev_df["announce_date"], errors="coerce").dt.normalize()
        ev_df = (
            ev_df.drop_duplicates(subset=["ticker", "ex_date", "raw_text"], keep="last")
            .sort_values(["ex_date", "ticker"], ascending=[False, True])
            .reset_index(drop=True)
        )
        ev_df.to_parquet(live_ev_path, index=False)
        ev_df[["ticker", "event_type", "announce_date", "ex_date", "record_date", "value", "raw_text", "source"]].to_parquet(
            proc_ev_path, index=False
        )

    meta = {
        "total_events": int(len(ev_df)),
        "by_type": ev_df["event_type"].value_counts().to_dict() if not ev_df.empty else {},
        "errors": errors,
    }
    logger.info(f"Live Corporate Events sync: total={meta['total_events']}, by_type={meta['by_type']}")
    return ev_df, meta


def sync_all_live_data(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    live_dir: Optional[Path] = None,
    llm_provider: str = "gemini",
    llm_model: str = "gemini-3.1-flash-lite",
    max_new_llm_news: int = 15,
    extract_news_with_llm: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full live OHLCV + News + BCTC + Corporate Events sync and save manifest to `data/live/`."""
    l_dir = Path(live_dir) if live_dir else (DATA_DIR / "live")
    l_dir.mkdir(parents=True, exist_ok=True)

    tech_df, ohlcv_meta = sync_live_ohlcv(tickers=tickers, live_dir=l_dir)
    cal = pd.DatetimeIndex(sorted(pd.to_datetime(tech_df["date"]).dt.normalize().unique()))

    news_df, news_meta = sync_live_news(
        tickers=tickers,
        market_df=tech_df,
        live_dir=l_dir,
        llm_provider=llm_provider,
        llm_model=llm_model,
        max_new_llm=max_new_llm_news,
        extract_with_llm=extract_news_with_llm,
    )
    fund_df, fund_meta = sync_live_fundamentals(
        tickers=tickers,
        market_calendar=cal,
        live_dir=l_dir,
        news_df=news_df,
    )
    _, events_meta = sync_live_corporate_events(
        tickers=tickers,
        live_dir=l_dir,
    )

    manifest = {
        "synced_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
        "sources": [
            "CafeF OHLCV / vnstock",
            "CafeF BCTC",
            "CafeF Sự kiện",
            "CafeF CBTT",
            "CafeF RSS",
            "Vietstock RSS",
            "VnExpress RSS",
        ],
        "ohlcv": ohlcv_meta,
        "news": news_meta,
        "fundamentals": fund_meta,
        "events": events_meta,
    }
    (l_dir / "live_sync_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tech_df, news_df, fund_df, manifest
