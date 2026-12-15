"""Incremental Real-Time Data Updater for HOSE Prices, News/CBTT, and Quarterly BCTC.

Strictly isolates all live updates into `data/live/` so frozen BM02 research
datasets (`data/research/` and `data/raw/`) remain untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.data.news import CafeFSymbolNewsClient, clean_and_deduplicate_news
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
from src.utils.paths import DATA_DIR, OUTPUTS_DIR, RESEARCH_DATA_DIR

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
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch latest CafeF news/CBTT per bank, clean/map PIT effective_date, and extract delta."""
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

        if "source_symbol" not in new_only.columns or new_only["source_symbol"].isna().any():
            if "ticker" in new_only.columns:
                new_only["source_symbol"] = new_only["ticker"].astype(str).str.upper().str.strip()
            elif "ticker_candidates" in new_only.columns:
                new_only["source_symbol"] = new_only["ticker_candidates"].apply(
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
        if "ticker_candidates" in existing_df.columns:
            existing_df["ticker_candidates"] = existing_df["ticker_candidates"].apply(
                lambda x: list(x) if isinstance(x, (list, tuple, set, np.ndarray)) else ([str(x)] if pd.notna(x) else [])
            )
        existing_df.to_parquet(live_news_path, index=False)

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
        "total_live_news_rows": int(len(existing_df)),
        "latest_published_at": max_pub,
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
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Monitor CafeF BCTC disclosures (and vnstock v6 when available) for new/undated filings."""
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

    latest_per_ticker: Dict[str, str] = {}
    new_quarters_found: List[str] = []
    detected_bctc_disclosures: List[str] = []
    errors: List[str] = []

    # 1. Inspect CafeF news/disclosures for official BCTC filings (e.g. Q3/2026, Q4/2026)
    bctc_pat = re.compile(r"\bbctc\b|báo\s+cáo\s+tài\s+chính", re.IGNORECASE)
    q_pat1 = re.compile(r"(?:quý|q)\s*([1-4])\s*[/\- năm]*\s*(20\d{2})", re.IGNORECASE)
    q_pat2 = re.compile(r"(20\d{2})\s*[-/ ]?q([1-4])", re.IGNORECASE)

    if news_df is not None and not news_df.empty and "title" in news_df.columns:
        nd = news_df.copy()
        nd["ticker_up"] = nd["ticker"].astype(str).str.upper().str.strip()
        bctc_rows = nd[nd["ticker_up"].isin(t_list) & nd["title"].fillna("").str.contains(bctc_pat)]
        for _, nrow in bctc_rows.iterrows():
            title = str(nrow.get("title") or "")
            tk = str(nrow["ticker_up"])
            eff_dt = pd.to_datetime(nrow.get("effective_date"), errors="coerce")
            if pd.isna(eff_dt):
                eff_dt = today_ts
            else:
                eff_dt = eff_dt.tz_localize(None).normalize() if eff_dt.tzinfo else eff_dt.normalize()

            m1 = q_pat1.search(title)
            m2 = q_pat2.search(title)
            if m1:
                fp = f"{m1.group(2)}-Q{m1.group(1)}"
            elif m2:
                fp = f"{m2.group(1)}-Q{m2.group(2)}"
            else:
                continue

            mask = (fund_df["ticker"] == tk) & (fund_df["fiscal_period"] == fp)
            if mask.any():
                if not bool(fund_df.loc[mask, "pit_eligible"].all()):
                    fund_df.loc[mask, "pit_eligible"] = True
                    fund_df.loc[mask, "available_date"] = eff_dt
                    fund_df.loc[mask, "pit_status"] = "VERIFIED_PIT"
                    fund_df.loc[mask, "pit_mode"] = "CAFEF_LIVE_BCTC_DISCLOSURE_OBSERVED"
                    detected_bctc_disclosures.append(f"{tk}:{fp}@{eff_dt.strftime('%Y-%m-%d')}")
            else:
                t_sub = fund_df[fund_df["ticker"] == tk]
                cur_max = str(t_sub["fiscal_period"].max()) if not t_sub.empty else "0000-Q0"
                if fp > cur_max:
                    base_row = t_sub.sort_values("fiscal_period").iloc[-1].to_dict() if not t_sub.empty else {"ticker": tk}
                    base_row["fiscal_period"] = fp
                    base_row["available_date"] = eff_dt
                    base_row["pit_eligible"] = True
                    base_row["pit_status"] = "VERIFIED_LIVE_CAFEF_DISCLOSURE"
                    base_row["pit_mode"] = "CAFEF_LIVE_BCTC_DISCLOSURE_OBSERVED"
                    fund_df = pd.concat([fund_df, pd.DataFrame([base_row])], ignore_index=True)
                    new_quarters_found.append(f"{tk}:{fp}")
                    detected_bctc_disclosures.append(f"{tk}:{fp}@{eff_dt.strftime('%Y-%m-%d')}")

    # 2. Check vnstock Fundamental ONLY when running v6 with configured fhsc key (or mocked fetch_fn)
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

    fund_df.to_parquet(live_fund_path, index=False)
    meta = {
        "latest_quarter_by_ticker": latest_per_ticker,
        "new_quarters_found": new_quarters_found,
        "detected_bctc_disclosures": detected_bctc_disclosures,
        "total_rows": int(len(fund_df)),
        "eligible_rows": int(fund_df["pit_eligible"].sum()) if "pit_eligible" in fund_df.columns else 0,
        "errors": errors,
    }
    logger.info(
        f"Live BCTC sync: new_quarters={new_quarters_found or 'none'}, "
        f"promoted_disclosures={len(detected_bctc_disclosures)}, latest={latest_per_ticker}"
    )
    return fund_df, meta


def sync_all_live_data(
    tickers: Iterable[str] = DEFAULT_BANK_TICKERS,
    live_dir: Optional[Path] = None,
    llm_provider: str = "gemini",
    llm_model: str = "gemini-3.1-flash-lite",
    max_new_llm_news: int = 15,
    extract_news_with_llm: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full live OHLCV + News + BCTC sync and save manifest to `data/live/`."""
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

    manifest = {
        "synced_at": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
        "ohlcv": ohlcv_meta,
        "news": news_meta,
        "fundamentals": fund_meta,
    }
    (l_dir / "live_sync_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tech_df, news_df, fund_df, manifest
