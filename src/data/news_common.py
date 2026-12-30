"""Shared pure news/disclosure primitives (zero imports from `src.data.news` or `src.data.disclosures`)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import unicodedata

import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger("news_common")


def clean_text(text: str) -> str:
    """Làm sạch văn bản: chuẩn hóa Unicode NFC, loại bỏ ký tự rác và khoảng trắng thừa."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_article_id(url: str) -> str:
    """Tạo ID duy nhất cho bài viết dựa trên băm SHA-256 của URL."""
    clean_url = url.split("?")[0].strip().lower()
    return hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:16]


def parse_vn_datetime(date_str: str) -> Optional[pd.Timestamp]:
    """Phân tích chuỗi ngày giờ báo chí tiếng Việt về ISO múi giờ Việt Nam (UTC+7)."""
    if not date_str:
        return None

    patterns = [
        r"(\d{1,2})/(\d{1,2})/(\d{4})\s*(\d{1,2}):(\d{2})",
        r"(\d{1,2})\s+(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{2})",
        r"(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2}):(\d{2})",
        r"(\d{1,2})/(\d{1,2})/(\d{4})",
    ]

    for pat in patterns:
        m = re.search(pat, date_str)
        if m:
            try:
                dt = pd.to_datetime(m.group(0), dayfirst=True)
                return dt.tz_localize("Asia/Ho_Chi_Minh") if dt.tz is None else dt.tz_convert("Asia/Ho_Chi_Minh")
            except Exception:
                pass

    try:
        dt = pd.to_datetime(date_str, errors="coerce", dayfirst=True)
        if pd.notna(dt):
            return dt.tz_localize("Asia/Ho_Chi_Minh") if dt.tz is None else dt.tz_convert("Asia/Ho_Chi_Minh")
    except Exception:
        pass

    return None


def get_shingles(text: str, k: int = 3) -> Set[str]:
    """Tạo tập word k-grams (shingles) cho thuật toán MinHash / Jaccard."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Tính độ tương đồng Jaccard giữa 2 tập shingle."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


class BaseNewsSource(ABC):
    """Lớp cơ sở trừu tượng cho tất cả các nguồn thu thập tin tức và công bố thông tin."""

    def __init__(self, name: str, rate_limit_delay: float = 1.5):
        self.name = name
        self.rate_limit_delay = rate_limit_delay
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 (Student Research Project)"
        }

    @abstractmethod
    def parse_html(self, html_content: str, url: str) -> Dict[str, Any]:
        """Trích xuất tiêu đề, sa-pô (lead), thân bài và ngày đăng từ HTML bài viết."""
        pass


def assign_ticker_candidates(article: Dict[str, Any], tickers_map: Dict[str, List[str]]) -> List[str]:
    """Xác định danh sách mã chứng khoán liên quan đến bài viết."""
    text_to_search = f"{article.get('title', '')} {article.get('lead', '')} {article.get('body', '')[:500]}".lower()
    matched = []
    source_sym = str(article.get("source_symbol") or "").strip().upper()
    if source_sym and source_sym in tickers_map:
        matched.append(source_sym)
    for ticker, kws in tickers_map.items():
        if ticker in matched:
            continue
        for kw in kws:
            pattern = r"\b" + re.escape(kw.lower()) + r"\b"
            if re.search(pattern, text_to_search):
                matched.append(ticker)
                break
    return matched


def clean_and_deduplicate_news(
    raw_articles: List[Dict[str, Any]],
    tickers_map: Optional[Dict[str, List[str]]] = None,
    similarity_threshold: float = 0.85,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Làm sạch, lọc bài viết không hợp lệ và khử trùng lặp (Exact + MinHash)."""
    if not raw_articles:
        empty_cols = [
            "article_id",
            "ticker_candidates",
            "title",
            "lead",
            "body",
            "source",
            "url",
            "published_at",
            "crawled_at",
        ]
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols + ["rejection_reason"])

    if tickers_map is None:
        tickers_map = {
            "VCB": ["VCB", "Vietcombank", "Ngoại thương"],
            "BID": ["BID", "BIDV", "Đầu tư và Phát triển"],
            "CTG": ["CTG", "VietinBank", "Công thương"],
            "MBB": ["MBB", "MB Bank", "MBBank", "MB", "Ngân hàng Quân đội", "Quân đội"],
            "ACB": ["ACB", "Á Châu"],
            "TCB": ["TCB", "Techcombank", "Kỹ thương"],
            "VPB": ["VPB", "VPBank", "Việt Nam Thịnh Vượng"],
        }

    valid_list = []
    rejected_list = []

    seen_ids = set()
    seen_shingles: List[Tuple[str, Set[str]]] = []

    for item in raw_articles:
        art_id = item.get("article_id") or generate_article_id(item.get("url", ""))
        title = clean_text(item.get("title", ""))
        body = clean_text(item.get("body", ""))
        lead = clean_text(item.get("lead", ""))
        pub_at = item.get("published_at")

        if pub_at is None or pd.isna(pub_at):
            rej = dict(item)
            rej["rejection_reason"] = "MISSING_OR_INVALID_PUBLISHED_AT"
            rejected_list.append(rej)
            continue

        if len(title) < 5 or (len(body) < 20 and len(lead) < 20):
            rej = dict(item)
            rej["rejection_reason"] = "BODY_TOO_SHORT"
            rejected_list.append(rej)
            continue

        if art_id in seen_ids:
            rej = dict(item)
            rej["rejection_reason"] = "EXACT_DUPLICATE_ID"
            rejected_list.append(rej)
            continue

        item_copy = dict(item)
        item_copy["title"] = title
        item_copy["lead"] = lead
        item_copy["body"] = body
        item_copy["article_id"] = art_id
        matched_tickers = assign_ticker_candidates(item_copy, tickers_map)

        if not matched_tickers:
            rej = dict(item)
            rej["rejection_reason"] = "NOT_RELEVANT_TO_BANK_PORTFOLIO"
            rejected_list.append(rej)
            continue

        item_copy["ticker_candidates"] = matched_tickers

        text_signature = get_shingles(f"{title} {lead}", k=3)
        is_near_dup = False
        for prev_id, prev_shingles in seen_shingles:
            sim = jaccard_similarity(text_signature, prev_shingles)
            if sim >= similarity_threshold:
                is_near_dup = True
                rej = dict(item_copy)
                rej["rejection_reason"] = f"NEAR_DUPLICATE_OF_{prev_id}_SIM_{sim:.2f}"
                rejected_list.append(rej)
                break

        if is_near_dup:
            continue

        seen_ids.add(art_id)
        seen_shingles.append((art_id, text_signature))
        valid_list.append(item_copy)

    df_valid = pd.DataFrame(valid_list)
    df_rejected = pd.DataFrame(rejected_list)

    total_in = len(raw_articles)
    total_valid = len(df_valid)
    rej_rate = ((total_in - total_valid) / total_in * 100) if total_in > 0 else 0.0

    logger.info(
        f"Làm sạch tin tức hoàn tất: {total_valid}/{total_in} bài hợp lệ. "
        f"Tỷ lệ bị loại: {rej_rate:.1f}% ({len(df_rejected)} bài)."
    )

    return df_valid, df_rejected
