"""Apple-Intelligence-style notification grouping, summarization & mobile push dispatcher.

Aggregates noisy CafeF / multi-source banking notifications per ticker into compact,
actionable summary stacks aligned with the BM02 Multi-Agent + Risk Veto signals, and
dispatches push digests to desktop extensions and mobile phones (ntfy & Telegram).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
from pydantic import BaseModel, Field
import requests

from src.exchange.order_book import round_to_hose_tick
from src.llm.client import LLMClient, LLMQuotaExhaustedError
from src.reporting.llm_audit import REF_INPUT_USD_PER_1M, REF_OUTPUT_USD_PER_1M, VND_PER_USD
from src.utils.logger import setup_logger
from src.utils.paths import DATA_DIR

logger = setup_logger("notification_digest")

VN_TZ = timezone(timedelta(hours=7))

BANK_TICKERS: Tuple[str, ...] = ("VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB")

BANK_NAME_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("VCB", r"\b(?:vcb|vietcombank|ngoại thương việt nam)\b"),
    ("BID", r"\b(?:bid|bidv|đầu tư và phát triển việt nam)\b"),
    ("CTG", r"\b(?:ctg|vietinbank|công thương việt nam)\b"),
    ("MBB", r"\b(?:mbb|mbbank|mb bank|ngân hàng quân đội)\b"),
    ("ACB", r"\b(?:acb|ngân hàng á châu)\b"),
    ("TCB", r"\b(?:tcb|techcombank|kỹ thương việt nam)\b"),
    ("VPB", r"\b(?:vpb|vpbank|việt nam thịnh vượng)\b"),
)

ACTION_VI: Dict[str, str] = {
    "BUY": "Mua / Tích lũy",
    "HOLD": "Nắm giữ / Trung lập",
    "REDUCE": "Giảm tỷ trọng",
}

EVENT_TYPE_VI: Dict[str, str] = {
    "earnings": "Kết quả kinh doanh và lợi nhuận",
    "dividend_capital": "Cổ tức và tăng vốn",
    "governance_management": "Quản trị và Hội đồng quản trị",
    "credit_macro_policy": "Tín dụng và lãi suất",
    "risk_legal": "Rủi ro và pháp lý",
    "market_commentary": "Nhận định thị trường",
    "routine_admin": "Hành chính",
    "cash_dividend": "Cổ tức tiền mặt",
    "stock_dividend": "Cổ tức bằng cổ phiếu / cổ phiếu thưởng",
    "issuance": "Phát hành tăng vốn",
}

TERM_GLOSSARY: Tuple[Tuple[str, str], ...] = (
    ("NIM", "biên lãi thuần"),
    ("ROE", "tỷ suất sinh lời trên vốn chủ"),
    ("ROA", "tỷ suất sinh lời trên tổng tài sản"),
    ("CIR", "tỷ lệ chi phí trên thu nhập"),
    ("LDR", "tỷ lệ cho vay trên tiền gửi"),
    ("NPL", "tỷ lệ nợ xấu"),
    ("CAR", "hệ số an toàn vốn"),
    ("CBTT", "công bố thông tin"),
    ("KQKD", "kết quả kinh doanh"),
    ("HĐQT", "Hội đồng quản trị"),
    ("ĐHĐCĐ", "Đại hội đồng cổ đông"),
)


def _explain_financial_terms(text: str) -> str:
    """Annotate the first occurrence of common financial acronyms (idempotently)."""
    out = str(text or "")
    for term, meaning in TERM_GLOSSARY:
        if f"{term} ({meaning})" in out:
            continue
        pattern = re.compile(rf"(?<![\w/]){re.escape(term)}(?![\w/])(?!\s*\()")
        out = pattern.sub(f"{term} ({meaning})", out, count=1)
    return out


PRIORITY_ORDER: Dict[str, int] = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
SENTIMENT_RANK: Dict[str, int] = {"positive": 1, "neutral": 0, "negative": -1}

REGIME_FRIENDLY_VI: Dict[str, str] = {
    "BULL_CALM": "Thị trường đang tăng ổn định",
    "BULL_VOLATILE": "Thị trường đang tăng nhưng biến động mạnh",
    "SIDEWAYS": "Thị trường đang đi ngang tích lũy",
    "BEAR_STRESS": "Thị trường đang giảm và biến động mạnh",
}


def _safe_http_url(url: Any) -> str:
    s = str(url or "").strip()
    return s if s.startswith(("https://", "http://")) else ""


def _clean_phrase(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".,;:")


def _extract_stack_links(stack: Dict[str, Any], max_links: int = 2) -> List[Dict[str, str]]:
    seen: set[str] = set()
    out: List[Dict[str, str]] = []
    for it in stack.get("raw_items") or []:
        url = _safe_http_url(it.get("url"))
        if not url or url in seen:
            continue
        seen.add(url)
        raw_title = _clean_phrase(it.get("title", "")) or "Xem bài viết"
        out.append({
            "ticker": str(stack.get("ticker", "")),
            "title": _truncate_words(raw_title, 14),
            "source_label": str(it.get("source_label") or "CafeF"),
            "url": url,
        })
        if len(out) >= max_links:
            break
    return out


def _compute_price_levels(bank: Dict[str, Any]) -> Dict[str, float]:
    """Compute volatility-aware HOSE tick-rounded action price levels in VND."""
    close = _safe_float(bank.get("close_vnd"))
    if close <= 0:
        return {}
    vol_ann = _safe_float(bank.get("volatility_20d_ann"), 0.28)
    if vol_ann <= 0:
        vol_ann = 0.28
    # 5-session expected swing proxy bounded cleanly within [3.5%, 7.5%]
    swing = max(0.035, min(0.075, vol_ann / math.sqrt(50.0)))

    buy_low = round_to_hose_tick(close * (1.0 - 0.015), side="down")
    buy_high = round_to_hose_tick(close * (1.0 + 0.005), side="up")
    if buy_low > buy_high:
        buy_low = round_to_hose_tick(close, side="down")
        buy_high = round_to_hose_tick(close, side="up")
    target_px = round_to_hose_tick(close * (1.0 + max(0.05, swing * 1.2)), side="up")
    stop_px = round_to_hose_tick(close * (1.0 - max(0.045, swing)), side="down")
    if stop_px >= buy_low:
        stop_px = round_to_hose_tick(buy_low * 0.96, side="down")
    support_px = round_to_hose_tick(close * (1.0 - max(0.035, swing * 0.8)), side="down")
    sell_low = round_to_hose_tick(close, side="nearest")
    sell_high = round_to_hose_tick(close * (1.0 + 0.02), side="up")
    reduce_cut_px = round_to_hose_tick(close * (1.0 - 0.04), side="down")
    return {
        "close_vnd": round_to_hose_tick(close, side="nearest"),
        "buy_low": buy_low,
        "buy_high": buy_high,
        "target_px": target_px,
        "stop_px": stop_px,
        "support_px": support_px,
        "sell_low": sell_low,
        "sell_high": sell_high,
        "reduce_cut_px": reduce_cut_px,
    }


def _opt_float(val: Any) -> Optional[float]:
    try:
        if val is None or isinstance(val, bool):
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _trim_utf8_bytes(text: str, max_bytes: int = 3500) -> str:
    """Safely truncate UTF-8 text at a line boundary under `max_bytes` (ntfy 4096-byte limit guard)."""
    raw = str(text or "")
    if len(raw.encode("utf-8")) <= max_bytes:
        return raw
    limit = max(200, max_bytes - 40)
    kept: List[str] = []
    used = 0
    for line in raw.splitlines():
        b_len = len((line + "\n").encode("utf-8"))
        if used + b_len > limit:
            break
        kept.append(line)
        used += b_len
    if kept:
        return "\n".join(kept).rstrip() + "\n..."
    encoded = raw.encode("utf-8")[:limit]
    return encoded.decode("utf-8", errors="ignore").rstrip() + "..."


def _build_action_reasons(st: Dict[str, Any]) -> str:
    """Build persuasive, strictly data-grounded Vietnamese thesis explaining BUY/HOLD/REDUCE."""
    action = str(st.get("action", "HOLD"))
    fund = st.get("fundamental") or {}
    roe = _opt_float(fund.get("roe_ttm"))
    nim = _opt_float(fund.get("nim_ttm"))
    pg = _opt_float(fund.get("profit_growth_yoy"))
    f_score = _opt_float(st.get("fund_score"))

    rsi = _opt_float(st.get("rsi_14"))
    mom5 = _opt_float(st.get("momentum_5d"))
    mom20 = _opt_float(st.get("momentum_20d"))
    s20 = _opt_float(st.get("close_to_sma_20d"))
    s50 = _opt_float(st.get("close_to_sma_50d"))
    vol = _opt_float(st.get("volatility_20d_ann"))

    bull_c = _opt_float(st.get("bull_conviction"))
    bear_c = _opt_float(st.get("bear_conviction"))
    judge = _opt_float(st.get("judge_score"))
    veto_sev = str(st.get("veto_severity", "NONE"))

    # 1. Fundamental narrative (strictly verified PIT BCTC metrics)
    fund_details: List[str] = []
    if roe is not None:
        fund_details.append(f"ROE (lãi/vốn chủ) đạt {roe * 100:.1f}%")
    if pg is not None:
        fund_details.append(f"lợi nhuận tăng trưởng {pg * 100:+.1f}%/năm")
    if nim is not None:
        fund_details.append(f"NIM (biên lãi thuần) {nim * 100:.2f}%")

    strong_fund = (roe is not None and roe >= 0.14) or (pg is not None and pg >= 0.08)
    weak_fund = (pg is not None and pg <= -0.05) or (roe is not None and roe < 0.12) or (
        f_score is not None and f_score <= -0.15
    )

    sentences: List[str] = []
    if fund_details:
        metrics_txt = ", ".join(fund_details[:3])
        if strong_fund and not weak_fund:
            sentences.append(f"Về nền tảng kinh doanh, ngân hàng giữ chất lượng tốt với {metrics_txt}.")
        elif weak_fund:
            sentences.append(f"Về nền tảng kinh doanh, sức bật đang chậm lại khi {metrics_txt}.")
        else:
            sentences.append(f"Về nền tảng kinh doanh, các chỉ số đang ở mức cân bằng với {metrics_txt}.")
    elif f_score is not None and f_score <= -0.15:
        sentences.append("Về nền tảng kinh doanh, điểm đánh giá báo cáo tài chính gần nhất đang kém tích cực.")
    elif f_score is not None and f_score >= 0.15:
        sentences.append("Về nền tảng kinh doanh, điểm đánh giá báo cáo tài chính gần nhất vẫn giữ được độ ổn định tích cực.")

    # 2. Technical narrative (momentum, RSI14, moving averages, volatility)
    tech_clauses: List[str] = []
    if rsi is not None:
        if rsi <= 30.0:
            tech_clauses.append(
                f"RSI14 (sức mạnh giá) đã xuống rất thấp ({rsi:.1f}, vùng quá bán sâu), "
                "thường xuất hiện nhịp hồi kỹ thuật nhưng chưa đủ tín hiệu xác nhận tạo đáy bền vững"
            )
        elif rsi <= 38.0:
            tech_clauses.append(
                f"RSI14 (sức mạnh giá) ở mức thấp ({rsi:.1f}), áp lực bán có dấu hiệu hạ nhiệt"
            )
        elif rsi >= 68.0:
            tech_clauses.append(
                f"RSI14 (sức mạnh giá) lên vùng cao ({rsi:.1f}), rủi ro chốt lời ngắn hạn gia tăng"
            )
        else:
            tech_clauses.append(f"RSI14 (sức mạnh giá) ở mức trung tính ({rsi:.1f})")

    if s50 is not None and s50 <= -0.05:
        ma_txt = f"giá vẫn nằm thấp hơn trung bình 50 phiên ({s50 * 100:+.1f}%)"
        if s20 is not None and s20 <= -0.02:
            ma_txt += f" và thấp hơn trung bình 20 phiên ({s20 * 100:+.1f}%)"
        tech_clauses.append(ma_txt)
    elif s50 is not None and s50 <= -0.025:
        tech_clauses.append(f"giá đang vận động dưới trung bình 50 phiên ({s50 * 100:+.1f}%)")
    elif s20 is not None and s50 is not None and s20 >= 0.015 and s50 >= 0.015:
        tech_clauses.append(
            f"giá giữ vững trên cả trung bình 20 phiên (+{s20 * 100:.1f}%) và 50 phiên (+{s50 * 100:.1f}%)"
        )
    elif s20 is not None and s20 <= -0.025:
        tech_clauses.append(f"giá tạm lùi dưới trung bình 20 phiên ({s20 * 100:+.1f}%)")

    if mom5 is not None and mom5 <= -0.03:
        tech_clauses.append(f"đà giảm ngắn hạn 5 phiên là {mom5 * 100:+.1f}%")
    elif mom5 is not None and mom5 >= 0.04:
        tech_clauses.append(f"đà tăng 5 phiên đạt {mom5 * 100:+.1f}%")
    elif mom20 is not None and abs(mom20) >= 0.05:
        tech_clauses.append(f"biến động 20 phiên là {mom20 * 100:+.1f}%")

    if vol is not None and vol >= 0.35:
        tech_clauses.append(f"mức biến động giá năm hóa còn cao ({vol * 100:.0f}%/năm)")

    if tech_clauses:
        lead = tech_clauses[0]
        if len(tech_clauses) > 1:
            lead += "; đồng thời " + tech_clauses[1]
        sentences.append(f"Về mặt kỹ thuật, {lead}.")

    # 3. Persuasive decision logic tying fundamentals + technicals + Bull/Bear balance
    debate_txt = ""
    if bull_c is not None and bear_c is not None:
        debate_txt = f" (tỷ trọng lập luận phe Mua {bull_c * 100:.0f}% so với phe Bán {bear_c * 100:.0f}%)"

    if action == "BUY":
        if strong_fund and (rsi is not None and rsi <= 42.0 or (mom5 is not None and mom5 <= -0.02)):
            sentences.append(
                f"Nhịp điều chỉnh hiện tại giúp biên an toàn và tỷ lệ lợi nhuận/rủi ro hấp dẫn hơn so với mua đuổi, "
                f"trong khi nội lực lợi nhuận vẫn ủng hộ{debate_txt}; do đó có thể giải ngân từng phần theo tỷ trọng khuyến nghị và tuân thủ chặt mốc cắt lỗ."
            )
        else:
            sentences.append(
                f"Tín hiệu tổng hợp nghiêng tích cực{debate_txt}, nhưng nên giải ngân theo từng phần quanh vùng giá đề xuất và đặt sẵn ngưỡng cắt lỗ để kiểm soát rủi ro đảo chiều."
            )
    elif action == "REDUCE":
        if strong_fund:
            sentences.append(
                f"Dù nền tảng kinh doanh chưa xấu, xu hướng giá ngắn hạn và áp lực thận trọng đang lấn át{debate_txt}, "
                "nên ưu tiên hạ tỷ trọng ở các nhịp hồi để bảo toàn vốn và chờ cấu trúc giá ổn định trở lại."
            )
        else:
            sentences.append(
                f"Cả động lượng giá lẫn đánh giá tổng hợp đều kém tích cực{debate_txt}; "
                "giảm tỷ trọng giúp hạn chế rủi ro thua lỗ sâu nếu áp lực bán tiếp tục kéo dài."
            )
    else:
        if strong_fund and s50 is not None and s50 <= -0.03:
            sentences.append(
                f"Đây là trạng thái giằng co giữa nội lực tốt và xu hướng giá còn yếu{debate_txt}: "
                "bán tháo ở vùng giá thấp dễ lỡ nhịp hồi, nhưng mua đuổi sớm lại rủi ro bắt dao rơi. "
                "Giữ vị thế hiện tại và chờ tín hiệu cân bằng quanh vùng hỗ trợ là lựa chọn an toàn hơn."
            )
        elif bull_c is not None and bear_c is not None:
            sentences.append(
                f"Tín hiệu chưa nghiêng hẳn về một phía{debate_txt}, "
                "vì vậy nắm giữ quan sát giúp bảo vệ thành quả và tránh giao dịch sớm khi rủi ro thị trường chung chưa hạ nhiệt."
            )
        elif judge is not None and abs(judge) < 0.12:
            sentences.append(
                "Điểm đánh giá tổng hợp đang ở vùng trung tính, chưa có đủ lợi thế rõ rệt để mở rộng vị thế mới ngay lúc này."
            )

    if veto_sev == "HARD_VETO":
        sentences.append("Bộ lọc kiểm soát rủi ro đang bật cảnh báo mạnh, ưu tiên giữ tiền mặt thay vì mua mới.")
    elif veto_sev == "SOFT_HAIRCUT":
        sentences.append("Bộ lọc kiểm soát rủi ro khuyến nghị giữ tỷ trọng thấp hơn mức bình thường cho đến khi biến động dịu lại.")

    return " ".join(sentences)


def _friendly_proposal_text(st: Dict[str, Any]) -> str:
    action = str(st.get("action", "HOLD"))
    w_pct = _safe_float(st.get("target_weight_pct"))
    shares = int(_safe_float(st.get("target_shares")))
    judge = _safe_float(st.get("judge_score"))
    levels = st.get("price_levels") or _compute_price_levels(st)

    if action == "BUY":
        size_part = (
            f"phân bổ {w_pct:.1f}% tổng vốn (NAV), tương đương {shares:,} cổ phiếu (lô chẵn 100)"
            if shares > 0
            else f"điểm đánh giá tổng hợp {judge:+.2f}"
        )
        if levels:
            msg = (
                f"Mua thêm ({size_part}). "
                f"Vùng giá mua: {levels['buy_low']:,.0f} - {levels['buy_high']:,.0f} VND; "
                f"mục tiêu chốt lời: {levels['target_px']:,.0f} VND; "
                f"mốc cắt lỗ: {levels['stop_px']:,.0f} VND."
            )
        else:
            msg = f"Mua thêm ({size_part})."
    elif action == "REDUCE":
        if levels:
            msg = (
                f"Bán / Giảm tỷ trọng (không mở vị thế mới). "
                f"Vùng canh bán: {levels['sell_low']:,.0f} - {levels['sell_high']:,.0f} VND; "
                f"hạ dứt khoát nếu thủng {levels['reduce_cut_px']:,.0f} VND."
            )
        else:
            msg = f"Bán / Giảm tỷ trọng (điểm đánh giá tổng hợp {judge:+.2f})."
    else:
        if levels:
            msg = (
                f"Giữ quanh {levels['close_vnd']:,.0f} VND (chưa mua đuổi). "
                f"Cân nhắc gom từng phần nếu điều chỉnh về vùng hỗ trợ {levels['support_px']:,.0f} VND; "
                f"hạ tỷ trọng nếu thủng {levels['stop_px']:,.0f} VND."
            )
        else:
            msg = f"Giữ (chưa mua đuổi, điểm đánh giá tổng hợp {judge:+.2f})."

    reasons = _build_action_reasons(st)
    if reasons:
        msg += f" Lý do: {reasons}"
    return _explain_financial_terms(msg)

POSITIVE_VI_WORDS: Tuple[str, ...] = (
    "lãi", "tăng trưởng", "kỷ lục", "vượt kế hoạch", "cổ tức", "chia thưởng",
    "mua vào", "khuyến nghị mua", "nâng hạng", "tích cực", "mở rộng", "bứt phá",
)
NEGATIVE_VI_WORDS: Tuple[str, ...] = (
    "lỗ", "giảm mạnh", "sụt giảm", "nợ xấu", "phạt", "khởi tố", "bán ròng",
    "cảnh báo", "khuyến nghị bán", "rủi ro", "giải chấp", "thụt lùi", "bị kiện",
)


class CompactDigestItem(BaseModel):
    """Compact-yet-thorough LLM summary item for dedicated per-bank mobile cards."""

    t: str = Field(..., description="Bank ticker code (e.g. MBB)")
    h: str = Field(..., description="Clear Vietnamese headline, 10-18 words")
    s: str = Field(..., description="Vietnamese news synthesis, 40-70 words explaining what happened across grouped articles and why it matters")
    p: str = Field(..., description="Persuasive, data-grounded Vietnamese investment thesis, 35-60 words tied strictly to the given action, price levels, and risk filter")


class CompactDigestBatch(BaseModel):
    """Batched compact LLM summary across active notification stacks."""

    headline: str = Field(..., description="One-line executive summary <= 16 words")
    items: List[CompactDigestItem] = Field(default_factory=list)


def _truncate_words(text: str, max_words: int) -> str:
    words = str(text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."


def _mask_secret(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    if len(s) <= 6:
        return "***"
    return f"{s[:3]}***{s[-3:]}"


def _detect_tickers_from_text(text: str) -> List[str]:
    low = str(text or "").lower()
    hits: List[str] = []
    for ticker, pat in BANK_NAME_PATTERNS:
        if re.search(pat, low, flags=re.IGNORECASE):
            hits.append(ticker)
    return hits


def _quick_sentiment_hint(text: str) -> str:
    low = str(text or "").lower()
    pos = sum(1 for kw in POSITIVE_VI_WORDS if kw in low)
    neg = sum(1 for kw in NEGATIVE_VI_WORDS if kw in low)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def _parse_date_only(raw: Any) -> Optional[pd.Timestamp]:
    ts = pd.to_datetime(raw, errors="coerce")
    if pd.isna(ts):
        return None
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)
    return ts.normalize()


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if pd.notna(f) else default
    except (TypeError, ValueError):
        return default


def _format_proposal_line(bank: Dict[str, Any]) -> str:
    dv = bank.get("debate_veto") or {}
    return _friendly_proposal_text({
        "action": bank.get("action", "HOLD"),
        "target_weight_pct": bank.get("actual_weight_pct", 0.0),
        "target_shares": bank.get("target_shares", 0),
        "judge_score": bank.get("judge_score", 0.0),
        "close_vnd": bank.get("close_vnd", 0.0),
        "volatility_20d_ann": bank.get("volatility_20d_ann"),
        "momentum_5d": bank.get("momentum_5d"),
        "momentum_20d": bank.get("momentum_20d"),
        "rsi_14": bank.get("rsi_14"),
        "close_to_sma_20d": bank.get("close_to_sma_20d"),
        "close_to_sma_50d": bank.get("close_to_sma_50d"),
        "fund_score": bank.get("fund_score"),
        "fundamental": bank.get("fundamental") or {},
        "bull_conviction": dv.get("bull_conviction"),
        "bear_conviction": dv.get("bear_conviction"),
        "veto_severity": dv.get("veto_severity", "NONE"),
    })


class SmartNotificationDigestBuilder:
    """Groups CafeF/multi-source notifications per bank and summarizes them professionally."""

    SYSTEM_PROMPT = (
        "Bạn là chuyên viên phân tích chứng khoán ngành ngân hàng Việt Nam (HOSE) viết bản tin cho nhà đầu tư cá nhân. "
        "Trả JSON {headline, items:[{t,h,s,p}]} bằng tiếng Việt rõ ràng, mạch lạc, có chiều sâu và thuyết phục. "
        "Mỗi mục s (40-70 từ) phải tổng hợp cụ thể tin tức đã gom nói về việc gì và tác động ra sao tới ngân hàng để người đọc hiểu rõ bối cảnh. "
        "Mỗi mục p (35-60 từ) phải giải thích chặt chẽ vì sao nên Mua / Giữ / Bán ngay lúc này dựa chặt chẽ vào số liệu đã cung cấp (tài chính, kỹ thuật, kiểm soát rủi ro), không bịa thêm số liệu ngoài nguồn. "
        "Nếu dùng từ viết tắt chuyên ngành bắt buộc mở ngoặc giải thích ngắn gọn lần đầu (ví dụ: NIM (biên lãi thuần), ROE (lãi/vốn chủ), RSI14 (sức mạnh giá), CBTT (công bố thông tin), HĐQT (Hội đồng quản trị)). "
        "Không dùng từ 'tấn công' hay 'phòng thủ' ở tiêu đề, không dùng emoji, không chào hỏi rườm rà và giữ nguyên khuyến nghị (Mua / Giữ / Bán) được cung cấp."
    )

    def _filter_recent_news(
        self,
        news_items: Sequence[Dict[str, Any]],
        window_days: int,
        ticker: str,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        valid = [
            it for it in (news_items or [])
            if str(it.get("extraction_status", "")) != "RULE_ROUTINE_ADMIN"
            and (ticker == "ALL" or str(it.get("ticker", "")).upper() == ticker)
        ]
        if not valid:
            return [], False

        dated: List[Tuple[pd.Timestamp, Dict[str, Any]]] = []
        for it in valid:
            dt = _parse_date_only(it.get("pub_date") or it.get("effective_date"))
            if dt is not None:
                dated.append((dt, it))
        if not dated:
            return valid[:40], False

        anchor = max(dt for dt, _ in dated)
        eff_days = max(1, int(window_days))
        cutoff = anchor - pd.Timedelta(days=eff_days)
        chosen = [it for dt, it in dated if dt >= cutoff]
        fallback_used = False

        if not chosen and eff_days < 7:
            cutoff_fb = anchor - pd.Timedelta(days=7)
            chosen = [it for dt, it in dated if dt >= cutoff_fb]
            fallback_used = bool(chosen)
        if not chosen:
            chosen = [it for _, it in sorted(dated, key=lambda x: x[0], reverse=True)[:15]]
            fallback_used = True
        return chosen, fallback_used

    def _filter_recent_events(
        self,
        events_items: Sequence[Dict[str, Any]],
        window_days: int,
        ticker: str,
        anchor_date: Optional[pd.Timestamp],
    ) -> List[Dict[str, Any]]:
        if not events_items:
            return []
        ref = anchor_date or pd.Timestamp.now().normalize()
        # Keep upcoming or very recent events within max(window_days, 14) days for awareness
        look_back = ref - pd.Timedelta(days=max(window_days, 14))
        look_ahead = ref + pd.Timedelta(days=30)
        out: List[Dict[str, Any]] = []
        for ev in events_items:
            t = str(ev.get("ticker", "")).upper()
            if ticker != "ALL" and t != ticker:
                continue
            dt = _parse_date_only(ev.get("ex_date"))
            if dt is not None and look_back <= dt <= look_ahead:
                out.append(ev)
        return out

    def _build_rule_stack_summary(
        self,
        ticker: str,
        items: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        bank: Dict[str, Any],
    ) -> Tuple[str, str, str]:
        top_ev_counts: Dict[str, int] = {}
        pos_cnt = 0
        neg_cnt = 0
        neu_cnt = 0
        for it in items:
            et = str(it.get("event_type", "market_commentary"))
            top_ev_counts[et] = top_ev_counts.get(et, 0) + 1
            sent = str(it.get("sentiment", "neutral")).lower()
            if sent == "positive":
                pos_cnt += 1
            elif sent == "negative":
                neg_cnt += 1
            else:
                neu_cnt += 1

        # Deduplicate headlines cleanly for cohesive multi-sentence synthesis
        distinct_titles: List[str] = []
        seen_norm: set[str] = set()
        for it in items:
            t_clean = _clean_phrase(it.get("title", ""))
            key = t_clean.lower()
            if t_clean and key not in seen_norm:
                seen_norm.add(key)
                distinct_titles.append(t_clean)
            if len(distinct_titles) >= 3:
                break

        if items:
            dom_et = max(top_ev_counts.items(), key=lambda kv: kv[1])[0]
            dom_label = EVENT_TYPE_VI.get(dom_et, dom_et)
            lead_short = _truncate_words(distinct_titles[0], 14) if distinct_titles else dom_label
            if len(items) == 1:
                summary_title = f"{dom_label}: {lead_short}"
                body_parts = [
                    f"Trong kỳ ghi nhận 1 thông báo trọng yếu thuộc nhóm {dom_label} với nội dung chính: \"{distinct_titles[0]}\"."
                    if distinct_titles
                    else f"Trong kỳ ghi nhận 1 thông báo thuộc nhóm {dom_label}."
                ]
            else:
                summary_title = f"Gom {len(items)} tin nhóm {dom_label}"
                joined_titles = "; ".join(f"\"{t}\"" for t in distinct_titles)
                body_parts = [
                    f"Trong kỳ đã gom {len(items)} tin tức đáng chú ý xoay quanh nhóm {dom_label}, trọng tâm là: {joined_titles}."
                ]

            if pos_cnt > neg_cnt:
                body_parts.append(
                    f"Tác động thông tin đang nghiêng về tích cực ({pos_cnt} tích cực, {neg_cnt} tiêu cực, {neu_cnt} trung tính), "
                    "giúp củng cố kỳ vọng ngắn hạn nhưng vẫn cần xem xét đồng thời diễn biến giá."
                )
            elif neg_cnt > pos_cnt:
                body_parts.append(
                    f"Tác động thông tin đang nghiêng về thận trọng ({pos_cnt} tích cực, {neg_cnt} tiêu cực, {neu_cnt} trung tính), "
                    "nhà đầu tư nên theo dõi kỹ rủi ro phát sinh trước khi gia tăng vị thế."
                )
            else:
                body_parts.append(
                    f"Sắc thái thông tin nhìn chung cân bằng ({pos_cnt} tích cực, {neg_cnt} tiêu cực, {neu_cnt} trung tính), "
                    "chưa tạo ra cú hích đột biến riêng lẻ so với xu hướng chung toàn ngành."
                )
        elif events:
            ev0 = events[0]
            ev_vi = str(ev0.get("event_type_vi") or EVENT_TYPE_VI.get(str(ev0.get("event_type", "")), "Sự kiện quyền"))
            ev_detail = _clean_phrase(ev0.get("value_text") or ev0.get("raw_text") or "")
            summary_title = f"{ev_vi} ({ev0.get('ex_date', '')})"
            body_parts = [
                f"Ngân hàng có lịch thực hiện quyền {ev_vi} vào ngày {ev0.get('ex_date', '')}"
                + (f" ({ev_detail})." if ev_detail else ".")
                + " Cần lưu ý ngày giao dịch không hưởng quyền sẽ điều chỉnh kỹ thuật thị giá tương ứng."
            ]
        else:
            summary_title = "Không có thông báo trọng yếu mới"
            body_parts = [
                f"{ticker} chưa phát sinh công bố thông tin hay tin tức trọng yếu mới trong kỳ. "
                "Vì vậy đánh giá đầu tư hiện dựa hoàn toàn vào báo cáo tài chính gần nhất và tín hiệu xu hướng giá."
            ]

        if events and items:
            ev0 = events[0]
            ev_vi = str(ev0.get("event_type_vi") or "Sự kiện quyền")
            val_txt = _clean_phrase(ev0.get("value_text") or "")
            body_parts.append(
                f"Ngoài ra có sự kiện quyền {ev_vi}"
                + (f" ({val_txt})" if val_txt else "")
                + f" ngày {ev0.get('ex_date', '')} cần theo dõi để chủ động quyền lợi cổ đông."
            )

        proposal_line = _format_proposal_line(bank)
        return summary_title, _explain_financial_terms(" ".join(body_parts)), proposal_line

    def _compute_digest_id(
        self,
        as_of: str,
        window_days: int,
        filtered_news: Sequence[Dict[str, Any]],
        filtered_events: Sequence[Dict[str, Any]],
        banks: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> str:
        sig_parts = [f"as_of={as_of}", f"w={window_days}"]
        for it in sorted(
            filtered_news,
            key=lambda x: (str(x.get("ticker", "")), str(x.get("pub_date", "")), str(x.get("title", ""))),
        ):
            sig_parts.append(f"N:{it.get('ticker','')}|{it.get('pub_date','')}|{it.get('title','')[:60]}")
        for ev in sorted(
            filtered_events,
            key=lambda x: (str(x.get("ticker", "")), str(x.get("ex_date", "")), str(x.get("event_type", ""))),
        ):
            sig_parts.append(f"E:{ev.get('ticker','')}|{ev.get('ex_date','')}|{ev.get('event_type','')}")
        for b in sorted(banks or [], key=lambda x: str(x.get("ticker", ""))):
            tier = str(b.get("conviction_tier", "")).upper()
            if tier == "HIGH":
                sig_parts.append(f"HC:{b.get('ticker','')}|{b.get('action','')}|{tier}")
        return hashlib.sha256("\n".join(sig_parts).encode("utf-8")).hexdigest()[:16]

    def build_digest(
        self,
        dashboard_state: Dict[str, Any],
        news_items: Sequence[Dict[str, Any]],
        events_items: Optional[Sequence[Dict[str, Any]]] = None,
        window_days: int = 7,
        ticker: str = "ALL",
        mode: str = "auto",
        llm_client: Optional[LLMClient] = None,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build grouped Apple-style notification digest + grounded investment proposals."""
        eff_ticker = str(ticker or "ALL").strip().upper()
        if eff_ticker not in BANK_TICKERS:
            eff_ticker = "ALL"
        eff_mode = str(mode or "auto").strip().lower()
        if eff_mode not in {"auto", "rule", "llm"}:
            eff_mode = "auto"
        eff_window = max(1, min(30, int(window_days or 7)))

        banks = dashboard_state.get("banks") or []
        bank_by_t = {str(b.get("ticker", "")).upper(): b for b in banks}
        as_of = str(dashboard_state.get("as_of", ""))
        regime = dashboard_state.get("regime") or {}

        recent_news, window_fallback_used = self._filter_recent_news(news_items, eff_window, eff_ticker)
        anchor_dt = max(
            (d for d in (_parse_date_only(it.get("pub_date") or it.get("effective_date")) for it in recent_news) if d is not None),
            default=_parse_date_only(as_of),
        )
        recent_events = self._filter_recent_events(events_items or [], eff_window, eff_ticker, anchor_dt)

        news_by_t: Dict[str, List[Dict[str, Any]]] = {}
        for it in recent_news:
            t = str(it.get("ticker", "")).upper()
            if t in BANK_TICKERS:
                news_by_t.setdefault(t, []).append(it)
        for t in news_by_t:
            news_by_t[t].sort(
                key=lambda x: (
                    {"high": 3, "medium": 2, "low": 1}.get(str(x.get("materiality", "low")).lower(), 0),
                    str(x.get("pub_date", "")),
                ),
                reverse=True,
            )

        events_by_t: Dict[str, List[Dict[str, Any]]] = {}
        for ev in recent_events:
            t = str(ev.get("ticker", "")).upper()
            if t in BANK_TICKERS:
                events_by_t.setdefault(t, []).append(ev)

        candidate_tickers = [eff_ticker] if eff_ticker != "ALL" else list(BANK_TICKERS)
        stacks: List[Dict[str, Any]] = []
        for t in candidate_tickers:
            t_news = news_by_t.get(t, [])
            t_events = events_by_t.get(t, [])
            bank = bank_by_t.get(t, {"ticker": t, "action": "HOLD", "judge_score": 0.0, "actual_weight_pct": 0.0, "target_shares": 0})
            if not t_news and not t_events and eff_ticker == "ALL":
                continue

            n_high = sum(1 for x in t_news if str(x.get("materiality", "")).lower() == "high")
            n_total = len(t_news) + len(t_events)
            judge_score = _safe_float(bank.get("judge_score"))
            dv = bank.get("debate_veto") or {}
            veto_sev = str(dv.get("veto_severity", "NONE"))
            veto_triggered = bool(dv.get("veto_triggered", False))
            action = str(bank.get("action", "HOLD"))

            if n_high > 0 or n_total >= 3 or abs(judge_score) >= 0.15 or veto_triggered:
                priority = "HIGH"
            elif n_total >= 1 or action != "HOLD":
                priority = "MEDIUM"
            else:
                priority = "LOW"

            sent_scores = [
                SENTIMENT_RANK.get(str(x.get("sentiment", "neutral")).lower(), 0)
                for x in t_news
            ]
            avg_sent = sum(sent_scores) / len(sent_scores) if sent_scores else 0.0
            agg_sent = "positive" if avg_sent > 0.2 else ("negative" if avg_sent < -0.2 else "neutral")

            s_title, s_body, prop_line = self._build_rule_stack_summary(t, t_news, t_events, bank)
            raw_items = [
                {
                    "title": str(x.get("title", "")),
                    "pub_date": str(x.get("pub_date", "")),
                    "source_label": str(x.get("source_label") or x.get("source") or "CafeF"),
                    "materiality": str(x.get("materiality", "low")),
                    "materiality_vi": str(x.get("materiality_vi", "")),
                    "sentiment": str(x.get("sentiment", "neutral")),
                    "sentiment_vi": str(x.get("sentiment_vi", "")),
                    "event_type_vi": str(x.get("event_type_vi", "")),
                    "url": str(x.get("url", "")),
                }
                for x in t_news[:8]
            ]
            ev_compact = [
                {
                    "event_type_vi": str(e.get("event_type_vi", "")),
                    "ex_date": str(e.get("ex_date", "")),
                    "value_text": str(e.get("value_text", "")),
                    "raw_text": str(e.get("raw_text", "")),
                }
                for e in t_events[:3]
            ]

            stacks.append({
                "ticker": t,
                "priority": priority,
                "n_notifications": n_total,
                "n_news": len(t_news),
                "n_events": len(t_events),
                "n_high_materiality": n_high,
                "sentiment": agg_sent,
                "apple_summary_title": s_title,
                "apple_summary_body": s_body,
                "proposal_line": prop_line,
                "action": action,
                "action_vi": ACTION_VI.get(action, action),
                "judge_score": round(judge_score, 4),
                "target_weight_pct": round(_safe_float(bank.get("actual_weight_pct")), 2),
                "target_shares": int(_safe_float(bank.get("target_shares"))),
                "close_vnd": round(_safe_float(bank.get("close_vnd")), 0),
                "volatility_20d_ann": bank.get("volatility_20d_ann"),
                "momentum_5d": bank.get("momentum_5d"),
                "momentum_20d": bank.get("momentum_20d"),
                "rsi_14": bank.get("rsi_14"),
                "close_to_sma_20d": bank.get("close_to_sma_20d"),
                "close_to_sma_50d": bank.get("close_to_sma_50d"),
                "tech_score": bank.get("tech_score"),
                "fund_score": bank.get("fund_score"),
                "news_score": bank.get("news_score"),
                "prob_up_pct": bank.get("prob_up_pct"),
                "prob_sideways_pct": bank.get("prob_sideways_pct"),
                "prob_down_pct": bank.get("prob_down_pct"),
                "conviction_tier": bank.get("conviction_tier"),
                "conviction_tier_vi": bank.get("conviction_tier_vi"),
                "fundamental": bank.get("fundamental") or {},
                "price_levels": _compute_price_levels(bank),
                "ret_1d": bank.get("ret_1d"),
                "bull_conviction": dv.get("bull_conviction"),
                "bear_conviction": dv.get("bear_conviction"),
                "veto_severity": veto_sev,
                "veto_triggered": veto_triggered,
                "events": ev_compact,
                "raw_items": raw_items,
            })

        # Fallback to top-3 ranked banks when zero news matched across the universe
        if not stacks and banks:
            for b in banks[:3]:
                t = str(b.get("ticker", ""))
                dv = b.get("debate_veto") or {}
                s_title, s_body, prop_line = self._build_rule_stack_summary(t, [], [], b)
                stacks.append({
                    "ticker": t,
                    "priority": "LOW",
                    "n_notifications": 0,
                    "n_news": 0,
                    "n_events": 0,
                    "n_high_materiality": 0,
                    "sentiment": "neutral",
                    "apple_summary_title": s_title,
                    "apple_summary_body": s_body,
                    "proposal_line": prop_line,
                    "action": str(b.get("action", "HOLD")),
                    "action_vi": ACTION_VI.get(str(b.get("action", "HOLD")), "GIỮ"),
                    "judge_score": round(_safe_float(b.get("judge_score")), 4),
                    "target_weight_pct": round(_safe_float(b.get("actual_weight_pct")), 2),
                    "target_shares": int(_safe_float(b.get("target_shares"))),
                    "close_vnd": round(_safe_float(b.get("close_vnd")), 0),
                    "volatility_20d_ann": b.get("volatility_20d_ann"),
                    "momentum_5d": b.get("momentum_5d"),
                    "momentum_20d": b.get("momentum_20d"),
                    "rsi_14": b.get("rsi_14"),
                    "close_to_sma_20d": b.get("close_to_sma_20d"),
                    "close_to_sma_50d": b.get("close_to_sma_50d"),
                    "tech_score": b.get("tech_score"),
                    "fund_score": b.get("fund_score"),
                    "news_score": b.get("news_score"),
                    "prob_up_pct": b.get("prob_up_pct"),
                    "prob_sideways_pct": b.get("prob_sideways_pct"),
                    "prob_down_pct": b.get("prob_down_pct"),
                    "conviction_tier": b.get("conviction_tier"),
                    "conviction_tier_vi": b.get("conviction_tier_vi"),
                    "fundamental": b.get("fundamental") or {},
                    "price_levels": _compute_price_levels(b),
                    "ret_1d": b.get("ret_1d"),
                    "bull_conviction": dv.get("bull_conviction"),
                    "bear_conviction": dv.get("bear_conviction"),
                    "veto_severity": str(dv.get("veto_severity", "NONE")),
                    "veto_triggered": bool(dv.get("veto_triggered", False)),
                    "events": [],
                    "raw_items": [],
                })

        stacks.sort(
            key=lambda s: (
                PRIORITY_ORDER.get(s["priority"], 2),
                -s["n_high_materiality"],
                -s["n_notifications"],
                -s["judge_score"],
            )
        )

        total_notifs = sum(s["n_notifications"] for s in stacks)
        high_cnt = sum(1 for s in stacks if s["priority"] == "HIGH")
        reg_name = str(regime.get("name", "SIDEWAYS"))
        cap_pct = _safe_float(regime.get("adjusted_max_exposure_pct"), 50.0)
        top_pick = banks[0]["ticker"] if banks else "—"
        exec_headline = (
            f"Gom {total_notifs} thông báo ({len(stacks)} mã, {high_cnt} ưu tiên cao) · "
            f"Regime {reg_name} (Cap {cap_pct:.0f}%) · Top 1: {top_pick}"
        )

        mode_used = "rule"
        tokens_used = 0
        est_cost_vnd = 0.0
        has_high_stack = any(s["priority"] == "HIGH" for s in stacks)
        should_call_llm = eff_mode == "llm" or (eff_mode == "auto" and has_high_stack)

        if should_call_llm and stacks:
            client = llm_client
            if client is None:
                try:
                    client = LLMClient(
                        provider=provider,
                        model_name=model,
                        base_url=base_url,
                        temperature=0.0,
                        seed=42,
                    )
                except Exception as exc:
                    logger.warning(f"Cannot initialize LLM client for digest ({exc}); falling back to 0-token rule.")
                    client = None

            if client is not None and (llm_client is not None or bool(getattr(client, "api_key", None)) or getattr(client, "provider", "") == "ollama"):
                try:
                    client.reset_usage_stats()
                    target_stacks = stacks[:5]
                    lines: List[str] = []
                    for st in target_stacks:
                        titles = " | ".join(_truncate_words(r["title"], 14) for r in st["raw_items"][:3]) or "Không có tin mới"
                        ev_s = " | ".join(
                            f"{e['event_type_vi']} {e['value_text']} ({e['ex_date']})" for e in st["events"][:2]
                        ) or "-"
                        lines.append(
                            f"{st['ticker']}|n={st['n_notifications']}|sent={st['sentiment']}|"
                            f"act={st['action_vi']}|judge={st['judge_score']:+.3f}|w={st['target_weight_pct']:.1f}%|"
                            f"veto={st['veto_severity']}|titles={titles}|events={ev_s}"
                        )
                    prompt = (
                        f"Ngữ cảnh thị trường: {reg_name}, trần CP {cap_pct:.0f}%, ngày {as_of}.\n"
                        "Hãy gom gọn các thông báo dưới đây kiểu Apple Intelligence (1 dòng headline toàn cục + "
                        "tóm tắt ngắn gọn ý chính và lý do hành động CHO TỪNG MÃ):\n"
                        + "\n".join(lines)
                    )
                    batch = client.generate_structured(
                        prompt=prompt,
                        response_model=CompactDigestBatch,
                        system_prompt=self.SYSTEM_PROMPT,
                        max_retries=1,
                    )
                    by_t = {str(it.t).upper(): it for it in batch.items}
                    for st in target_stacks:
                        item = by_t.get(st["ticker"])
                        if item is not None:
                            st["apple_summary_title"] = _explain_financial_terms(_truncate_words(item.h, 20))
                            st["apple_summary_body"] = _explain_financial_terms(_truncate_words(item.s, 85))
                            if item.p:
                                thesis = _explain_financial_terms(_truncate_words(item.p, 70))
                                st["proposal_line"] = f"{st['action_vi']} (Judge {st['judge_score']:+.3f}, {st['target_weight_pct']:.1f}%) — {thesis}"
                                st["llm_thesis"] = thesis
                    if batch.headline:
                        exec_headline = _truncate_words(batch.headline, 22)
                    usage = client.get_usage_summary()
                    in_tok = int(usage.get("est_input_tokens", 0))
                    out_tok = int(usage.get("est_output_tokens", 0))
                    tokens_used = int(usage.get("est_total_tokens", in_tok + out_tok))
                    est_cost_vnd = round(
                        (in_tok / 1e6 * REF_INPUT_USD_PER_1M + out_tok / 1e6 * REF_OUTPUT_USD_PER_1M) * VND_PER_USD,
                        2,
                    )
                    mode_used = "llm"
                except (LLMQuotaExhaustedError, Exception) as exc:
                    logger.warning(f"Smart digest LLM fallback to 0-token rules: {exc}")
                    mode_used = "rule_fallback"
            elif eff_mode == "llm":
                mode_used = "rule_fallback"

        digest_id = self._compute_digest_id(as_of, eff_window, recent_news, recent_events, banks=banks)
        return {
            "digest_id": digest_id,
            "generated_at": datetime.now(VN_TZ).isoformat(),
            "as_of": as_of,
            "window_days": eff_window,
            "window_fallback_used": window_fallback_used,
            "ticker_filter": eff_ticker,
            "mode_requested": eff_mode,
            "mode_used": mode_used,
            "tokens_used": tokens_used,
            "est_cost_vnd": est_cost_vnd,
            "total_notifications": total_notifs,
            "high_priority_count": high_cnt,
            "regime": {
                "name": reg_name,
                "adjusted_max_exposure_pct": cap_pct,
                "vni_close": regime.get("vni_close"),
            },
            "executive_headline": exec_headline,
            "stacks": stacks,
            "disclaimer": "Tóm tắt tự động & đề xuất tham khảo học thuật BM02, không phải khuyến nghị giao dịch chính thức.",
        }

    def analyze_page_article(
        self,
        title: str,
        snippet: str,
        url: str,
        dashboard_state: Dict[str, Any],
        news_items: Sequence[Dict[str, Any]],
        mode: str = "auto",
        llm_client: Optional[LLMClient] = None,
        provider: str = "gemini",
        model: str = "gemini-3.1-flash-lite",
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Summarize the currently open CafeF article and attach the detected bank's recommendation."""
        clean_title = str(title or "").strip()
        clean_snippet = str(snippet or "").strip()[:1500]
        clean_url = str(url or "").strip()

        combined = f"{clean_url} {clean_title} {clean_snippet}"
        detected = _detect_tickers_from_text(combined)
        primary_ticker = detected[0] if detected else None
        sentiment_hint = _quick_sentiment_hint(f"{clean_title} {clean_snippet}")

        banks = dashboard_state.get("banks") or []
        bank_by_t = {str(b.get("ticker", "")).upper(): b for b in banks}
        matched_bank = bank_by_t.get(primary_ticker) if primary_ticker else None

        if clean_snippet:
            summary_body = _truncate_words(clean_snippet, 34)
        elif clean_title:
            summary_body = f"Bài viết trên CafeF: {_truncate_words(clean_title, 26)}"
        else:
            summary_body = "Đang ở trang danh mục CafeF — chọn tab 'Tóm tắt Gom nhóm' để xem toàn bộ tin ngân hàng."

        if primary_ticker:
            summary_title = f"[{primary_ticker}] {_truncate_words(clean_title or 'Cập nhật CafeF', 12)}"
        else:
            summary_title = _truncate_words(clean_title or "Tóm tắt nhanh CafeF", 12)

        proposal: Optional[Dict[str, Any]] = None
        if matched_bank:
            dv = matched_bank.get("debate_veto") or {}
            proposal = {
                "ticker": primary_ticker,
                "action": matched_bank.get("action"),
                "action_vi": ACTION_VI.get(str(matched_bank.get("action", "HOLD")), "GIỮ"),
                "judge_score": matched_bank.get("judge_score"),
                "target_weight_pct": matched_bank.get("actual_weight_pct"),
                "target_shares": matched_bank.get("target_shares"),
                "bull_conviction": dv.get("bull_conviction"),
                "bear_conviction": dv.get("bear_conviction"),
                "veto_severity": dv.get("veto_severity", "NONE"),
                "line": _format_proposal_line(matched_bank),
            }

        related = [
            {
                "title": str(it.get("title", "")),
                "pub_date": str(it.get("pub_date", "")),
                "url": str(it.get("url", "")),
                "sentiment_vi": str(it.get("sentiment_vi", "")),
            }
            for it in (news_items or [])
            if primary_ticker and str(it.get("ticker", "")).upper() == primary_ticker
            and str(it.get("extraction_status", "")) != "RULE_ROUTINE_ADMIN"
        ][:3]

        mode_used = "rule"
        tokens_used = 0
        if mode == "llm" and clean_title and primary_ticker:
            client = llm_client
            if client is None:
                try:
                    client = LLMClient(
                        provider=provider,
                        model_name=model,
                        base_url=base_url,
                        temperature=0.0,
                        seed=42,
                    )
                except Exception:
                    client = None
            if client is not None and (llm_client is not None or bool(getattr(client, "api_key", None)) or getattr(client, "provider", "") == "ollama"):
                try:
                    client.reset_usage_stats()
                    prop_txt = proposal["line"] if proposal else "Chưa rõ mã"
                    prompt = (
                        f"Tiêu đề CafeF: {clean_title}\n"
                        f"Nội dung rút gọn: {_truncate_words(clean_snippet, 90)}\n"
                        f"Mã chính: {primary_ticker} | Tín hiệu hiện tại: {prop_txt}\n"
                        "Trả JSON {headline, items:[{t,h,s,p}]} tóm tắt 1 ý chính kiểu Apple Intelligence."
                    )
                    batch = client.generate_structured(
                        prompt=prompt,
                        response_model=CompactDigestBatch,
                        system_prompt=self.SYSTEM_PROMPT,
                        max_retries=1,
                    )
                    if batch.items:
                        it0 = batch.items[0]
                        summary_title = _truncate_words(it0.h, 16)
                        summary_body = _truncate_words(it0.s, 36)
                        if proposal and it0.p:
                            proposal["line"] = f"{proposal['action_vi']} (Judge {proposal['judge_score']:+.3f}) — {_truncate_words(it0.p, 24)}"
                    tokens_used = int(client.get_usage_summary().get("est_total_tokens", 0))
                    mode_used = "llm"
                except Exception as exc:
                    logger.warning(f"Analyze page LLM fallback: {exc}")
                    mode_used = "rule_fallback"

        return {
            "url": clean_url,
            "detected_tickers": detected,
            "primary_ticker": primary_ticker,
            "sentiment_hint": sentiment_hint,
            "summary_title": summary_title,
            "summary_body": summary_body,
            "investment_proposal": proposal,
            "related_notifications": related,
            "mode_used": mode_used,
            "tokens_used": tokens_used,
        }


class MobilePushDispatcher:
    """Dispatches compact Apple-style notification digests to Telegram and/or ntfy mobile apps."""

    def __init__(self, config_dir: Optional[Path] = None) -> None:
        base = Path(config_dir) if config_dir else (DATA_DIR / "live")
        self.config_dir = base
        self.config_path = base / "mobile_push_config.json"
        self.state_path = base / "mobile_push_state.json"

    def _load_raw_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "telegram_bot_token": str(os.getenv("TELEGRAM_BOT_TOKEN", "") or "").strip(),
            "telegram_chat_id": str(os.getenv("TELEGRAM_CHAT_ID", "") or "").strip(),
            "ntfy_topic": str(os.getenv("NTFY_TOPIC", "") or "").strip(),
            "ntfy_server": str(os.getenv("NTFY_SERVER", "https://ntfy.sh") or "https://ntfy.sh").strip(),
            "auto_push_on_sync": False,
        }
        if self.config_path.is_file():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for key in cfg:
                        if key in saved and saved[key] is not None:
                            if key == "auto_push_on_sync":
                                cfg[key] = bool(saved[key])
                            elif str(saved[key]).strip():
                                cfg[key] = str(saved[key]).strip()
            except Exception as exc:
                logger.warning(f"Failed to read mobile_push_config.json: {exc}")
        if not cfg["ntfy_server"].startswith(("https://", "http://")):
            cfg["ntfy_server"] = "https://ntfy.sh"
        return cfg

    def _load_state(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def should_auto_push(self) -> bool:
        cfg = self._load_raw_config()
        has_channel = bool(
            (cfg["telegram_bot_token"] and cfg["telegram_chat_id"]) or cfg["ntfy_topic"]
        )
        return bool(cfg.get("auto_push_on_sync")) and has_channel

    def get_public_config(self) -> Dict[str, Any]:
        cfg = self._load_raw_config()
        st = self._load_state()
        return {
            "telegram_configured": bool(cfg["telegram_bot_token"] and cfg["telegram_chat_id"]),
            "telegram_chat_id_masked": _mask_secret(cfg["telegram_chat_id"]),
            "ntfy_configured": bool(cfg["ntfy_topic"]),
            "ntfy_topic": cfg["ntfy_topic"],
            "ntfy_server": cfg["ntfy_server"],
            "auto_push_on_sync": bool(cfg["auto_push_on_sync"]),
            "last_pushed_digest_id": st.get("last_pushed_digest_id", ""),
            "last_pushed_at": st.get("last_pushed_at", ""),
            "last_push_status": st.get("last_push_status", ""),
        }

    def update_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cur = self._load_raw_config()
        if "telegram_bot_token" in payload and payload["telegram_bot_token"] is not None:
            val = str(payload["telegram_bot_token"]).strip()
            if val != "__KEEP__":
                cur["telegram_bot_token"] = val
        if "telegram_chat_id" in payload and payload["telegram_chat_id"] is not None:
            val = str(payload["telegram_chat_id"]).strip()
            if val != "__KEEP__":
                cur["telegram_chat_id"] = val
        if "ntfy_topic" in payload and payload["ntfy_topic"] is not None:
            cur["ntfy_topic"] = re.sub(r"[^A-Za-z0-9_-]", "", str(payload["ntfy_topic"]).strip())
        if "ntfy_server" in payload and payload["ntfy_server"] is not None:
            srv = str(payload["ntfy_server"]).strip().rstrip("/")
            if srv.startswith(("https://", "http://")):
                cur["ntfy_server"] = srv
        if "auto_push_on_sync" in payload:
            cur["auto_push_on_sync"] = bool(payload["auto_push_on_sync"])

        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        return self.get_public_config()

    @staticmethod
    def _collect_top_links(digest: Dict[str, Any], max_total: int = 3) -> List[Dict[str, str]]:
        top_links: List[Dict[str, str]] = []
        seen: set[str] = set()
        for st in (digest.get("stacks") or [])[:4]:
            for lnk in _extract_stack_links(st, max_links=2):
                if lnk["url"] not in seen:
                    seen.add(lnk["url"])
                    top_links.append(lnk)
                    if len(top_links) >= max_total:
                        return top_links
        return top_links

    @staticmethod
    def _action_short_label(action: str) -> str:
        act = str(action or "HOLD").upper()
        if act == "BUY":
            return "Mua thêm"
        if act == "REDUCE":
            return "Giảm tỷ trọng"
        return "Giữ"

    @classmethod
    def _card_proposal_body(cls, st: Dict[str, Any]) -> str:
        base_line = _friendly_proposal_text(st)
        llm_thesis = str(st.get("llm_thesis") or "").strip()
        if llm_thesis:
            # Keep concrete HOSE tick-rounded price levels from base_line, replace reason prose with LLM thesis
            head = base_line.split(" Lý do:", 1)[0].strip()
            return _explain_financial_terms(f"{head} Lý do: {llm_thesis}")
        return base_line

    @classmethod
    def format_mobile_cards(cls, digest: Dict[str, Any], max_cards: int = 3) -> List[Dict[str, Any]]:
        """Build 1 rich, untruncated notification card per top bank (well under ntfy 4096-byte limit)."""
        regime = digest.get("regime") or {}
        reg_key = str(regime.get("name", "SIDEWAYS"))
        reg_vi = REGIME_FRIENDLY_VI.get(reg_key, reg_key)
        cap_pct = _safe_float(regime.get("adjusted_max_exposure_pct"), 50.0)
        vni = regime.get("vni_close")
        vni_txt = f" | VN-Index {float(vni):,.1f}" if vni is not None else ""
        context_line = f"Bối cảnh thị trường: {reg_vi}{vni_txt} | Tỷ trọng cổ phiếu tối đa nên giữ: {cap_pct:.0f}%"

        stacks = list(digest.get("stacks") or [])[:max(1, int(max_cards))]
        cards: List[Dict[str, Any]] = []
        for st in stacks:
            ticker = str(st.get("ticker", "")).upper()
            n_notif = int(st.get("n_notifications", 0))
            close_vnd = _safe_float(st.get("close_vnd"))
            ret_1d = st.get("ret_1d")
            act_short = cls._action_short_label(str(st.get("action", "HOLD")))

            price_part = ""
            if close_vnd > 0:
                price_part = f" {close_vnd:,.0f} VND"
                if ret_1d is not None:
                    price_part += f" ({_safe_float(ret_1d) * 100:+.1f}%)"
            title = f"[{ticker}]{price_part} - {act_short} ({n_notif} tin)"

            s_title = _clean_phrase(st.get("apple_summary_title", ""))
            s_body = str(st.get("apple_summary_body", "")).strip()
            if s_title and s_body and (s_body.startswith(s_title) or s_title.startswith("Gom ")):
                full_news = _explain_financial_terms(s_body)
            elif s_title or s_body:
                raw_news = f"{s_title}. {s_body}".strip(". ")
                full_news = _explain_financial_terms(raw_news + ".")
            else:
                full_news = ""

            proposal_txt = cls._card_proposal_body(st)
            links = _extract_stack_links(st, max_links=2)

            pu_pct = _opt_float(st.get("prob_up_pct"))
            ps_pct = _opt_float(st.get("prob_sideways_pct"))
            pd_pct = _opt_float(st.get("prob_down_pct"))
            tier_vi = str(st.get("conviction_tier_vi") or "").strip()
            prob_line = ""
            if pu_pct is not None and ps_pct is not None and pd_pct is not None:
                prob_line = f"Tăng {pu_pct:.0f}% | Đi ngang {ps_pct:.0f}% | Giảm {pd_pct:.0f}%"
                if tier_vi:
                    prob_line += f" (Độ tin cậy: {tier_vi})"

            lines: List[str] = [
                context_line,
                "",
                f"- Ý chính tin tức: {full_news}",
                "",
                f"- Đề xuất đầu tư: {proposal_txt}",
            ]
            if prob_line:
                lines.append(f"- Xác suất 5 phiên: {prob_line}")
            if links:
                lines.append("")
                if len(links) == 1:
                    lines.append(f"- Link bài viết: {links[0]['url']}")
                else:
                    lines.append("- Link bài viết:")
                    for idx, lnk in enumerate(links, start=1):
                        lines.append(f"  {idx}. {lnk['title']} ({lnk['source_label']}): {lnk['url']}")
            lines.append("")
            lines.append("Lưu ý: Bản tin tham khảo học thuật, nên đọc bài gốc trước khi giao dịch.")

            body = _trim_utf8_bytes("\n".join(lines).strip(), max_bytes=3500)
            cards.append({
                "ticker": ticker,
                "priority": str(st.get("priority", "MEDIUM")),
                "title": title,
                "body": body,
                "links": links,
                "summary_text": full_news,
                "proposal_text": proposal_txt,
                "prob_line": prob_line,
                "context_line": context_line,
            })
        return cards

    @classmethod
    def format_mobile_message(cls, digest: Dict[str, Any]) -> Tuple[str, str]:
        as_of = str(digest.get("as_of", ""))
        total = int(digest.get("total_notifications", 0))
        title = f"Bản tin Ngân hàng HOSE ({as_of}) - {total} thông báo"
        cards = cls.format_mobile_cards(digest, max_cards=3)
        if not cards:
            return title, "Không có thông báo mới trong kỳ."
        parts: List[str] = []
        for idx, card in enumerate(cards):
            if idx == 0:
                parts.append(f"{card['title']}\n{card['body']}")
            else:
                # Avoid repeating context line and disclaimer across combined preview
                body_lines = [
                    ln for ln in card["body"].splitlines()
                    if ln != card["context_line"] and not ln.startswith("Lưu ý: Bản tin tham khảo học thuật")
                ]
                parts.append(f"{card['title']}\n" + "\n".join(body_lines).strip())
        return title, _trim_utf8_bytes("\n\n".join(parts).strip(), max_bytes=3500)

    @classmethod
    def format_telegram_card_payload(cls, card: Dict[str, Any]) -> Dict[str, Any]:
        lines: List[str] = [
            f"<b>{html.escape(card['title'])}</b>",
            html.escape(card["context_line"]),
            "",
            f"- <b>Ý chính tin tức:</b> {html.escape(card['summary_text'])}",
            "",
            f"- <b>Đề xuất đầu tư:</b> {html.escape(card['proposal_text'])}",
        ]
        if card.get("prob_line"):
            lines.append(f"- <b>Xác suất 5 phiên:</b> {html.escape(card['prob_line'])}")
        links = card.get("links") or []
        if links:
            lines.append("")
            if len(links) == 1:
                lnk = links[0]
                lines.append(
                    f'- <b>Link bài viết:</b> <a href="{html.escape(lnk["url"], quote=True)}">'
                    f'{html.escape(lnk["title"])} ({html.escape(lnk["source_label"])})</a>'
                )
            else:
                lines.append("- <b>Link bài viết:</b>")
                for idx, lnk in enumerate(links, start=1):
                    lines.append(
                        f'  {idx}. <a href="{html.escape(lnk["url"], quote=True)}">'
                        f'{html.escape(lnk["title"])} ({html.escape(lnk["source_label"])})</a>'
                    )
        lines.append("")
        lines.append("Lưu ý: Bản tin tham khảo học thuật, nên đọc bài gốc trước khi giao dịch.")

        payload: Dict[str, Any] = {
            "text": "\n".join(lines).strip(),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if links:
            payload["reply_markup"] = {
                "inline_keyboard": [
                    [{"text": f"Đọc bài {idx}: {_truncate_words(lnk['title'], 6)}", "url": lnk["url"]}]
                    for idx, lnk in enumerate(links, start=1)
                ]
            }
        return payload

    @classmethod
    def format_telegram_payload(cls, digest: Dict[str, Any]) -> Dict[str, Any]:
        cards = cls.format_mobile_cards(digest, max_cards=3)
        if not cards:
            return {
                "text": "<b>Bản tin Ngân hàng HOSE</b>\nKhông có thông báo mới trong kỳ.",
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
        if len(cards) == 1:
            return cls.format_telegram_card_payload(cards[0])

        as_of = html.escape(str(digest.get("as_of", "")))
        total = int(digest.get("total_notifications", 0))
        lines: List[str] = [
            f"<b>Bản tin Ngân hàng HOSE ({as_of}) - {total} thông báo</b>",
            html.escape(cards[0]["context_line"]),
            "",
        ]
        all_links: List[Dict[str, str]] = []
        for card in cards:
            lines.append(f"<b>{html.escape(card['title'])}</b>")
            lines.append(f"- Ý chính tin tức: {html.escape(card['summary_text'])}")
            lines.append(f"- Đề xuất đầu tư: {html.escape(card['proposal_text'])}")
            if card.get("prob_line"):
                lines.append(f"- Xác suất 5 phiên: {html.escape(card['prob_line'])}")
            links = card.get("links") or []
            for lnk in links:
                all_links.append(lnk)
                lines.append(
                    f'- Link bài viết: <a href="{html.escape(lnk["url"], quote=True)}">'
                    f'{html.escape(lnk["title"])} ({html.escape(lnk["source_label"])})</a>'
                )
            lines.append("")
        lines.append("Lưu ý: Bản tin tham khảo học thuật, nên đọc bài gốc trước khi giao dịch.")

        payload: Dict[str, Any] = {
            "text": "\n".join(lines).strip(),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if all_links:
            payload["reply_markup"] = {
                "inline_keyboard": [
                    [{"text": f"Đọc tin {lnk['ticker']}: {_truncate_words(lnk['title'], 5)}", "url": lnk["url"]}]
                    for lnk in all_links[:4]
                ]
            }
        return payload

    def preview_digest(self, digest: Dict[str, Any]) -> Dict[str, Any]:
        """Return per-ticker rich cards, combined preview text & clickable article links before pushing."""
        cards = self.format_mobile_cards(digest, max_cards=3)
        title, body = self.format_mobile_message(digest)
        card_summaries = [
            {
                "ticker": c["ticker"],
                "priority": c["priority"],
                "title": c["title"],
                "body": c["body"],
                "bytes_utf8": len(c["body"].encode("utf-8")),
                "links": c["links"],
            }
            for c in cards
        ]
        return {
            "digest_id": digest.get("digest_id", ""),
            "title": title,
            "body": body,
            "cards": card_summaries,
            "top_links": self._collect_top_links(digest, max_total=6),
            "mode_used": digest.get("mode_used", "rule"),
            "tokens_used": digest.get("tokens_used", 0),
        }

    def send_digest(
        self,
        digest: Dict[str, Any],
        force: bool = False,
        timeout: int = 12,
    ) -> Dict[str, Any]:
        cfg = self._load_raw_config()
        st = self._load_state()
        digest_id = str(digest.get("digest_id", ""))

        if not force and digest_id and st.get("last_pushed_digest_id") == digest_id:
            return {
                "ok": True,
                "skipped": True,
                "reason": "duplicate_digest",
                "digest_id": digest_id,
                "channels": {},
                "message": "Bản tóm tắt này đã được gửi về điện thoại trước đó.",
            }

        has_tg = bool(cfg["telegram_bot_token"] and cfg["telegram_chat_id"])
        has_ntfy = bool(cfg["ntfy_topic"])
        if not has_tg and not has_ntfy:
            return {
                "ok": False,
                "skipped": False,
                "reason": "no_channel_configured",
                "digest_id": digest_id,
                "channels": {},
                "message": "Chưa cấu hình ntfy topic hoặc Telegram Bot Token + Chat ID.",
            }

        cards = self.format_mobile_cards(digest, max_cards=3)
        top_links: List[Dict[str, str]] = []
        seen_urls: set[str] = set()
        for c in cards:
            for lnk in c.get("links") or []:
                if lnk["url"] not in seen_urls:
                    seen_urls.add(lnk["url"])
                    top_links.append(lnk)

        channels: Dict[str, Dict[str, Any]] = {}
        any_ok = False
        total_cards = len(cards)

        if has_ntfy:
            ntfy_url = cfg["ntfy_server"].rstrip("/")
            sent_ntfy = 0
            last_status = 0
            errors_ntfy: List[str] = []
            for idx, card in enumerate(cards):
                if idx > 0:
                    time.sleep(0.3)
                prio_val = 4 if card["priority"] == "HIGH" else (3 if card["priority"] == "MEDIUM" else 2)
                ntfy_payload: Dict[str, Any] = {
                    "topic": cfg["ntfy_topic"],
                    "title": card["title"],
                    "message": _trim_utf8_bytes(card["body"], max_bytes=3500),
                    "priority": prio_val,
                }
                c_links = card.get("links") or []
                if c_links:
                    ntfy_payload["click"] = c_links[0]["url"]
                    ntfy_payload["actions"] = [
                        {
                            "action": "view",
                            "label": f"Đọc bài {li}" if len(c_links) > 1 else f"Đọc tin {card['ticker']}",
                            "url": lnk["url"],
                        }
                        for li, lnk in enumerate(c_links, start=1)
                    ]
                try:
                    res = requests.post(
                        ntfy_url,
                        json=ntfy_payload,
                        headers={"Content-Type": "application/json; charset=utf-8"},
                        timeout=timeout,
                    )
                    last_status = res.status_code
                    if 200 <= res.status_code < 300:
                        sent_ntfy += 1
                    else:
                        err_txt = str(res.text or "").strip()[:200]
                        errors_ntfy.append(f"{card['ticker']} HTTP {res.status_code}: {err_txt}")
                        logger.warning(f"ntfy push failed ({card['ticker']}) HTTP {res.status_code}: {err_txt}")
                except Exception as exc:
                    errors_ntfy.append(f"{card['ticker']}: {exc}")
                    logger.warning(f"ntfy push exception ({card['ticker']}): {exc}")

            ok_ntfy = sent_ntfy > 0 and sent_ntfy == total_cards
            any_ok = any_ok or (sent_ntfy > 0)
            info_ntfy: Dict[str, Any] = {
                "ok": ok_ntfy,
                "status_code": last_status,
                "sent_cards": sent_ntfy,
                "total_cards": total_cards,
            }
            if errors_ntfy:
                info_ntfy["error"] = "; ".join(errors_ntfy)
            channels["ntfy"] = info_ntfy

        if has_tg:
            tg_url = f"https://api.telegram.org/bot{cfg['telegram_bot_token']}/sendMessage"
            sent_tg = 0
            last_status_tg = 0
            errors_tg: List[str] = []
            for idx, card in enumerate(cards):
                if idx > 0:
                    time.sleep(0.3)
                tg_payload = self.format_telegram_card_payload(card)
                tg_payload["chat_id"] = cfg["telegram_chat_id"]
                try:
                    res = requests.post(
                        tg_url,
                        json=tg_payload,
                        timeout=timeout,
                    )
                    last_status_tg = res.status_code
                    if 200 <= res.status_code < 300:
                        sent_tg += 1
                    else:
                        err_txt = str(res.text or "").strip()[:200]
                        errors_tg.append(f"{card['ticker']} HTTP {res.status_code}: {err_txt}")
                        logger.warning(f"Telegram push failed ({card['ticker']}) HTTP {res.status_code}: {err_txt}")
                except Exception as exc:
                    errors_tg.append(f"{card['ticker']}: {exc}")
                    logger.warning(f"Telegram push exception ({card['ticker']}): {exc}")

            ok_tg = sent_tg > 0 and sent_tg == total_cards
            any_ok = any_ok or (sent_tg > 0)
            info_tg: Dict[str, Any] = {
                "ok": ok_tg,
                "status_code": last_status_tg,
                "sent_cards": sent_tg,
                "total_cards": total_cards,
            }
            if errors_tg:
                info_tg["error"] = "; ".join(errors_tg)
            channels["telegram"] = info_tg

        now_iso = datetime.now(VN_TZ).isoformat()
        if any_ok:
            st["last_pushed_digest_id"] = digest_id
            st["last_pushed_at"] = now_iso
            st["last_push_status"] = "ok"
            self._save_state(st)
        else:
            st["last_push_status"] = "failed"
            self._save_state(st)

        return {
            "ok": any_ok,
            "skipped": False,
            "digest_id": digest_id,
            "total_cards": total_cards,
            "top_links": top_links,
            "channels": channels,
            "message": (
                f"Đã gửi {total_cards} thẻ phân tích chi tiết kèm link bài viết về điện thoại."
                if any_ok
                else "Gửi thông báo về điện thoại thất bại — kiểm tra cấu hình kênh ntfy/Telegram."
            ),
        }
