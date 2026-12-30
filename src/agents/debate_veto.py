"""Adversarial Multi-Round Debate (Bull vs Bear) + Independent Risk/Compliance Veto (M7).

Architecture comparison against BM02 Single-Pass Council (M5/M6):
- Round 1: `TechnicalAgent`, `FundamentalAgent (PIT)`, `NewsSentimentAgent (PIT)`, `RegimeAgent`
- Round 2..R (Adversarial Debate): `BullAgent` vs `BearAgent` cross-examine the evidence and
  rebut each other's strongest points over `n_rounds` (1 or 2).
- Round 3 (Committee Judge): `DebateJudgeAgent` synthesizes Quantitative Prior + Specialists
  + Bull vs Bear spread into a preliminary `JudgeDecision`.
- Round 4 (Governance Gate): `RiskComplianceVetoAgent` independently challenges BUY/exposure
  decisions against HOSE/BM02 risk rules (crash regime stress, overheated chase, negative news,
  extreme volatility, high Bull-Bear conflict, missing PIT fundamentals in stress) and optionally
  adds an LLM Risk Officer review without ever bypassing deterministic hard vetoes.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.agents.orchestrator import ANONYMIZATION_MAP
from src.agents.schemas import (
    ActionLabel,
    DebateArgument,
    DebateVetoTrace,
    FundamentalSignal,
    JudgeDecision,
    MultiAgentSnapshot,
    NewsSentimentSignal,
    RegimeSignal,
    RiskVetoDecision,
    TechnicalSignal,
    VetoSeverity,
)
from src.agents.self_learning_bot import (
    CompactBankDecision,
    CompactCouncilBatch,
    SelfLearningHOSEBot,
    _mask_real_tickers,
    _truncate_words,
)
from src.agents.specialists import (
    AgentMode,
    FundamentalAgent,
    JudgeAgent,
    NewsSentimentAgent,
    RegimeAgent,
    TechnicalAgent,
)
from src.llm.client import LLMClient


def _clip_unit(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    f = float(val)
    if not np.isfinite(f):
        return 0.5
    if 10.0 <= f <= 100.0:
        f = f / 100.0
    return float(np.clip(f, lo, hi))


def _clip_signed(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(np.clip(float(val), lo, hi)) if np.isfinite(val) else 0.0


class CompactDebateSideItem(BaseModel):
    """Compact LLM structured output item for Bull or Bear debate agent."""

    t: str = Field(..., description="Exact anonymized bank ID (e.g. BANK_1)")
    c: float = Field(..., ge=0.0, le=1.0, description="Side conviction in [0, 1]")
    th: str = Field(..., description="Concise thesis <= 16 words")
    pts: List[str] = Field(default_factory=list, description="Up to 2 short evidence points")

    @field_validator("c", mode="before")
    @classmethod
    def _clamp_c(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        return _clip_unit(f, 0.0, 1.0)


class CompactDebateSideBatch(BaseModel):
    """Cross-sectional Bull or Bear debate output across all 7 HOSE banks."""

    d: List[CompactDebateSideItem]


class CompactRiskOfficerItem(BaseModel):
    """Compact LLM Risk/Compliance Officer review item per bank."""

    t: str = Field(..., description="Exact anonymized bank ID")
    v: Literal["OK", "HAIRCUT", "VETO"] = Field(..., description="Risk officer action")
    m: float = Field(1.0, ge=0.0, le=1.0, description="Exposure multiplier in [0, 1]")
    r: str = Field(..., description="Concise compliance/risk note <= 14 words")

    @field_validator("m", mode="before")
    @classmethod
    def _clamp_m(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 1.0
        return _clip_unit(f, 0.0, 1.0)

    @field_validator("v", mode="before")
    @classmethod
    def _norm_v(cls, v: Any) -> str:
        s = str(v or "OK").strip().upper()
        if s in {"VETO", "HARD_VETO", "BLOCK"}:
            return "VETO"
        if s in {"HAIRCUT", "SOFT_HAIRCUT", "WARN", "REDUCE"}:
            return "HAIRCUT"
        return "OK"


class CompactRiskOfficerBatch(BaseModel):
    """Cross-sectional Risk/Compliance Officer review batch."""

    d: List[CompactRiskOfficerItem]


def _build_bank_feature_table(rows_payload: List[Dict[str, Any]], regime_sig: RegimeSignal) -> str:
    """Build compact anonymized pipe-delimited cross-sectional table (~250 tokens)."""
    header = (
        f"REG:{regime_sig.regime}|CAP:{regime_sig.max_equity_exposure:.2f}|"
        f"VNIm20:{regime_sig.vni_momentum_20d:+.1%}|VNIv20:{regime_sig.vni_volatility_20d_ann:.1%}\n"
        "ID|m5%|s20%|s50%|rsi|vol%|z5|mlP|tech|fnd|nws|note\n"
    )
    lines: List[str] = []
    for x in rows_payload:
        f_str = "-" if not x["has_fund"] else f"{x['fnd']:+.2f}"
        ml_str = "-" if x["ml_scaled"] is None else f"{x['ml_scaled']:+.2f}"
        lines.append(
            f"{x['alias']}|{x['m5']:+.1f}|{x['s20']:+.1f}|{x['s50']:+.1f}|"
            f"{x['rsi']:.0f}|{x['vol']*100:.0f}|{x['z5']:+.1f}|{ml_str}|"
            f"{x['tech']:+.2f}|{f_str}|{x['nws']:+.2f}|{x['note']}"
        )
    return header + "\n".join(lines)


class BullAgent:
    """Adversarial Bull Advocate constructing the strongest upside thesis per bank."""

    SYSTEM_PROMPT = (
        "Bạn là Tác tử Tranh biện Phe Mua (Bull Advocate) cho 7 ngân hàng HOSE (chu kỳ 5 phiên, T+2.5). "
        "Chỉ dùng mã ẩn danh BANK_1..BANK_7, trả JSON {d:[{t,c,th,pts}]} cho ĐỦ tất cả ID. "
        "c trong [0,1], th <=14 từ tiếng Việt hoặc Anh ngắn gọn, pts tối đa 2 ý. Không bao giờ lộ mã thật."
    )

    def evaluate_rule(
        self,
        row: pd.Series,
        tech: TechnicalSignal,
        fund: FundamentalSignal,
        news: NewsSentimentSignal,
        regime: RegimeSignal,
        ml_prior_score: Optional[float],
        ticker_label: str,
        round_num: int = 1,
        opponent_arg: Optional[DebateArgument] = None,
    ) -> DebateArgument:
        z5 = float(row.get("_cs_momentum_5d", 0.0)) if pd.notna(row.get("_cs_momentum_5d")) else 0.0
        s50 = float(row.get("close_to_sma_50d", 0.0)) if pd.notna(row.get("close_to_sma_50d")) else 0.0
        rsi = float(row.get("rsi_14", 50.0)) if pd.notna(row.get("rsi_14")) else 50.0
        ml_scaled = float(np.tanh(float(ml_prior_score) / 0.12)) if (ml_prior_score is not None and np.isfinite(ml_prior_score)) else 0.0

        pts: List[str] = []
        raw_conv = 0.34
        if ml_scaled > 0.05:
            raw_conv += 0.30 * ml_scaled
            pts.append(f"ML Prior dương ({ml_scaled:+.2f})")
        if tech.score > 0.05:
            raw_conv += 0.16 * tech.score
            pts.append(f"Kỹ thuật hỗ trợ ({tech.score:+.2f})")
        if z5 < -0.50 and s50 >= -0.05:
            raw_conv += min(0.14, abs(z5) * 0.07)
            pts.append(f"Nhịp chỉnh lành mạnh z5={z5:+.2f} trên nền SMA50")
        elif rsi <= 42.0:
            raw_conv += 0.06
            pts.append(f"RSI thấp ({rsi:.1f}) dễ hồi ngắn hạn")

        if fund.pit_status == "VERIFIED_PIT" and fund.score > 0.08:
            raw_conv += 0.16 * fund.score
            pts.append(f"BCTC PIT vững ({fund.score:+.2f})")
        if news.sentiment == "POSITIVE" and news.score > 0.12:
            raw_conv += 0.10 * news.score
            pts.append(f"Tin tức PIT tích cực ({news.score:+.2f})")
        if regime.regime in {"BULL_CALM", "SIDEWAYS"}:
            raw_conv += 0.04

        base_conv = _clip_unit(raw_conv, 0.05, 0.95)
        if round_num >= 2 and opponent_arg is not None:
            pressure = max(0.0, float(opponent_arg.conviction) - base_conv)
            adj_conv = _clip_unit(base_conv - 0.12 * pressure, 0.05, 0.95)
            opp_top = opponent_arg.key_points[0] if opponent_arg.key_points else "rủi ro biến động"
            main_pt = pts[0] if pts else "định giá nội tại ổn định"
            thesis = (
                f"Phản biện V{round_num}: Giữ luận điểm Mua nhờ {main_pt}, "
                f"tiết giảm trước cảnh báo ({opp_top}) -> Bull={adj_conv:.2f}."
            )
        else:
            adj_conv = base_conv
            main_str = "; ".join(pts[:2]) if pts else "dư địa hồi phục kỹ thuật tương đối"
            thesis = f"Phe Mua {ticker_label}: {main_str} -> thuyết phục={adj_conv:.2f}."

        if not pts:
            pts.append("Dư địa định giá tương đối trong rổ 7 ngân hàng")
        return DebateArgument(
            side="BULL",
            round_num=round_num,
            ticker=ticker_label,
            conviction=adj_conv,
            thesis=thesis,
            key_points=pts[:3],
        )

    def evaluate_batch_llm(
        self,
        llm_client: LLMClient,
        table_text: str,
        round_num: int = 1,
        opponent_map: Optional[Dict[str, DebateArgument]] = None,
    ) -> Dict[str, CompactDebateSideItem]:
        if round_num == 1 or not opponent_map:
            prompt = (
                f"{table_text}\n\n"
                "VAI TRÒ: Phe Mua (Bull Advocate). Tìm luận điểm tăng giá mạnh nhất (5 phiên tới) cho TỪNG ID dựa trên "
                "mlP dương, nhịp điều chỉnh z5 âm nhưng nền s50 ổn, fnd (khi khác '-'), và tin tức nws dương. "
                "Trả về ĐỦ 7 ID với độ thuyết phục c in [0,1]."
            )
        else:
            bear_lines = [
                f"{alias}|bearC={arg.conviction:.2f}|note={_truncate_words(_mask_real_tickers(arg.thesis), 12)}"
                for alias, arg in sorted(opponent_map.items())
            ]
            prompt = (
                f"{table_text}\n\n"
                "LẬP LUẬN PHE BÁN (VÒNG 1):\n"
                + "\n".join(bear_lines)
                + "\n\nVAI TRÒ: Phản biện Vòng 2 của Phe Mua. Đáp trả điểm yếu nhất mà Phe Bán nêu ra nếu dữ liệu "
                "(mlP/fnd/nws/hồi phục) đủ vững, hoặc hạ c nếu phản biện của Phe Bán quá thuyết phục. Trả ĐỦ 7 ID."
            )
        batch = llm_client.generate_structured(
            prompt=prompt,
            response_model=CompactDebateSideBatch,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=2,
        )
        return {item.t: item for item in batch.d}


class BearAgent:
    """Adversarial Bear Skeptic uncovering downside traps, chasing risks, and macro stress."""

    SYSTEM_PROMPT = (
        "Bạn là Tác tử Tranh biện Phe Bán & Phản biện Rủi ro (Bear Skeptic) cho 7 ngân hàng HOSE (5 phiên, T+2.5). "
        "Chỉ dùng mã ẩn danh BANK_1..BANK_7, trả JSON {d:[{t,c,th,pts}]} cho ĐỦ tất cả ID. "
        "c trong [0,1] (càng cao = rủi ro giảm/phản đối Mua càng mạnh), th <=14 từ, pts tối đa 2 ý. Không lộ mã thật."
    )

    def evaluate_rule(
        self,
        row: pd.Series,
        tech: TechnicalSignal,
        fund: FundamentalSignal,
        news: NewsSentimentSignal,
        regime: RegimeSignal,
        ml_prior_score: Optional[float],
        ticker_label: str,
        round_num: int = 1,
        opponent_arg: Optional[DebateArgument] = None,
    ) -> DebateArgument:
        z5 = float(row.get("_cs_momentum_5d", 0.0)) if pd.notna(row.get("_cs_momentum_5d")) else 0.0
        s50 = float(row.get("close_to_sma_50d", 0.0)) if pd.notna(row.get("close_to_sma_50d")) else 0.0
        rsi = float(row.get("rsi_14", 50.0)) if pd.notna(row.get("rsi_14")) else 50.0
        vol = float(row.get("volatility_20d_ann", 0.22)) if pd.notna(row.get("volatility_20d_ann")) else 0.22
        ml_scaled = float(np.tanh(float(ml_prior_score) / 0.12)) if (ml_prior_score is not None and np.isfinite(ml_prior_score)) else 0.0

        pts: List[str] = []
        raw_conv = 0.28
        if ml_scaled < -0.05:
            raw_conv += 0.28 * abs(ml_scaled)
            pts.append(f"ML Prior âm ({ml_scaled:+.2f})")
        if z5 > 0.80 or rsi >= 68.0:
            raw_conv += 0.15
            pts.append(f"Rủi ro fomo chốt lời ngắn hạn (z5={z5:+.2f}, RSI={rsi:.1f})")
        if vol >= 0.30:
            raw_conv += min(0.16, (vol - 0.25) * 0.8)
            pts.append(f"Biến động giá cao ({vol:.1%}/năm)")
        if s50 < -0.04:
            raw_conv += 0.12
            pts.append(f"Thủng xu hướng trung hạn SMA50 ({s50:+.1%})")
        if fund.pit_status == "VERIFIED_PIT" and fund.score < -0.08:
            raw_conv += 0.15 * abs(fund.score)
            pts.append(f"BCTC PIT suy yếu ({fund.score:+.2f})")
        if news.sentiment == "NEGATIVE" and news.score < -0.15:
            raw_conv += 0.14 * abs(news.score)
            pts.append(f"Tin tức tiêu cực ({news.score:+.2f})")
        if regime.regime == "BEAR_STRESS":
            raw_conv += 0.16
            pts.append("Vĩ mô BEAR_STRESS dễ giảm lan tỏa")
        elif regime.regime == "BULL_VOLATILE":
            raw_conv += 0.08
            pts.append("Thị trường BULL_VOLATILE rung lắc mạnh")

        base_conv = _clip_unit(raw_conv, 0.05, 0.95)
        if round_num >= 2 and opponent_arg is not None:
            bull_cushion = max(0.0, float(opponent_arg.conviction) - base_conv)
            # Bear stays skeptical when structural stress or negative news exists
            sticky = 0.06 if (regime.regime == "BEAR_STRESS" or news.score <= -0.25) else 0.11
            adj_conv = _clip_unit(base_conv - sticky * bull_cushion, 0.05, 0.95)
            opp_top = opponent_arg.key_points[0] if opponent_arg.key_points else "kỳ vọng hồi phục"
            main_pt = pts[0] if pts else "rủi ro T+2.5 và phí giao dịch"
            thesis = (
                f"Phản biện V{round_num}: Cảnh báo {main_pt} bất chấp luận cứ Mua ({opp_top}) -> Bear={adj_conv:.2f}."
            )
        else:
            adj_conv = base_conv
            main_str = "; ".join(pts[:2]) if pts else "áp lực chi phí 50 bps & chu kỳ T+2.5"
            thesis = f"Phe Bán {ticker_label}: {main_str} -> rủi ro={adj_conv:.2f}."

        if not pts:
            pts.append("Áp lực đảo chiều ngắn hạn và chi phí T+2.5")
        return DebateArgument(
            side="BEAR",
            round_num=round_num,
            ticker=ticker_label,
            conviction=adj_conv,
            thesis=thesis,
            key_points=pts[:3],
        )

    def evaluate_batch_llm(
        self,
        llm_client: LLMClient,
        table_text: str,
        round_num: int = 1,
        opponent_map: Optional[Dict[str, DebateArgument]] = None,
    ) -> Dict[str, CompactDebateSideItem]:
        if round_num == 1 or not opponent_map:
            prompt = (
                f"{table_text}\n\n"
                "VAI TRÒ: Phe Bán / Phản biện Rủi ro (Bear Skeptic). Tìm bẫy tăng giá & rủi ro giảm cho TỪNG ID dựa trên "
                "mlP âm, tăng nóng đuổi đỉnh (z5>+0.8 hoặc rsi>=68), vol% cao (>30%), gãy nền s50<-4%, fnd/nws âm hoặc REG căng thẳng. "
                "Trả ĐỦ 7 ID với mức độ phản đối c in [0,1]."
            )
        else:
            bull_lines = [
                f"{alias}|bullC={arg.conviction:.2f}|note={_truncate_words(_mask_real_tickers(arg.thesis), 12)}"
                for alias, arg in sorted(opponent_map.items())
            ]
            prompt = (
                f"{table_text}\n\n"
                "LẬP LUẬN PHE MUA (VÒNG 1):\n"
                + "\n".join(bull_lines)
                + "\n\nVAI TRÒ: Phản biện Vòng 2 của Phe Bán. Chỉ ra điểm mù hoặc rủi ro đảo chiều trong luận điểm Phe Mua "
                "(hoặc hạ nhẹ c nếu cổ phiếu thực sự an toàn vượt trội). Trả ĐỦ 7 ID."
            )
        batch = llm_client.generate_structured(
            prompt=prompt,
            response_model=CompactDebateSideBatch,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=2,
        )
        return {item.t: item for item in batch.d}


class DebateJudgeAgent:
    """Synthesizes Specialists + ML Prior + Bull vs Bear Debate Spread into Preliminary JudgeDecision."""

    SYSTEM_PROMPT = (
        "Trưởng ban Đầu tư Phán quyết Tranh biện (HOSE Banking, 5d T+2.5). "
        "Trả JSON {d:[{t,js,a,c,r}]} cho ĐỦ tất cả ID ẩn danh. "
        "js in [-1,1], c in [0,1], a in {B,H,R}, r<=12 từ. Tuyệt đối không lộ mã thật."
    )

    def __init__(self) -> None:
        self._base_judge = JudgeAgent(mode="rule")

    @staticmethod
    def _derive_action(
        score: float,
        regime_name: str,
        ml_3c_probs: Optional[Dict[str, float]] = None,
    ) -> ActionLabel:
        if ml_3c_probs is not None:
            pu = float(ml_3c_probs.get("UP", 0.0))
            ps = float(ml_3c_probs.get("SIDEWAYS", 0.0))
            pdn = float(ml_3c_probs.get("DOWN", 0.0))
            if ps >= max(pu, pdn) + 0.03 and abs(score) < 0.25:
                return "HOLD"
            if (score >= 0.05 and regime_name != "BEAR_STRESS") or (
                score >= 0.12 and regime_name == "BEAR_STRESS"
            ):
                return "BUY"
            if score <= -0.05 or (regime_name == "BEAR_STRESS" and score < -0.01):
                return "REDUCE"
            return "HOLD"
        if score >= 0.08 and regime_name != "BEAR_STRESS":
            return "BUY"
        if score >= 0.15 and regime_name == "BEAR_STRESS":
            return "BUY"
        if score <= -0.08 or (regime_name == "BEAR_STRESS" and score < 0.0):
            return "REDUCE"
        return "HOLD"

    def evaluate_rule(
        self,
        technical: TechnicalSignal,
        fundamental: FundamentalSignal,
        news: NewsSentimentSignal,
        regime: RegimeSignal,
        ml_prior_score: Optional[float],
        bull_arg: DebateArgument,
        bear_arg: DebateArgument,
        ml_3c_probs: Optional[Dict[str, float]] = None,
    ) -> JudgeDecision:
        base = self._base_judge.evaluate(
            technical=technical,
            fundamental=fundamental,
            news=news,
            regime=regime,
            ml_prior_score=ml_prior_score,
            ml_3c_probs=ml_3c_probs,
        )
        spread = float(bull_arg.conviction - bear_arg.conviction)
        debate_adj = float(np.clip(0.18 * spread, -0.18, 0.18))
        target_score = _clip_signed(base.target_score + debate_adj)
        eff_probs = (
            {"UP": base.prob_up, "SIDEWAYS": base.prob_sideways, "DOWN": base.prob_down}
            if (base.prob_up is not None and base.prob_sideways is not None and base.prob_down is not None)
            else None
        )
        action = self._derive_action(target_score, regime.regime, ml_3c_probs=eff_probs)
        conv = float(np.clip(abs(target_score) * 1.25 + (0.05 if abs(spread) >= 0.25 else 0.0), 0.10, 0.95))

        flags = list(base.risk_flags)
        if bull_arg.conviction >= 0.62 and bear_arg.conviction >= 0.62:
            flags.append("DEBATE_HIGH_DISAGREEMENT")

        rationale = (
            f"Tranh biện {technical.ticker} ({bull_arg.round_num} vòng): "
            f"Bull={bull_arg.conviction:.2f} vs Bear={bear_arg.conviction:.2f} "
            f"(Spread={spread:+.2f}) -> sơ bộ {action} ({target_score:+.3f})."
        )
        return JudgeDecision(
            ticker=technical.ticker,
            as_of=technical.as_of,
            action=action,
            conviction=conv,
            target_score=target_score,
            ml_prior_score=base.ml_prior_score,
            prob_up=base.prob_up,
            prob_sideways=base.prob_sideways,
            prob_down=base.prob_down,
            conviction_tier=base.conviction_tier,
            rationale=rationale,
            risk_flags=flags,
        )

    def evaluate_batch_llm(
        self,
        llm_client: LLMClient,
        table_text: str,
        bull_map: Dict[str, DebateArgument],
        bear_map: Dict[str, DebateArgument],
        regime_sig: RegimeSignal,
        has_prior: bool,
    ) -> Dict[str, CompactBankDecision]:
        debate_rows: List[str] = []
        for alias in sorted(bull_map.keys()):
            b = bull_map[alias]
            s = bear_map[alias]
            spread = b.conviction - s.conviction
            b_note = _truncate_words(_mask_real_tickers(b.thesis), 10)
            s_note = _truncate_words(_mask_real_tickers(s.thesis), 10)
            debate_rows.append(
                f"{alias}|bullC={b.conviction:.2f}|bearC={s.conviction:.2f}|spread={spread:+.2f}|"
                f"BULL:{b_note}||BEAR:{s_note}"
            )
        anchor_guide = (
            "Neo ~75% vào `mlP` (nếu khác '-') và điều chỉnh tối đa +-0.25 dựa trên chất lượng tranh biện Bull vs Bear; "
            "giữ thứ hạng chéo phân hóa rõ top 2-3 mã mua (B) so với nhóm giảm (R)."
            if has_prior
            else "Phân hóa rõ top 2-3 mã thắng tranh biện đặt B (js>0.12), nhóm yếu đặt R (js<-0.12)."
        )
        prompt = (
            f"{table_text}\n\n"
            f"BIÊN BẢN TRANH BIỆN ({regime_sig.regime}, trần tự động={regime_sig.max_equity_exposure:.2f}):\n"
            + "\n".join(debate_rows)
            + f"\n\nHƯỚNG DẪN JUDGE: {anchor_guide} Không phạt kép chế độ thị trường lên tất cả mã. Trả ĐỦ 7 ID."
        )
        batch = llm_client.generate_structured(
            prompt=prompt,
            response_model=CompactCouncilBatch,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=2,
        )
        return {item.t: item for item in batch.d}


class RiskComplianceVetoAgent:
    """Independent post-Judge Risk & Compliance Officer enforcing non-bypassable HOSE safeguards."""

    SYSTEM_PROMPT = (
        "Bạn là Giám đốc Quản trị Rủi ro & Tuân thủ Độc lập (Risk & Compliance Veto Agent). "
        "Trả JSON {d:[{t,v,m,r}]} cho ĐỦ các ID trong danh sách, v in {OK,HAIRCUT,VETO}, m in [0,1], r<=12 từ."
    )

    def evaluate_rule(
        self,
        prelim_judge: JudgeDecision,
        row: pd.Series,
        technical: TechnicalSignal,
        fundamental: FundamentalSignal,
        news: NewsSentimentSignal,
        regime: RegimeSignal,
        bull_arg: DebateArgument,
        bear_arg: DebateArgument,
    ) -> RiskVetoDecision:
        orig_action: ActionLabel = prelim_judge.action
        orig_score = float(prelim_judge.target_score)
        final_score = orig_score
        final_action: ActionLabel = orig_action
        exp_mult = 1.0
        severity: VetoSeverity = "NONE"
        triggered: List[str] = []
        notes: List[str] = []

        rsi = float(row.get("rsi_14", 50.0)) if pd.notna(row.get("rsi_14")) else 50.0
        z5 = float(row.get("_cs_momentum_5d", 0.0)) if pd.notna(row.get("_cs_momentum_5d")) else 0.0
        vol = float(row.get("volatility_20d_ann", 0.22)) if pd.notna(row.get("volatility_20d_ann")) else 0.22

        if orig_action == "BUY":
            # 1. Hard compliance veto in BEAR_STRESS unless exceptional conviction and subdued bear case
            if regime.regime == "BEAR_STRESS" and (orig_score < 0.22 or bear_arg.conviction >= 0.65):
                triggered.append("VETO_BEAR_STRESS_LOW_CONV")
                severity = "HARD_VETO"
                final_action = "HOLD"
                final_score = min(final_score, 0.0)
                exp_mult *= 0.50
                notes.append(f"BEAR_STRESS với Bear={bear_arg.conviction:.2f}")

            # 2. Hard chase guard when short-term overheated relative to banking peer group
            if rsi >= 72.0 and z5 >= 1.10:
                triggered.append("VETO_CHASE_OVERHEATED")
                severity = "HARD_VETO"
                final_action = "HOLD"
                final_score = final_score - 0.18
                exp_mult *= 0.60
                notes.append(f"Quá mua đuổi đỉnh (RSI={rsi:.1f}, z5={z5:+.2f})")

            # 3. Hard negative material news block against fresh BUY
            if news.sentiment == "NEGATIVE" and float(news.score) <= -0.35:
                triggered.append("VETO_NEGATIVE_NEWS_BUY")
                severity = "HARD_VETO"
                final_action = "HOLD"
                final_score = min(final_score - 0.15, 0.04)
                exp_mult *= 0.65
                notes.append(f"Tin tiêu cực mạnh (News={news.score:+.2f})")

            # 4. Soft haircut on extreme stock-level annualized volatility
            if vol >= 0.42:
                triggered.append("VETO_EXTREME_STOCK_VOL")
                if severity != "HARD_VETO":
                    severity = "SOFT_HAIRCUT"
                final_score = final_score - 0.12
                exp_mult *= 0.70
                notes.append(f"Biến động cổ phiếu cực cao ({vol:.1%})")

            # 5. Soft haircut when Bull and Bear are deadlocked at high opposing conviction
            if (
                bull_arg.conviction >= 0.62
                and bear_arg.conviction >= 0.62
                and abs(bull_arg.conviction - bear_arg.conviction) <= 0.12
            ):
                triggered.append("VETO_DEBATE_HIGH_CONFLICT")
                if severity != "HARD_VETO":
                    severity = "SOFT_HAIRCUT"
                final_score = final_score * 0.70
                exp_mult *= 0.80
                notes.append(f"Tranh biện giằng co cao ({bull_arg.conviction:.2f} vs {bear_arg.conviction:.2f})")

            # 6. Soft haircut when verified PIT fundamental data is unavailable during volatile/stress regimes
            if fundamental.pit_status != "VERIFIED_PIT" and regime.regime in {"BEAR_STRESS", "BULL_VOLATILE"}:
                triggered.append("VETO_NO_PIT_FUND_CAP")
                if severity != "HARD_VETO":
                    severity = "SOFT_HAIRCUT"
                final_score = final_score - 0.08
                exp_mult *= 0.85
                notes.append(f"Thiếu BCTC PIT trong {regime.regime}")

            if final_action == "BUY" and final_score < 0.08:
                final_action = "HOLD"

        final_score = _clip_signed(final_score)
        exp_mult = _clip_unit(exp_mult, 0.0, 1.0)
        veto_triggered = bool(triggered)
        approved = not (severity == "HARD_VETO" or final_action != orig_action)

        if veto_triggered:
            tag = "PHỦ QUYẾT CỨNG (HARD VETO)" if severity == "HARD_VETO" else "GIẢM TỶ TRỌNG (HAIRCUT)"
            rationale = (
                f"{tag} [{', '.join(triggered)}]: {'; '.join(notes)}. "
                f"Điều chỉnh {orig_action}->{final_action} (score {orig_score:+.3f}->{final_score:+.3f}, x{exp_mult:.2f})."
            )
        else:
            rationale = f"Risk/Compliance phê duyệt {orig_action} ({orig_score:+.3f}): đạt ngưỡng an toàn HOSE & BM02."

        return RiskVetoDecision(
            ticker=prelim_judge.ticker,
            as_of=prelim_judge.as_of,
            approved=approved,
            veto_triggered=veto_triggered,
            severity=severity,
            original_action=orig_action,
            final_action=final_action,
            original_score=orig_score,
            final_score=final_score,
            exposure_multiplier=exp_mult,
            triggered_rules=triggered,
            rationale=rationale,
        )

    def evaluate_batch_llm(
        self,
        llm_client: LLMClient,
        review_rows: List[Dict[str, Any]],
        regime_sig: RegimeSignal,
    ) -> Dict[str, CompactRiskOfficerItem]:
        """Challenge preliminary Judge decisions using an independent LLM Risk Officer."""
        lines = [
            f"{x['alias']}|act={x['orig_action']}|js={x['orig_score']:+.2f}|bull={x['bull_c']:.2f}|"
            f"bear={x['bear_c']:.2f}|rsi={x['rsi']:.0f}|vol%={x['vol']*100:.0f}|"
            f"pitF={x['pit_f']}|nws={x['nws']:+.2f}|detFlags={','.join(x['det_rules']) or 'NONE'}"
            for x in review_rows
        ]
        prompt = (
            f"REG:{regime_sig.regime}|CAP:{regime_sig.max_equity_exposure:.2f}|"
            f"VNIv20:{regime_sig.vni_volatility_20d_ann:.1%}\n"
            "DANH SÁCH PHÁN QUYẾT SƠ BỘ TỪ JUDGE:\n"
            + "\n".join(lines)
            + "\n\nVAI TRÒ: Kiểm duyệt rủi ro độc lập trước thực thi HOSE T+2.5. "
            "Nếu phát hiện mua đuổi rủi ro cao, tranh biện bất đồng lớn, tin xấu hoặc rủi ro hệ thống bị bỏ sót, "
            "hãy trả v='VETO' (m<=0.6) hoặc v='HAIRCUT' (m in [0.7,0.9]); nếu an toàn trả v='OK', m=1.0. Trả ĐỦ các ID."
        )
        batch = llm_client.generate_structured(
            prompt=prompt,
            response_model=CompactRiskOfficerBatch,
            system_prompt=self.SYSTEM_PROMPT,
            max_retries=2,
        )
        return {item.t: item for item in batch.d}

    @staticmethod
    def merge_llm_officer_decision(
        det_veto: RiskVetoDecision,
        officer_item: Optional[CompactRiskOfficerItem],
        anonymize: bool = True,
    ) -> RiskVetoDecision:
        """Apply optional LLM Risk Officer tightening without ever weakening a deterministic HARD_VETO."""
        if officer_item is None or officer_item.v == "OK":
            return det_veto

        note = _mask_real_tickers(officer_item.r) if anonymize else str(officer_item.r)
        triggered = list(det_veto.triggered_rules)
        severity: VetoSeverity = det_veto.severity
        final_action: ActionLabel = det_veto.final_action
        final_score = float(det_veto.final_score)
        exp_mult = float(det_veto.exposure_multiplier)

        if officer_item.v == "VETO":
            triggered.append("LLM_RISK_OFFICER_VETO")
            severity = "HARD_VETO"
            if final_action == "BUY":
                final_action = "HOLD"
                final_score = min(final_score - 0.14, 0.04)
            exp_mult = min(exp_mult, float(officer_item.m))
        elif officer_item.v == "HAIRCUT":
            triggered.append("LLM_RISK_OFFICER_HAIRCUT")
            if severity == "NONE":
                severity = "SOFT_HAIRCUT"
            if final_action == "BUY":
                final_score = final_score - 0.07
                if final_score < 0.08:
                    final_action = "HOLD"
            exp_mult = min(exp_mult, max(0.55, float(officer_item.m)))

        final_score = _clip_signed(final_score)
        exp_mult = _clip_unit(exp_mult, 0.0, 1.0)
        approved = not (severity == "HARD_VETO" or final_action != det_veto.original_action)
        rationale = f"{det_veto.rationale} | RiskOfficer({officer_item.v}): {note}"
        return det_veto.model_copy(
            update={
                "approved": approved,
                "veto_triggered": True,
                "severity": severity,
                "final_action": final_action,
                "final_score": final_score,
                "exposure_multiplier": exp_mult,
                "triggered_rules": triggered,
                "rationale": rationale,
            }
        )


class DebateVetoOrchestrator:
    """Coordinates Multi-Round Bull/Bear Debate, DebateJudge, and RiskComplianceVetoAgent."""

    def __init__(
        self,
        mode: AgentMode = "rule",
        n_rounds: int = 1,
        enable_veto: bool = True,
        llm_risk_officer: bool = False,
        llm_client: Optional[LLMClient] = None,
        anonymize_tickers: bool = True,
        event_study_priors: Optional[Dict[str, float]] = None,
    ):
        self.mode = mode
        self.n_rounds = int(np.clip(int(n_rounds), 1, 3))
        self.enable_veto = bool(enable_veto)
        self.llm_risk_officer = bool(llm_risk_officer)
        self.llm_client = llm_client
        self.anonymize_tickers = bool(anonymize_tickers)

        self.tech_agent = TechnicalAgent(mode="rule")
        self.fund_agent = FundamentalAgent(mode="rule")
        self.news_agent = NewsSentimentAgent(mode="rule", event_study_priors=event_study_priors)
        self.regime_agent = RegimeAgent()

        self.bull_agent = BullAgent()
        self.bear_agent = BearAgent()
        self.judge_agent = DebateJudgeAgent()
        self.veto_agent = RiskComplianceVetoAgent()

    def evaluate_day(
        self,
        day_panel: pd.DataFrame,
        fundamental_df: Optional[pd.DataFrame] = None,
        news_df: Optional[pd.DataFrame] = None,
        ml_prior_col: Optional[str] = "pred_ML_Logistic",
    ) -> Tuple[List[MultiAgentSnapshot], List[DebateVetoTrace]]:
        """Evaluate all tickers on one session through Specialists -> Debate -> Judge -> Risk Veto."""
        if day_panel.empty:
            return [], []

        enriched = day_panel.copy()
        for col in ("ret_1d", "momentum_5d", "momentum_20d", "close_to_sma_20d", "close_to_sma_50d"):
            if col in enriched.columns and len(enriched) >= 2:
                vals = pd.to_numeric(enriched[col], errors="coerce")
                std_val = float(vals.std(ddof=0))
                enriched[f"_cs_{col}"] = (
                    ((vals - float(vals.mean())) / std_val).clip(-2.5, 2.5).fillna(0.0)
                    if std_val > 1e-12
                    else 0.0
                )

        base_regime = self.regime_agent.evaluate(enriched.iloc[0])
        enriched["_market_regime"] = base_regime.regime
        if news_df is not None and not news_df.empty:
            if self.news_agent._is_structured_pit(news_df):
                self.news_agent._get_prepared_structured_news(news_df)
            elif "published_at" in news_df.columns:
                self.news_agent._get_prepared_news(news_df)

        as_of_ts = pd.to_datetime(enriched["date"].iloc[0]).normalize()
        as_of_str = as_of_ts.strftime("%Y-%m-%d")
        sorted_rows = [r for _, r in enriched.sort_values("ticker").iterrows()]

        row_by_t: Dict[str, pd.Series] = {}
        alias_by_t: Dict[str, str] = {}
        tech_by_t: Dict[str, TechnicalSignal] = {}
        fund_by_t: Dict[str, FundamentalSignal] = {}
        news_by_t: Dict[str, NewsSentimentSignal] = {}
        prior_by_t: Dict[str, Optional[float]] = {}
        probs_by_t: Dict[str, Optional[Dict[str, float]]] = {}
        rows_payload: List[Dict[str, Any]] = []

        for idx_r, row in enumerate(sorted_rows, start=1):
            t = str(row["ticker"])
            alias = ANONYMIZATION_MAP.get(t, f"BANK_{idx_r}") if self.anonymize_tickers else t
            row_by_t[t] = row
            alias_by_t[t] = alias

            t_sig = self.tech_agent.evaluate(row)
            f_sig = self.fund_agent.evaluate(t, as_of_str, fundamental_df=fundamental_df)
            n_sig = self.news_agent.evaluate(t, as_of_str, news_df=news_df)
            tech_by_t[t] = t_sig
            fund_by_t[t] = f_sig
            news_by_t[t] = n_sig

            ml_val = (
                float(row[ml_prior_col])
                if (ml_prior_col and ml_prior_col in row.index and pd.notna(row[ml_prior_col]))
                else None
            )
            prior_by_t[t] = ml_val
            if (
                {"prob_up", "prob_sideways", "prob_down"}.issubset(row.index)
                and pd.notna(row["prob_up"])
                and pd.notna(row["prob_sideways"])
                and pd.notna(row["prob_down"])
            ):
                probs_by_t[t] = {
                    "UP": float(row["prob_up"]),
                    "SIDEWAYS": float(row["prob_sideways"]),
                    "DOWN": float(row["prob_down"]),
                }
            else:
                probs_by_t[t] = None
            ml_scaled = float(np.tanh(ml_val / 0.12)) if ml_val is not None else None
            has_fund = f_sig.pit_status == "VERIFIED_PIT" and f_sig.confidence > 0

            _, note = SelfLearningHOSEBot._extract_top_news_meta(
                t, alias, as_of_ts, news_df, self.news_agent, self.anonymize_tickers
            )
            rows_payload.append({
                "ticker": t,
                "alias": alias,
                "m5": float(row.get("momentum_5d", 0.0)) * 100.0,
                "s20": float(row.get("close_to_sma_20d", 0.0)) * 100.0,
                "s50": float(row.get("close_to_sma_50d", 0.0)) * 100.0,
                "rsi": float(row.get("rsi_14", 50.0)),
                "vol": float(row.get("volatility_20d_ann", 0.22)),
                "z5": float(row.get("_cs_momentum_5d", 0.0)),
                "ml_scaled": ml_scaled,
                "tech": float(t_sig.score),
                "fnd": float(f_sig.score),
                "has_fund": has_fund,
                "nws": float(n_sig.score),
                "note": note,
            })

        use_llm = self.mode == "llm" and self.llm_client is not None
        table_text = _build_bank_feature_table(rows_payload, base_regime) if use_llm else ""

        bull_hist: Dict[str, List[DebateArgument]] = {t: [] for t in row_by_t}
        bear_hist: Dict[str, List[DebateArgument]] = {t: [] for t in row_by_t}
        prev_bull_alias: Dict[str, DebateArgument] = {}
        prev_bear_alias: Dict[str, DebateArgument] = {}

        # Adversarial debate rounds (Round 1 is identical whether n_rounds=1 or n_rounds=2 -> cache reuse)
        for rnd in range(1, self.n_rounds + 1):
            if use_llm:
                assert self.llm_client is not None
                bull_llm = self.bull_agent.evaluate_batch_llm(
                    self.llm_client,
                    table_text=table_text,
                    round_num=rnd,
                    opponent_map=prev_bear_alias if rnd >= 2 else None,
                )
                bear_llm = self.bear_agent.evaluate_batch_llm(
                    self.llm_client,
                    table_text=table_text,
                    round_num=rnd,
                    opponent_map=prev_bull_alias if rnd >= 2 else None,
                )
            else:
                bull_llm = {}
                bear_llm = {}

            next_bull_alias: Dict[str, DebateArgument] = {}
            next_bear_alias: Dict[str, DebateArgument] = {}

            for x in rows_payload:
                t = x["ticker"]
                alias = x["alias"]
                lbl = alias if self.anonymize_tickers else t
                b_item = bull_llm.get(alias) or bull_llm.get(t)
                if b_item is not None:
                    th = _mask_real_tickers(b_item.th) if self.anonymize_tickers else b_item.th
                    pts = [
                        _mask_real_tickers(p) if self.anonymize_tickers else str(p)
                        for p in (b_item.pts or [])[:3]
                    ]
                    b_arg = DebateArgument(
                        side="BULL",
                        round_num=rnd,
                        ticker=t,
                        conviction=float(b_item.c),
                        thesis=th,
                        key_points=pts,
                    )
                else:
                    b_arg = self.bull_agent.evaluate_rule(
                        row=row_by_t[t],
                        tech=tech_by_t[t],
                        fund=fund_by_t[t],
                        news=news_by_t[t],
                        regime=base_regime,
                        ml_prior_score=prior_by_t[t],
                        ticker_label=lbl,
                        round_num=rnd,
                        opponent_arg=prev_bear_alias.get(alias),
                    )
                    b_arg = b_arg.model_copy(update={"ticker": t})

                s_item = bear_llm.get(alias) or bear_llm.get(t)
                if s_item is not None:
                    th_s = _mask_real_tickers(s_item.th) if self.anonymize_tickers else s_item.th
                    pts_s = [
                        _mask_real_tickers(p) if self.anonymize_tickers else str(p)
                        for p in (s_item.pts or [])[:3]
                    ]
                    s_arg = DebateArgument(
                        side="BEAR",
                        round_num=rnd,
                        ticker=t,
                        conviction=float(s_item.c),
                        thesis=th_s,
                        key_points=pts_s,
                    )
                else:
                    s_arg = self.bear_agent.evaluate_rule(
                        row=row_by_t[t],
                        tech=tech_by_t[t],
                        fund=fund_by_t[t],
                        news=news_by_t[t],
                        regime=base_regime,
                        ml_prior_score=prior_by_t[t],
                        ticker_label=lbl,
                        round_num=rnd,
                        opponent_arg=prev_bull_alias.get(alias),
                    )
                    s_arg = s_arg.model_copy(update={"ticker": t})

                bull_hist[t].append(b_arg)
                bear_hist[t].append(s_arg)
                next_bull_alias[alias] = b_arg.model_copy(update={"ticker": alias})
                next_bear_alias[alias] = s_arg.model_copy(update={"ticker": alias})

            prev_bull_alias = next_bull_alias
            prev_bear_alias = next_bear_alias

        # Preliminary Committee Judge Decision
        has_any_prior = any(v is not None for v in prior_by_t.values())
        judge_llm_map: Dict[str, CompactBankDecision] = {}
        if use_llm:
            assert self.llm_client is not None
            judge_llm_map = self.judge_agent.evaluate_batch_llm(
                self.llm_client,
                table_text=table_text,
                bull_map=prev_bull_alias,
                bear_map=prev_bear_alias,
                regime_sig=base_regime,
                has_prior=has_any_prior,
            )

        act_map: Dict[str, ActionLabel] = {"B": "BUY", "H": "HOLD", "R": "REDUCE"}
        prelim_by_t: Dict[str, JudgeDecision] = {}
        for x in rows_payload:
            t = x["ticker"]
            alias = x["alias"]
            final_bull = bull_hist[t][-1]
            final_bear = bear_hist[t][-1]
            j_item = judge_llm_map.get(alias) or judge_llm_map.get(t)
            if j_item is not None:
                rat = _mask_real_tickers(j_item.r) if self.anonymize_tickers else j_item.r
                flags = [f"DEBATE_R{self.n_rounds}_LLM"]
                if final_bull.conviction >= 0.62 and final_bear.conviction >= 0.62:
                    flags.append("DEBATE_HIGH_DISAGREEMENT")
                if base_regime.regime in {"BEAR_STRESS", "BULL_VOLATILE"}:
                    flags.append(f"REGIME_{base_regime.regime}")
                p3 = probs_by_t.get(t)
                prelim_by_t[t] = JudgeDecision(
                    ticker=t,
                    as_of=as_of_str,
                    action=act_map[j_item.a],
                    conviction=float(j_item.c),
                    target_score=float(j_item.js),
                    ml_prior_score=prior_by_t[t],
                    prob_up=round(p3["UP"], 4) if p3 else None,
                    prob_sideways=round(p3["SIDEWAYS"], 4) if p3 else None,
                    prob_down=round(p3["DOWN"], 4) if p3 else None,
                    rationale=rat,
                    risk_flags=flags,
                )
            else:
                prelim_by_t[t] = self.judge_agent.evaluate_rule(
                    technical=tech_by_t[t],
                    fundamental=fund_by_t[t],
                    news=news_by_t[t],
                    regime=base_regime,
                    ml_prior_score=prior_by_t[t],
                    bull_arg=final_bull,
                    bear_arg=final_bear,
                    ml_3c_probs=probs_by_t.get(t),
                )

        # Risk & Compliance Veto Gate
        det_veto_by_t: Dict[str, RiskVetoDecision] = {}
        review_rows: List[Dict[str, Any]] = []
        for x in rows_payload:
            t = x["ticker"]
            p_dec = prelim_by_t[t]
            final_bull = bull_hist[t][-1]
            final_bear = bear_hist[t][-1]
            if self.enable_veto:
                v_dec = self.veto_agent.evaluate_rule(
                    prelim_judge=p_dec,
                    row=row_by_t[t],
                    technical=tech_by_t[t],
                    fundamental=fund_by_t[t],
                    news=news_by_t[t],
                    regime=base_regime,
                    bull_arg=final_bull,
                    bear_arg=final_bear,
                )
                review_rows.append({
                    "alias": x["alias"],
                    "ticker": t,
                    "orig_action": p_dec.action,
                    "orig_score": p_dec.target_score,
                    "bull_c": final_bull.conviction,
                    "bear_c": final_bear.conviction,
                    "rsi": x["rsi"],
                    "vol": x["vol"],
                    "pit_f": fund_by_t[t].pit_status,
                    "nws": x["nws"],
                    "det_rules": v_dec.triggered_rules,
                })
            else:
                v_dec = RiskVetoDecision(
                    ticker=t,
                    as_of=as_of_str,
                    approved=True,
                    veto_triggered=False,
                    severity="NONE",
                    original_action=p_dec.action,
                    final_action=p_dec.action,
                    original_score=p_dec.target_score,
                    final_score=p_dec.target_score,
                    exposure_multiplier=1.0,
                    triggered_rules=[],
                    rationale="Risk Veto tắt (chế độ No-Veto ablation).",
                )
            det_veto_by_t[t] = v_dec

        if self.enable_veto and self.llm_risk_officer and use_llm and review_rows:
            assert self.llm_client is not None
            officer_map = self.veto_agent.evaluate_batch_llm(
                self.llm_client, review_rows=review_rows, regime_sig=base_regime
            )
            for x in rows_payload:
                t = x["ticker"]
                alias = x["alias"]
                off_item = officer_map.get(alias) or officer_map.get(t)
                det_veto_by_t[t] = self.veto_agent.merge_llm_officer_decision(
                    det_veto_by_t[t], off_item, anonymize=self.anonymize_tickers
                )

        # Portfolio-level exposure scaling when Risk Veto intervenes on top BUY candidates
        buy_mults = [
            det_veto_by_t[t].exposure_multiplier
            for t in row_by_t
            if prelim_by_t[t].action == "BUY"
        ]
        day_exp_mult = float(np.mean(buy_mults)) if buy_mults else 1.0
        eff_max_exp = (
            float(np.clip(base_regime.max_equity_exposure * day_exp_mult, 0.0, base_regime.max_equity_exposure))
            if self.enable_veto
            else float(base_regime.max_equity_exposure)
        )
        eff_regime = base_regime.model_copy(update={"max_equity_exposure": eff_max_exp})

        snapshots: List[MultiAgentSnapshot] = []
        traces: List[DebateVetoTrace] = []
        for x in rows_payload:
            t = x["ticker"]
            p_dec = prelim_by_t[t]
            v_dec = det_veto_by_t[t]
            final_bull = bull_hist[t][-1]
            final_bear = bear_hist[t][-1]
            spread = _clip_signed(final_bull.conviction - final_bear.conviction)
            disagree = _clip_unit(min(final_bull.conviction, final_bear.conviction))

            merged_flags = list(p_dec.risk_flags)
            for r_code in v_dec.triggered_rules:
                if r_code not in merged_flags:
                    merged_flags.append(r_code)

            final_rat = p_dec.rationale
            if v_dec.veto_triggered:
                final_rat = f"{p_dec.rationale} || VETO: {v_dec.rationale}"
                if self.anonymize_tickers:
                    final_rat = _mask_real_tickers(final_rat)

            eff_action = v_dec.final_action
            eff_score = v_dec.final_score
            eff_pu = p_dec.prob_up
            eff_ps = p_dec.prob_sideways
            eff_pd = p_dec.prob_down
            eff_tier = p_dec.conviction_tier
            if (
                p_dec.prob_up is not None
                and p_dec.prob_sideways is not None
                and p_dec.prob_down is not None
            ):
                from src.models.ensemble_3class import calibrate_regime_3class_decision

                cal = calibrate_regime_3class_decision(
                    score=v_dec.final_score,
                    p_up=p_dec.prob_up,
                    p_sideways=p_dec.prob_sideways,
                    p_down=p_dec.prob_down,
                    regime=base_regime.regime,
                    veto_severity=v_dec.severity,
                )
                eff_action = cal["action"]
                eff_score = cal["score"]
                eff_pu = cal["prob_up"]
                eff_ps = cal["prob_sideways"]
                eff_pd = cal["prob_down"]
                eff_tier = cal["conviction_tier"]
                v_dec = v_dec.model_copy(
                    update={"final_action": eff_action, "final_score": eff_score}
                )
            elif v_dec.severity == "HARD_VETO":
                eff_tier = "CAUTIOUS"

            final_judge = p_dec.model_copy(
                update={
                    "action": eff_action,
                    "target_score": eff_score,
                    "prob_up": eff_pu,
                    "prob_sideways": eff_ps,
                    "prob_down": eff_pd,
                    "conviction_tier": eff_tier,
                    "rationale": final_rat,
                    "risk_flags": merged_flags,
                }
            )
            snap = MultiAgentSnapshot(
                ticker=t,
                as_of=as_of_str,
                pit_checked=True,
                technical=tech_by_t[t],
                fundamental=fund_by_t[t],
                news=news_by_t[t],
                regime=eff_regime,
                judge=final_judge,
            )
            snapshots.append(snap)
            traces.append(
                DebateVetoTrace(
                    ticker=t,
                    as_of=as_of_str,
                    n_rounds=self.n_rounds,
                    bull_arguments=bull_hist[t],
                    bear_arguments=bear_hist[t],
                    debate_spread=spread,
                    debate_disagreement=disagree,
                    preliminary_judge=p_dec,
                    risk_veto=v_dec,
                    final_snapshot=snap,
                )
            )

        return snapshots, traces


def save_debate_traces_jsonl(traces: Sequence[DebateVetoTrace], output_path: Path) -> Path:
    """Persist auditable Bull/Bear Debate + Risk Veto traces as JSON Lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for tr in traces:
            fh.write(tr.model_dump_json() + "\n")
    return output_path
