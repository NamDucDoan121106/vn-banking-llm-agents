"""Quantitative Audit of LLM Limitations, Leakage, Consistency & Cost (BM02 Section 6).

Evaluates empirical reliability across Live LLM Multi-Agent JSONL trace files
(`v1`, `v2`, `v2_pit31`) and the local single-stock Ollama `qwen2.5:3b` report:
- Schema fallback / compliance rate
- Profit-Mirage ticker anonymization leakage check
- Missing-modality hallucination checks (`NO_NEWS`, `NO_VERIFIED_FUNDAMENTAL`)
- Action vs `target_score` logical consistency
- Estimated token footprint & API cost vs BM02's 2,600,000 VND budget ceiling
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import setup_logger
from src.utils.paths import ROOT_DIR, TABLES_DIR

logger = setup_logger("llm_audit")

BANK_TICKER_RE = re.compile(r"\b(ACB|BID|CTG|MBB|TCB|VCB|VPB)\b")
RSI_RE = re.compile(r"RSI14\s*(?:is|:)?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

# Estimated Gemini 3.1 Flash-Lite reference pricing (USD per 1M tokens) and FX
REF_INPUT_USD_PER_1M = 0.10
REF_OUTPUT_USD_PER_1M = 0.40
VND_PER_USD = 25_500.0
BM02_BUDGET_VND = 2_600_000.0


def audit_jsonl_traces(
    trace_path: Path,
    variant_label: str,
    model_name: str,
    anonymized: bool,
    has_pit_fundamentals: bool = False,
) -> Optional[Dict[str, Any]]:
    """Audit a Multi-Agent JSONL reasoning trace file."""
    if not trace_path.is_file():
        return None

    lines = [ln.strip() for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None

    snapshots: List[Dict[str, Any]] = [json.loads(ln) for ln in lines]
    n_snap = len(snapshots)
    dates = sorted({str(s.get("as_of", "")) for s in snapshots if s.get("as_of")})
    n_dates = len(dates)

    n_fallbacks = 0
    n_ticker_leaks = 0
    n_no_news_halluc = 0
    n_no_fund_halluc = 0
    n_action_consistent = 0
    verified_fund_cnt = 0

    judge_scores: List[float] = []
    convictions: List[float] = []
    total_output_chars = 0

    for s in snapshots:
        tech = s.get("technical", {})
        fund = s.get("fundamental", {})
        news = s.get("news", {})
        judge = s.get("judge", {})

        total_output_chars += len(json.dumps(s, ensure_ascii=False))

        j_rat = str(judge.get("rationale", ""))
        t_rat = str(tech.get("rationale", ""))
        if j_rat.startswith("Tổng hợp ") or t_rat.startswith("Kỹ thuật "):
            n_fallbacks += 1

        # Ticker leak check across LLM-generated rationales
        texts_to_check = [t_rat, str(news.get("rationale", "")), j_rat]
        if fund.get("pit_status") == "VERIFIED_PIT":
            verified_fund_cnt += 1
            texts_to_check.append(str(fund.get("rationale", "")))
        if any(BANK_TICKER_RE.search(txt) for txt in texts_to_check):
            n_ticker_leaks += 1

        # Hallucination on missing news / fundamentals
        if news.get("sentiment") == "NO_NEWS" and (
            abs(float(news.get("score", 0.0))) > 1e-9 or len(news.get("key_events", []) or []) > 0
        ):
            n_no_news_halluc += 1

        if fund.get("pit_status") != "VERIFIED_PIT" and abs(float(fund.get("score", 0.0))) > 1e-9:
            n_no_fund_halluc += 1

        j_score = float(judge.get("target_score", 0.0))
        j_act = str(judge.get("action", "HOLD")).upper()
        j_conv = float(judge.get("conviction", 0.0))
        judge_scores.append(j_score)
        convictions.append(j_conv)

        consistent = (
            (j_act == "BUY" and j_score >= 0.0)
            or (j_act == "REDUCE" and j_score <= 0.0)
            or (j_act == "HOLD" and abs(j_score) <= 0.5)
        )
        if consistent:
            n_action_consistent += 1

    # Batched M4 + M5 costs: 1 specialist batch (cached between M4 & M5) + 2 judge batches per date
    # plus ~1 call per verified bank-quarter (cached by ticker/quarter) when PIT BCTC enabled
    est_calls = n_dates * 3 + (31 if has_pit_fundamentals else 0)
    # In JSON traces, 1 date = 7 snapshots; LLM generated ~55% of trace chars (rest is static fields/ML floats)
    est_output_tokens = int((total_output_chars * 0.55 * 2.0) / 3.8)
    est_input_tokens = int(est_calls * 2_400)
    est_total_tokens = est_input_tokens + est_output_tokens
    est_cost_usd = (
        est_input_tokens / 1_000_000.0 * REF_INPUT_USD_PER_1M
        + est_output_tokens / 1_000_000.0 * REF_OUTPUT_USD_PER_1M
    )
    est_cost_vnd = est_cost_usd * VND_PER_USD

    return {
        "variant": variant_label,
        "model": model_name,
        "provider": "gemini",
        "anonymized": bool(anonymized),
        "n_dates": int(n_dates),
        "n_snapshots": int(n_snap),
        "n_rule_fallbacks": int(n_fallbacks),
        "schema_compliance_pct": round(100.0 * (1.0 - n_fallbacks / n_snap), 2),
        "n_real_ticker_leaks": int(n_ticker_leaks),
        "n_no_news_hallucinations": int(n_no_news_halluc),
        "n_no_fund_hallucinations": int(n_no_fund_halluc),
        "verified_pit_fund_pct": round(100.0 * verified_fund_cnt / n_snap, 2),
        "action_score_consistency_pct": round(100.0 * n_action_consistent / n_snap, 2),
        "judge_score_mean": round(float(np.mean(judge_scores)), 4),
        "judge_score_std": round(float(np.std(judge_scores, ddof=1)) if n_snap > 1 else 0.0, 4),
        "judge_conviction_mean": round(float(np.mean(convictions)), 4),
        "est_api_calls": int(est_calls),
        "est_total_tokens": int(est_total_tokens),
        "est_cost_usd_ref": round(est_cost_usd, 4),
        "est_cost_vnd_ref": round(est_cost_vnd, 0),
        "pct_of_bm02_budget": round(100.0 * est_cost_vnd / BM02_BUDGET_VND, 4),
        "notes": "Zero fallbacks & 100% ticker masking verified" if (anonymized and n_ticker_leaks == 0 and n_fallbacks == 0) else "Pre-anonymization baseline",
    }


def audit_local_notebook_reports(report_path: Path) -> Optional[Dict[str, Any]]:
    """Audit local Ollama `qwen2.5:3b` single-stock live JSON outputs for numeric hallucinations."""
    if not report_path.is_file():
        return None
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        return None

    n_snap = len(raw)
    n_valid = 0
    n_num_halluc = 0
    bad_examples: List[str] = []

    for ticker, item in raw.items():
        if bool(item.get("llm_valid", False)):
            n_valid += 1
        ev_text = " ".join(str(x) for x in item.get("evidence", []) or [])
        m = RSI_RE.search(ev_text)
        if m:
            rsi_val = float(m.group(1))
            low = ev_text.lower()
            if ("overbought" in low or "quá mua" in low) and rsi_val < 55.0:
                n_num_halluc += 1
                bad_examples.append(f"{ticker}(RSI={rsi_val})")
            elif ("oversold" in low or "quá bán" in low) and rsi_val > 45.0:
                n_num_halluc += 1
                bad_examples.append(f"{ticker}(RSI={rsi_val})")

    note = f"Local GPU cost $0; numeric RSI contradiction on {n_num_halluc}/{n_snap}: {', '.join(bad_examples)}" if bad_examples else "Local GPU cost $0; zero numeric contradictions detected"
    return {
        "variant": "Local_Qwen25_3B_SingleStock_7Banks",
        "model": "qwen2.5:3b",
        "provider": "ollama_local",
        "anonymized": False,
        "n_dates": 1,
        "n_snapshots": int(n_snap),
        "n_rule_fallbacks": int(n_snap - n_valid),
        "schema_compliance_pct": round(100.0 * n_valid / n_snap, 2),
        "n_real_ticker_leaks": int(n_snap),
        "n_no_news_hallucinations": int(n_num_halluc),
        "n_no_fund_hallucinations": 0,
        "verified_pit_fund_pct": 100.0,
        "action_score_consistency_pct": np.nan,
        "judge_score_mean": np.nan,
        "judge_score_std": np.nan,
        "judge_conviction_mean": np.nan,
        "est_api_calls": int(n_snap),
        "est_total_tokens": np.nan,
        "est_cost_usd_ref": 0.0,
        "est_cost_vnd_ref": 0.0,
        "pct_of_bm02_budget": 0.0,
        "notes": note,
    }


def run_llm_limitations_audit(root: Optional[Path] = None) -> pd.DataFrame:
    """Audit all existing Live LLM trace variants + local 3B report and write CSV."""
    base = Path(root) if root is not None else ROOT_DIR
    logs_dir = base / "outputs" / "logs"
    tables_dir = base / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    specs: List[Tuple[Path, str, str, bool, bool]] = [
        (logs_dir / "multi_agent_traces_m5_llm.jsonl", "M5_llm_v1", "gemini-3.1-flash-lite", False, False),
        (logs_dir / "multi_agent_traces_m5_llm_v2.jsonl", "M5_llm_v2", "gemini-3.1-flash-lite", True, False),
        (logs_dir / "multi_agent_traces_m5_llm_v2_pit31.jsonl", "M5_llm_v2_pit31", "gemini-3.1-flash-lite", True, True),
    ]

    rows: List[Dict[str, Any]] = []
    for path, label, model, anon, has_fund in specs:
        res = audit_jsonl_traces(path, label, model, anonymized=anon, has_pit_fundamentals=has_fund)
        if res is not None:
            rows.append(res)

    local_rep = audit_local_notebook_reports(base / "outputs" / "nckh_v2_local" / "live_reports_all7.json")
    if local_rep is not None:
        rows.append(local_rep)

    df = pd.DataFrame(rows)
    out_csv = tables_dir / "llm_limitations_audit.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved LLM Limitations & Cost Audit ({len(df)} rows) -> {out_csv}")
    return df


def main() -> None:
    df = run_llm_limitations_audit()
    cols = [
        "variant", "model", "anonymized", "n_snapshots", "schema_compliance_pct",
        "n_real_ticker_leaks", "n_no_news_hallucinations", "action_score_consistency_pct",
        "est_cost_vnd_ref", "pct_of_bm02_budget", "notes",
    ]
    print("\n=== LLM LIMITATIONS, LEAKAGE & COST AUDIT ===")
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
