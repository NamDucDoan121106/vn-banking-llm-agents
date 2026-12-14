#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V6: scope-aware, unit-aware and basis-diagnostic reconciliation.

This script is additive and read-only with respect to source Parquet/PDF/OCR files.
It never promotes values into the research Parquet automatically.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VERSION = "v6"
TOLERANCE_DEFAULT = 0.5  # VND million

# Mapping is deliberately limited to items in the project's actual 36-item catalog.
# net_customer_loans remains provisional because the official label can mean net
# loans whereas the raw catalog label does not disambiguate gross/net presentation.
CROSSWALK = {
    "total_assets": ("balance", "BS_TOTAL_ASSETS", "HIGH", "Total assets"),
    "total_liabilities": ("balance", "BS_TOTAL_LIABILITIES", "HIGH", "Total liabilities"),
    "total_equity": ("balance", "BS_EQUITY", "HIGH", "Equity"),
    "total_liabilities_and_equity": ("balance", "BS_TOTAL_LIABILITIES_AND_EQUITY", "HIGH", "Total liabilities and equity"),
    "net_interest_income": ("income", "IS_NET_INTEREST_INCOME", "HIGH", "Net interest income"),
    "profit_after_tax": ("income", "IS_NET_PROFIT_AFTER_TAX", "HIGH", "Net profit after tax"),
    "non_controlling_interests": ("income", "IS_MINORITY_INTEREST", "MEDIUM", "NCI; preserve report sign convention"),
    "parent_profit": ("income", "IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY", "HIGH", "Profit attributable to parent shareholders"),
    "net_customer_loans": ("balance", "BS_LOANS_TO_CUSTOMERS", "LOW", "Provisional only: confirm gross/net and allowance presentation before comparison"),
}

UNMAPPED_REASONS = {
    "profit_before_tax": "The supplied 36-item catalog has no canonical profit-before-tax code.",
    "customer_deposits": "The supplied 36-item catalog has no dedicated customer-deposits code.",
    "gross_customer_loans": "The supplied catalog does not separate gross customer loans from net loans.",
    "loan_provision": "The supplied catalog has no dedicated loan-loss provision balance item.",
}

FLOW_METRICS = {
    "net_interest_income",
    "profit_after_tax",
    "non_controlling_interests",
    "parent_profit",
}


def norm_ticker(v: Any) -> str:
    return str(v).strip().upper()


def norm_period(v: Any) -> str:
    s = str(v).upper().strip().replace(" ", "").replace("_", "").replace("-", "")
    m = re.search(r"(20\d{2})Q?([1-4])", s)
    if m:
        return f"{m.group(1)}Q{m.group(2)}"
    return s


def period_quarters(year: int, q_start: int, q_end: int) -> list[str]:
    return [f"{year}Q{q}" for q in range(q_start, q_end + 1)]


def unit_to_vnd_million(value: Any, unit: Any, catalog_unit: Any = None) -> tuple[float | None, str]:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None, "NON_NUMERIC"
    if not np.isfinite(n):
        return None, "NON_FINITE"
    u = str(unit or "").strip().upper()
    if u in {"", "NAN", "NONE", "UNKNOWN"}:
        u = str(catalog_unit or "").strip().upper()
    if u in {"NAN", "NONE", "UNKNOWN"}:
        u = ""
    u = u.replace("Đ", "D")
    if "MILLION" in u or "TRIEU" in u:
        return n, "ALREADY_VND_MILLION"
    if "THOUSAND" in u or "NGHIN" in u:
        return n / 1000.0, "THOUSAND_VND_TO_MILLION"
    if "VND" in u or "DONG" in u or u in {"VNĐ", "VND"}:
        return n / 1_000_000.0, "VND_TO_MILLION"
    return None, f"UNSUPPORTED_UNIT:{u or 'BLANK'}"


def period_request(obs: pd.Series) -> tuple[str, list[str], str]:
    """Return method, raw periods, scope note for each official observation."""
    scope = str(obs.get("period_scope", "")).upper()
    metric = str(obs.get("metric_code", ""))
    if scope.startswith("AS_OF_"):
        return "DIRECT_SNAPSHOT", ["2025Q3"], "Balance-sheet/snapshot value: use 2025-Q3 only; do not sum quarters."
    m = re.search(r"(20\d{2})", scope)
    year = int(m.group(1)) if m else 0
    if scope.startswith("Q3_STANDALONE_") and year:
        return "DIRECT_QUARTER", [f"{year}Q3"], "Standalone Q3 flow: compare to raw Q3 quarter only."
    if scope.startswith("YTD_9M_") and year and metric in FLOW_METRICS:
        return "SUM_Q1_Q3", period_quarters(year, 1, 3), "9M YTD: candidate sum of Q1+Q2+Q3 quarterly observations."
    if scope.startswith("YTD_9M_") and year:
        return "NOT_APPLICABLE", [], "YTD aggregation is only defined here for flow metrics."
    return "UNSUPPORTED_SCOPE", [], f"No period rule for scope={scope!r}, metric={metric!r}."


def read_observations(input_dir: Path) -> pd.DataFrame:
    candidates = [
        input_dir / "financial_statement_source_verified_observations_v5.csv",
        input_dir / "financial_statement_source_verified_observations_v4.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p)
            required = {"observation_id", "ticker", "period", "report_basis", "metric_code", "period_scope", "value", "unit"}
            miss = required - set(df.columns)
            if miss:
                raise ValueError(f"{p.name} missing columns: {sorted(miss)}")
            df["ticker"] = df["ticker"].map(norm_ticker)
            return df
    raise FileNotFoundError("Could not find source_verified_observations_v5.csv or _v4.csv in input directory")


def validate_inputs(fund: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    req_fund = {"ticker", "fiscal_period", "statement_type", "item_code", "value"}
    miss = req_fund - set(fund.columns)
    if miss:
        raise ValueError(f"fundamental Parquet missing columns: {sorted(miss)}")
    req_cat = {"statement_type", "item_code", "unit"}
    miss_cat = req_cat - set(catalog.columns)
    if miss_cat:
        raise ValueError(f"fundamental catalog missing columns: {sorted(miss_cat)}")
    f = fund.copy()
    f["ticker_norm"] = f["ticker"].map(norm_ticker)
    f["period_norm"] = f["fiscal_period"].map(norm_period)
    f["statement_type_norm"] = f["statement_type"].astype(str).str.strip().str.lower()
    f["item_code_norm"] = f["item_code"].astype(str).str.strip().str.upper()
    if "unit" not in f.columns:
        f["unit"] = "UNKNOWN"
    c = catalog.copy()
    c["item_code_norm"] = c["item_code"].astype(str).str.strip().str.upper()
    c["statement_type_norm"] = c["statement_type"].astype(str).str.strip().str.lower()
    return f, c


def get_period_rows(f: pd.DataFrame, ticker: str, statement: str, item_code: str, periods: list[str]) -> pd.DataFrame:
    mask = (
        f["ticker_norm"].eq(ticker)
        & f["statement_type_norm"].eq(statement)
        & f["item_code_norm"].eq(item_code)
        & f["period_norm"].isin(periods)
    )
    return f.loc[mask].copy()


def evaluate_one(obs: pd.Series, f: pd.DataFrame, catalog: pd.DataFrame, tolerance: float) -> dict[str, Any]:
    ticker = norm_ticker(obs.get("ticker"))
    metric = str(obs.get("metric_code", ""))
    mapping = CROSSWALK.get(metric)
    base = {
        "observation_id": obs.get("observation_id", ""),
        "ticker": ticker,
        "period": obs.get("period", ""),
        "report_basis": obs.get("report_basis", ""),
        "metric_code": metric,
        "period_scope": obs.get("period_scope", ""),
        "official_value_vnd_million": pd.to_numeric(pd.Series([obs.get("value")]), errors="coerce").iloc[0],
        "official_unit": obs.get("unit", ""),
        "official_source_type": obs.get("source_type", ""),
        "official_source_url": obs.get("source_url", ""),
        "official_printed_page": obs.get("printed_page", ""),
        "official_verification_status": obs.get("verification_status", ""),
    }
    if mapping is None:
        return {
            **base,
            "fundamental_statement_type": "",
            "fundamental_item_code": "",
            "mapping_confidence": "NONE",
            "mapping_status": "NOT_IN_CANONICAL_CATALOG",
            "mapping_note": UNMAPPED_REASONS.get(metric, "No reviewed semantic crosswalk."),
            "raw_periods_required": "",
            "raw_periods_found": "",
            "raw_period_count": 0,
            "raw_values_vnd_million": "",
            "raw_value_vnd_million": np.nan,
            "difference_vnd_million": np.nan,
            "abs_difference_vnd_million": np.nan,
            "unit_conversion": "",
            "alignment_status": "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG",
            "scope_method": "NOT_EVALUATED",
            "scope_note": UNMAPPED_REASONS.get(metric, "No reviewed semantic crosswalk."),
            "raw_basis_metadata": "ABSENT_FROM_RAW_SCHEMA",
        }

    statement, item_code, confidence, note = mapping
    cat_match = catalog[(catalog["item_code_norm"] == item_code.upper()) & (catalog["statement_type_norm"] == statement)]
    if cat_match.empty:
        return {
            **base,
            "fundamental_statement_type": statement,
            "fundamental_item_code": item_code,
            "mapping_confidence": confidence,
            "mapping_status": "CROSSWALK_CODE_NOT_PRESENT_IN_CATALOG",
            "mapping_note": note,
            "raw_periods_required": "",
            "raw_periods_found": "",
            "raw_period_count": 0,
            "raw_values_vnd_million": "",
            "raw_value_vnd_million": np.nan,
            "difference_vnd_million": np.nan,
            "abs_difference_vnd_million": np.nan,
            "unit_conversion": "",
            "alignment_status": "CROSSWALK_CODE_NOT_PRESENT_IN_CATALOG",
            "scope_method": "NOT_EVALUATED",
            "scope_note": "The mapping exists in code but the catalog does not contain the item.",
            "raw_basis_metadata": "ABSENT_FROM_RAW_SCHEMA",
        }

    method, periods, scope_note = period_request(obs)
    cat_unit = cat_match.iloc[0].get("unit", "")
    if not periods:
        return {
            **base,
            "fundamental_statement_type": statement,
            "fundamental_item_code": item_code,
            "mapping_confidence": confidence,
            "mapping_status": "PROVISIONAL" if confidence == "LOW" else "MAPPED",
            "mapping_note": note,
            "raw_periods_required": "",
            "raw_periods_found": "",
            "raw_period_count": 0,
            "raw_values_vnd_million": "",
            "raw_value_vnd_million": np.nan,
            "difference_vnd_million": np.nan,
            "abs_difference_vnd_million": np.nan,
            "unit_conversion": "",
            "alignment_status": "UNSUPPORTED_SCOPE_OR_NOT_APPLICABLE",
            "scope_method": method,
            "scope_note": scope_note,
            "raw_basis_metadata": "ABSENT_FROM_RAW_SCHEMA",
        }

    rows = get_period_rows(f, ticker, statement, item_code, periods)
    # Exact raw key duplicates make the value ambiguous; do not pick first row.
    duplicate_periods = rows["period_norm"].duplicated(keep=False).any() if not rows.empty else False
    found_periods = sorted(rows["period_norm"].unique().tolist())
    required_periods = periods
    # For Q3 direct / balance snapshot, one row is enough. For YTD, all Q1-Q3 components are required.
    if duplicate_periods:
        status = "DUPLICATE_RAW_KEYS"
        raw_value = np.nan
        diff = np.nan
        conversions = []
        raw_vals = []
    elif rows.empty:
        status = "HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE"
        raw_value = np.nan
        diff = np.nan
        conversions = []
        raw_vals = []
    elif method == "SUM_Q1_Q3" and set(found_periods) != set(required_periods):
        status = "INCOMPLETE_Q1_Q3_INPUTS_FOR_YTD"
        raw_value = np.nan
        diff = np.nan
        conversions = []
        raw_vals = []
    else:
        # Convert each period first, then sum, preserving the component values for audit.
        raw_vals = []
        conversions = []
        for _, r in rows.sort_values("period_norm").iterrows():
            val, conv = unit_to_vnd_million(r.get("value"), r.get("unit", "UNKNOWN"), cat_unit)
            raw_vals.append(val)
            conversions.append(conv)
        if any(v is None for v in raw_vals) or not np.isfinite(pd.to_numeric(pd.Series(raw_vals), errors="coerce")).all():
            status = "UNIT_OR_VALUE_NOT_COMPARABLE"
            raw_value = np.nan
            diff = np.nan
        else:
            raw_value = float(np.sum(raw_vals))
            official = float(base["official_value_vnd_million"]) if pd.notna(base["official_value_vnd_million"]) else np.nan
            diff = raw_value - official if np.isfinite(official) else np.nan
            if not np.isfinite(diff):
                status = "OFFICIAL_VALUE_NOT_NUMERIC"
            elif abs(diff) <= tolerance:
                status = "DIRECT_MATCH" if method != "SUM_Q1_Q3" else "YTD_SUM_MATCH_CANDIDATE"
            else:
                # For 9M, compare Q3-only as a diagnostic, never as the accepted scope.
                if method == "SUM_Q1_Q3":
                    q3 = rows.loc[rows["period_norm"].eq(periods[-1])]
                    if len(q3) == 1:
                        q3v, _ = unit_to_vnd_million(q3.iloc[0].get("value"), q3.iloc[0].get("unit", "UNKNOWN"), cat_unit)
                        if q3v is not None and abs(q3v - official) <= tolerance:
                            status = "Q3_ROW_MATCHES_YTD_OFFICIAL_SCOPE_REVIEW_SOURCE_PERIOD_SEMANTICS"
                        else:
                            status = "NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION"
                    else:
                        status = "NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION"
                else:
                    status = "NUMERIC_MISMATCH"

    # Check direct source aggregation separately for 9M diagnostics.
    q3_diag_value = np.nan
    if method == "SUM_Q1_Q3" and not rows.empty and not duplicate_periods:
        q3row = rows.loc[rows["period_norm"].eq(periods[-1])]
        if len(q3row) == 1:
            q3_diag_value, _ = unit_to_vnd_million(q3row.iloc[0].get("value"), q3row.iloc[0].get("unit", "UNKNOWN"), cat_unit)

    # LOW-confidence loan mapping cannot become an accepted numeric match.
    if confidence == "LOW" and status in {"DIRECT_MATCH", "YTD_SUM_MATCH_CANDIDATE"}:
        status = "NUMERIC_MATCH_BUT_CROSSWALK_PROVISIONAL"

    return {
        **base,
        "fundamental_statement_type": statement,
        "fundamental_item_code": item_code,
        "mapping_confidence": confidence,
        "mapping_status": "PROVISIONAL" if confidence == "LOW" else "MAPPED",
        "mapping_note": note,
        "raw_periods_required": ";".join(required_periods),
        "raw_periods_found": ";".join(found_periods),
        "raw_period_count": len(rows),
        "raw_values_vnd_million": ";".join("" if v is None else f"{v:.10g}" for v in raw_vals),
        "raw_value_vnd_million": raw_value,
        "q3_raw_value_diagnostic_vnd_million": q3_diag_value,
        "difference_vnd_million": diff,
        "abs_difference_vnd_million": abs(diff) if np.isfinite(diff) else np.nan,
        "unit_conversion": ";".join(conversions),
        "alignment_status": status,
        "scope_method": method,
        "scope_note": scope_note,
        "raw_basis_metadata": "ABSENT_FROM_RAW_SCHEMA",
    }


def make_basis_diagnostic(alignment: pd.DataFrame) -> pd.DataFrame:
    """Infer only a candidate basis from multiple independent numeric matches."""
    rows = []
    if alignment.empty:
        return pd.DataFrame(columns=["ticker", "candidate_basis", "consolidated_match_metrics", "separate_match_metrics", "basis_inference_status", "note"])
    eligible = alignment[alignment["mapping_confidence"].isin(["HIGH", "MEDIUM"])].copy()
    eligible = eligible[eligible["alignment_status"].isin(["DIRECT_MATCH", "YTD_SUM_MATCH_CANDIDATE"])]
    for ticker in sorted(alignment["ticker"].dropna().unique()):
        g = eligible[eligible["ticker"] == ticker]
        by_basis = {}
        for basis in ["CONSOLIDATED", "SEPARATE"]:
            bg = g[g["report_basis"].astype(str).str.upper() == basis]
            by_basis[basis] = sorted(bg["metric_code"].dropna().astype(str).unique().tolist())
        c, s = len(by_basis["CONSOLIDATED"]), len(by_basis["SEPARATE"])
        if max(c, s) >= 2 and abs(c - s) >= 2:
            candidate = "CONSOLIDATED" if c > s else "SEPARATE"
            status = "MULTI_METRIC_NUMERIC_BASIS_CANDIDATE_NOT_RAW_METADATA"
        elif c or s:
            candidate = "UNRESOLVED"
            status = "INSUFFICIENT_OR_TIED_MATCH_EVIDENCE"
        else:
            candidate = "UNRESOLVED"
            status = "NO_NUMERIC_MATCH_EVIDENCE"
        rows.append({
            "ticker": ticker,
            "candidate_basis": candidate,
            "consolidated_match_metrics": ";".join(by_basis["CONSOLIDATED"]),
            "consolidated_match_metric_count": c,
            "separate_match_metrics": ";".join(by_basis["SEPARATE"]),
            "separate_match_metric_count": s,
            "basis_inference_status": status,
            "note": "Basis candidate is inferred from numeric matches only; raw dataset still lacks report_basis metadata and must not be relabeled automatically.",
        })
    return pd.DataFrame(rows)


def make_schema_audit(f: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ticker, statement), g in f.groupby(["ticker_norm", "statement_type_norm"]):
        rows.append({
            "ticker": ticker,
            "statement_type": statement,
            "raw_rows": len(g),
            "period_count": g["period_norm"].nunique(),
            "periods": ";".join(sorted(g["period_norm"].dropna().unique())),
            "item_count": g["item_code_norm"].nunique(),
            "duplicate_key_rows": int(g.duplicated(["period_norm", "item_code_norm"], keep=False).sum()),
            "has_2025Q1": bool((g["period_norm"] == "2025Q1").any()),
            "has_2025Q2": bool((g["period_norm"] == "2025Q2").any()),
            "has_2025Q3": bool((g["period_norm"] == "2025Q3").any()),
            "has_2024Q1_Q3_all": all((g["period_norm"] == p).any() for p in ["2024Q1", "2024Q2", "2024Q3"]),
            "has_2025Q1_Q3_all": all((g["period_norm"] == p).any() for p in ["2025Q1", "2025Q2", "2025Q3"]),
            "raw_report_basis_column": "report_basis" in f.columns,
        })
    return pd.DataFrame(rows)


def build_promotion_gate(alignment: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in alignment.iterrows():
        status = str(r.get("alignment_status", ""))
        if status in {"DIRECT_MATCH", "YTD_SUM_MATCH_CANDIDATE"} and r.get("mapping_confidence") == "HIGH":
            decision = "ELIGIBLE_FOR_MANUAL_REVIEW_ONLY"
            reason = "Numeric and scope-aligned candidate; report basis and PIT provenance are still not stored in raw dataset."
        elif status == "NUMERIC_MATCH_BUT_CROSSWALK_PROVISIONAL":
            decision = "BLOCKED_PROVISIONAL_MAPPING"
            reason = "Gross/net or accounting presentation mapping has not been fully established."
        elif status == "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG":
            decision = "BLOCKED_NO_CANONICAL_ITEM"
            reason = r.get("mapping_note", "No canonical item mapping.")
        else:
            decision = "BLOCKED_REVIEW_REQUIRED"
            reason = "Scope, raw coverage, unit, basis or numeric reconciliation remains unresolved."
        rows.append({
            "observation_id": r.get("observation_id"),
            "ticker": r.get("ticker"),
            "report_basis": r.get("report_basis"),
            "metric_code": r.get("metric_code"),
            "period_scope": r.get("period_scope"),
            "alignment_status": status,
            "promotion_decision": decision,
            "blocking_reason": reason,
            "raw_has_report_basis": False,
            "raw_has_period_scope": False,
            "raw_available_date_status": "UNVERIFIED_IN_ORIGINAL_DATASET",
            "automatic_parquet_promotion": False,
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Scope-aware financial statement/raw fundamental alignment V6")
    ap.add_argument("--input-dir", default="outputs/quality/reconciliation_v2/final_v5")
    ap.add_argument("--fundamental-parquet", default="data/research/fund_quarterly_unverified.parquet")
    ap.add_argument("--catalog-file", default="outputs/quality/fundamental_item_catalog.csv")
    ap.add_argument("--output-dir", default="outputs/quality/reconciliation_v2/final_v6")
    ap.add_argument("--tolerance-million", type=float, default=TOLERANCE_DEFAULT)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    fund_path = Path(args.fundamental_parquet)
    catalog_path = Path(args.catalog_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    obs = read_observations(input_dir)
    if not fund_path.exists():
        raise FileNotFoundError(f"Fundamental Parquet not found: {fund_path}")
    try:
        fund0 = pd.read_parquet(fund_path)
    except Exception as exc:
        raise RuntimeError("Cannot read fundamental Parquet. Run this script in the project .venv with pandas and pyarrow/fastparquet installed. No source files were modified.") from exc
    if not catalog_path.exists():
        raise FileNotFoundError(f"Fundamental catalog not found: {catalog_path}")
    catalog0 = pd.read_csv(catalog_path)
    fund, catalog = validate_inputs(fund0, catalog0)

    evaluated = [evaluate_one(row, fund, catalog, args.tolerance_million) for _, row in obs.iterrows()]
    alignment = pd.DataFrame(evaluated)
    basis_diag = make_basis_diagnostic(alignment)
    schema_audit = make_schema_audit(fund, catalog)
    gate = build_promotion_gate(alignment)
    status_summary = (
        alignment.groupby(["ticker", "report_basis", "metric_code", "alignment_status"], dropna=False)
        .size().reset_index(name="observation_count")
    )

    mapping_gaps = pd.DataFrame([
        {"metric_code": code, "reason": reason, "catalog_contains_equivalent_code": False, "automatic_mapping": False}
        for code, reason in UNMAPPED_REASONS.items()
    ])

    alignment.to_csv(output_dir / "financial_statement_alignment_v6.csv", index=False, encoding="utf-8-sig")
    basis_diag.to_csv(output_dir / "financial_statement_basis_diagnostic_v6.csv", index=False, encoding="utf-8-sig")
    schema_audit.to_csv(output_dir / "financial_statement_raw_schema_audit_v6.csv", index=False, encoding="utf-8-sig")
    gate.to_csv(output_dir / "financial_statement_promotion_gate_v6.csv", index=False, encoding="utf-8-sig")
    status_summary.to_csv(output_dir / "financial_statement_alignment_summary_v6.csv", index=False, encoding="utf-8-sig")
    mapping_gaps.to_csv(output_dir / "financial_statement_mapping_gaps_v6.csv", index=False, encoding="utf-8-sig")

    counts = alignment["alignment_status"].value_counts(dropna=False).to_dict()
    report_basis_present = "report_basis" in fund.columns
    period_scope_present = "period_scope" in fund.columns
    availability_present = {c: c in fund.columns for c in ["announce_date", "available_date", "availability_status"]}
    report = [
        "# Financial Statement Reconciliation - V6",
        "",
        f"- Official source observations: **{len(obs)}**",
        f"- Fundamental raw rows: **{len(fund)}**",
        f"- Alignment rows: **{len(alignment)}**",
        f"- Raw `report_basis` column: **{report_basis_present}**",
        f"- Raw `period_scope` column: **{period_scope_present}**",
        f"- Availability columns: **{availability_present}**",
        "",
        "## Scope-correct comparison logic",
        "",
        "- Balance-sheet observations use the 2025-Q3 snapshot only.",
        "- Q3 standalone income observations compare only with the raw 2025-Q3 quarter.",
        "- 9M YTD income observations compare with the candidate sum of Q1 + Q2 + Q3 for the same year.",
        "- Historical periods are only assessed when the required raw quarters are present; missing periods are reported explicitly.",
        "- The 9M sum is a candidate quarterly aggregation, not an assumption silently written into the dataset.",
        "",
        "## Alignment status counts",
        "",
        "| Status | Rows |",
        "|---|---:|",
    ] + [f"| `{k}` | {int(v)} |" for k, v in counts.items()] + [
        "",
        "## Basis diagnostic",
        "",
        "Basis candidates are inferred from multiple numeric matches only. They are not raw metadata and do not authorize rewriting the raw data's report basis.",
        "",
        "## Promotion decision",
        "",
        "Automatic Parquet promotion is **BLOCKED**. To promote data, the project must store report basis, period scope, source document/page/URL, publication date, and a point-in-time availability rule in a versioned long table.",
        "",
        "## Source safety",
        "",
        "No PDF, OCR, raw Parquet, V4 baseline or V5 outputs were modified. All outputs are additive under the requested output directory.",
    ]
    (output_dir / "financial_statement_final_report_v6.md").write_text("\n".join(report), encoding="utf-8")

    manifest = {
        "version": VERSION,
        "input_dir": str(input_dir),
        "fundamental_parquet": str(fund_path),
        "fundamental_rows": len(fund),
        "source_observations": len(obs),
        "alignment_rows": len(alignment),
        "alignment_status_counts": {str(k): int(v) for k, v in counts.items()},
        "raw_report_basis_present": report_basis_present,
        "raw_period_scope_present": period_scope_present,
        "availability_columns_present": availability_present,
        "automatic_promotion": False,
        "source_files_modified": False,
        "tolerance_vnd_million": args.tolerance_million,
    }
    (output_dir / "financial_statement_finalization_manifest_v6.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("===== FINANCIAL STATEMENT FINALIZATION V6 =====")
    print(f"Observations: {len(obs)} | Fundamental rows: {len(fund)} | Alignment rows: {len(alignment)}")
    print("Raw report_basis:", report_basis_present, "| raw period_scope:", period_scope_present)
    print("Alignment statuses:", {str(k): int(v) for k, v in counts.items()})
    print("Automatic Parquet promotion: BLOCKED (no source data modified)")
    print("Outputs:", output_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
