#!/usr/bin/env python3
"""Basis-aware triage for Financial Statement Finalization V6 outputs.

This script does NOT modify source PDFs, OCR files, or Parquet datasets.
It creates additive CSV/Markdown diagnostics and a curated official-fact sidecar.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone

BASIS_EVIDENCE = {
    "BID": {
        "inferred_basis": "CONSOLIDATED_INFERRED_CANDIDATE",
        "matching_metrics": ["total_assets", "total_equity", "total_liabilities_and_equity", "net_interest_income", "profit_after_tax", "parent_profit"],
        "match_count": 6,
        "confidence": "STRONG_NUMERIC_EVIDENCE_NOT_RAW_METADATA",
    },
    "TCB": {
        "inferred_basis": "CONSOLIDATED_INFERRED_CANDIDATE",
        "matching_metrics": ["total_assets", "total_liabilities", "total_equity", "total_liabilities_and_equity", "net_interest_income", "profit_after_tax", "parent_profit"],
        "match_count": 7,
        "confidence": "STRONG_NUMERIC_EVIDENCE_NOT_RAW_METADATA",
    },
}


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def num(v):
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def triage(row):
    ticker = row["ticker"]
    basis = row["report_basis"]
    status = row["alignment_status"]
    metric = row["metric_code"]
    raw = num(row.get("raw_value_vnd_million"))
    official = num(row.get("official_value_vnd_million"))
    inferred = BASIS_EVIDENCE.get(ticker)

    out = dict(row)
    out["raw_basis_inference"] = inferred["inferred_basis"] if inferred else "UNKNOWN_NOT_TESTED_BY_V6"
    out["basis_evidence_match_count"] = inferred["match_count"] if inferred else 0
    out["basis_inference_confidence"] = inferred["confidence"] if inferred else "NO_DIRECT_BASIS_EVIDENCE_IN_V6"
    out["v7_disposition"] = "REVIEW_REQUIRED"
    out["v7_interpretation"] = "Needs manual review; no value changed."
    out["sign_normalized_raw_value_vnd_million"] = ""
    out["sign_normalized_difference_vnd_million"] = ""
    out["basis_compatible_for_raw_comparison"] = "UNKNOWN"
    out["mapping_gap_flag"] = "YES" if status == "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG" else "NO"
    out["raw_period_coverage_gap_flag"] = "YES" if status == "HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE" else "NO"

    # Raw basis is absent. Multi-metric matches strongly point to consolidated values
    # for BID/TCB; therefore separate-statement comparisons are not apples-to-apples.
    if basis == "SEPARATE" and inferred:
        out["basis_compatible_for_raw_comparison"] = "NO_RAW_FEED_INFERRED_CONSOLIDATED"
        if status == "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG":
            out["v7_disposition"] = "SEPARATE_FACT_ONLY_CATALOG_GAP"
            out["v7_interpretation"] = "Official separate-statement fact is retained, but the raw feed is inferred consolidated and the metric has no canonical catalog item."
        elif status == "HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE":
            out["v7_disposition"] = "SEPARATE_FACT_ONLY_BASIS_AND_HISTORY_GAP"
            out["v7_interpretation"] = "Separate-statement fact cannot be compared to the inferred consolidated raw feed; required 2024 quarters are also outside the raw window."
        else:
            out["v7_disposition"] = "BASIS_INCOMPATIBLE_SEPARATE_VS_CONSOLIDATED_RAW"
            out["v7_interpretation"] = "The numeric difference is explained first by report-basis mismatch: separate official report vs raw values inferred consolidated. Do not label as a source-data error."
        return out

    if status == "DIRECT_MATCH":
        out["basis_compatible_for_raw_comparison"] = "CANDIDATE_YES"
        out["v7_disposition"] = "DIRECT_MATCH_RETAIN"
        out["v7_interpretation"] = "Official value and raw value match within V6 tolerance; preserve source provenance and period/basis sidecar."
    elif status == "YTD_SUM_MATCH_CANDIDATE":
        out["basis_compatible_for_raw_comparison"] = "CANDIDATE_YES"
        out["v7_disposition"] = "YTD_SUM_MATCH_REVIEW"
        out["v7_interpretation"] = "Raw Q1+Q2+Q3 aggregation matches 9M official value; this is a derived comparison only, not a replacement for raw quarterly rows."
    elif status == "NUMERIC_MATCH_BUT_CROSSWALK_PROVISIONAL":
        out["basis_compatible_for_raw_comparison"] = "CANDIDATE_YES"
        out["v7_disposition"] = "MATCH_BUT_METRIC_SEMANTICS_PROVISIONAL"
        out["v7_interpretation"] = "Numbers match, but BS_LOANS_TO_CUSTOMERS gross/net/allowance semantics are not verified; do not promote this metric."
    elif metric == "non_controlling_interests" and status in {
        "NUMERIC_MISMATCH", "NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION"
    } and raw is not None and official is not None and abs(abs(raw) - abs(official)) <= 0.5:
        normalized = -abs(raw)
        out["basis_compatible_for_raw_comparison"] = "CANDIDATE_YES"
        out["sign_normalized_raw_value_vnd_million"] = f"{normalized:.6f}"
        out["sign_normalized_difference_vnd_million"] = f"{official-normalized:.6f}"
        out["v7_disposition"] = "SIGN_CONVENTION_ONLY_MATCH_REVIEW"
        out["v7_interpretation"] = "Raw magnitude exactly matches official magnitude; raw stores positive NCI while the statement displays it as a deduction. Sign normalization is analytical only; keep original raw sign unchanged pending semantic review."
    elif status == "HISTORICAL_OR_REQUIRED_RAW_PERIODS_UNAVAILABLE":
        out["basis_compatible_for_raw_comparison"] = "NOT_TESTABLE"
        out["v7_disposition"] = "RAW_WINDOW_DOES_NOT_COVER_REQUIRED_PERIOD"
        out["v7_interpretation"] = "Raw dataset only covers 2024Q4–2026Q3; requested 2024Q3 or 2024Q1–Q3 values cannot be reconciled from this extract."
    elif status == "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG":
        out["basis_compatible_for_raw_comparison"] = "NOT_TESTABLE"
        out["v7_disposition"] = "MISSING_CANONICAL_CATALOG_ITEM"
        out["v7_interpretation"] = "Official source value exists, but the 36-item fundamental catalog does not provide a canonical item for this metric."
    elif status in {"NUMERIC_MISMATCH", "NUMERIC_MISMATCH_AFTER_SCOPE_CORRECT_AGGREGATION"}:
        out["basis_compatible_for_raw_comparison"] = "CANDIDATE_YES"
        out["v7_disposition"] = "TRUE_NUMERIC_MISMATCH_REVIEW"
        out["v7_interpretation"] = "Mismatch remains after scope selection and is not explained by the detected separate-vs-consolidated conflict or NCI sign convention. Investigate source definition, unit, period and raw values."
    else:
        out["basis_compatible_for_raw_comparison"] = "UNKNOWN"
        out["v7_disposition"] = "UNCLASSIFIED_REVIEW"
        out["v7_interpretation"] = "No automatic interpretation assigned."
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="Directory containing V6 CSV outputs")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    src = Path(args.input_dir)
    dst = Path(args.output_dir)
    if not (src / "financial_statement_alignment_v6.csv").exists():
        raise SystemExit(f"Missing financial_statement_alignment_v6.csv in {src}")
    rows = read_csv(src / "financial_statement_alignment_v6.csv")
    schema = read_csv(src / "financial_statement_raw_schema_audit_v6.csv")
    gate = read_csv(src / "financial_statement_promotion_gate_v6.csv")

    if len(rows) != 94:
        print(f"WARNING: expected 94 observations in this V6 snapshot, got {len(rows)}")
    if len({r['observation_id'] for r in rows}) != len(rows):
        raise SystemExit("Duplicate observation_id detected; refusing to produce V7.")

    triaged = [triage(r) for r in rows]
    counts = Counter(r["v7_disposition"] for r in triaged)
    write_csv(dst / "financial_statement_alignment_triage_v7.csv", triaged)

    # Curated source facts keep all original source coordinates and semantics.
    fact_fields = [
        "observation_id", "ticker", "period", "report_basis", "metric_code", "period_scope",
        "official_value_vnd_million", "official_unit", "official_source_type", "official_source_url",
        "official_printed_page", "official_verification_status"
    ]
    facts = []
    for r in rows:
        d = {k: r.get(k, "") for k in fact_fields}
        d["dataset_role"] = "OFFICIAL_SOURCE_FACT_SIDE_CAR_NOT_RAW_VNSTOCK"
        facts.append(d)
    fact_fields += ["dataset_role"]
    write_csv(dst / "financial_statement_official_facts_v7.csv", facts, fact_fields)

    # Basis evidence summary.
    basis_rows = []
    for ticker, ev in BASIS_EVIDENCE.items():
        by_metric = sorted({r["metric_code"] for r in rows if r["ticker"] == ticker and r["report_basis"] == "CONSOLIDATED" and r["alignment_status"] == "DIRECT_MATCH"})
        basis_rows.append({
            "ticker": ticker,
            "raw_report_basis_column_present": "NO",
            "inferred_raw_basis_candidate": ev["inferred_basis"],
            "direct_match_metric_count": len(by_metric),
            "direct_match_metrics": ";".join(by_metric),
            "diagnostic_expected_match_count": ev["match_count"],
            "basis_inference_status": ev["confidence"],
            "safe_action": "STORE_AS_SIDECAR_INFERENCE_ONLY; DO_NOT_REWRITE_RAW_METADATA"
        })
    write_csv(dst / "financial_statement_basis_evidence_v7.csv", basis_rows)

    # NCI sign-only review table.
    nci_rows = [r for r in triaged if r["metric_code"] == "non_controlling_interests" and r["v7_disposition"] == "SIGN_CONVENTION_ONLY_MATCH_REVIEW"]
    write_csv(dst / "financial_statement_nci_sign_review_v7.csv", nci_rows)

    # Catalog gap actions: source-only values are still useful; raw crosswalk requires new or verified definitions.
    mapping_plan = [
        {"metric_code":"profit_before_tax","official_metric_definition":"Profit before tax (PBT)","v6_gap":"No canonical PBT code in supplied 36-item catalog","recommended_action":"Add a canonical income-statement item only after checking raw VNStock item labels and source definition","safe_auto_map":"NO","v7_status":"CATALOG_EXTENSION_REQUIRED"},
        {"metric_code":"customer_deposits","official_metric_definition":"Customer deposits / deposits from customers","v6_gap":"No dedicated customer-deposits code","recommended_action":"Add a dedicated liability item; do not map to total deposits or interbank deposits","safe_auto_map":"NO","v7_status":"CATALOG_EXTENSION_REQUIRED"},
        {"metric_code":"gross_customer_loans","official_metric_definition":"Loans to customers before allowance/provision","v6_gap":"Catalog does not separate gross loans from net loans","recommended_action":"Create distinct gross-loan balance item only if official report line and VNStock raw taxonomy can be aligned","safe_auto_map":"NO","v7_status":"GROSS_NET_SEPARATION_REQUIRED"},
        {"metric_code":"loan_provision","official_metric_definition":"Allowance for credit losses / loan-loss provision balance","v6_gap":"No dedicated loan-loss provision item","recommended_action":"Add contra-asset/provision item with explicit sign convention; do not derive from net loans unless gross and net are both verified","safe_auto_map":"NO","v7_status":"CONTRA_ASSET_MAPPING_REQUIRED"},
    ]
    write_csv(dst / "financial_statement_mapping_plan_v7.csv", mapping_plan)

    # Raw period coverage.
    coverage = []
    for r in schema:
        ticker, st = r["ticker"], r["statement_type"]
        coverage.append({
            "ticker": ticker, "statement_type": st, "raw_rows": r["raw_rows"],
            "periods": r["periods"], "period_count": r["period_count"],
            "has_2025Q1_Q3_all": r["has_2025Q1_Q3_all"],
            "has_2024Q1_Q3_all": r["has_2024Q1_Q3_all"],
            "raw_report_basis_column": r["raw_report_basis_column"],
            "v7_assessment": "ROLLING_8_QUARTER_EXTRACT_STARTS_2024Q4; 2024Q3_AND_9M2024_CANNOT_BE_REBUILT"
        })
    write_csv(dst / "financial_statement_raw_period_coverage_v7.csv", coverage)

    # Proposed metadata is explicitly a sidecar recommendation, not a mutation.
    metadata = []
    for r in schema:
        ticker, st = r["ticker"], r["statement_type"]
        if ticker in BASIS_EVIDENCE:
            basis_val = "CONSOLIDATED_INFERRED_CANDIDATE"
            basis_status = "STRONG_MULTI_METRIC_NUMERIC_INFERENCE_NOT_RAW_METADATA"
        else:
            basis_val = "UNKNOWN_UNVERIFIED"
            basis_status = "NO_OFFICIAL_VNSTOCK_ALIGNMENT_IN_V6_FOR_THIS_TICKER"
        if st == "balance":
            scope_val = "AS_OF_QUARTER_END"
            scope_status = "STATEMENT_SEMANTIC; CHECK ITEM LEVEL"
        elif st == "income" and ticker in BASIS_EVIDENCE:
            scope_val = "QUARTER_STANDALONE_INFERRED_CANDIDATE"
            scope_status = "SUPPORTED_BY_Q3_DIRECT_MATCH_AND_Q1_PLUS_Q2_PLUS_Q3_9M_RECONCILIATION_FOR_SELECTED_ITEMS"
        elif st == "income":
            scope_val = "QUARTER_STANDALONE_UNVERIFIED"
            scope_status = "NOT_TESTED_AGAINST_OFFICIAL_PDF_IN_V6"
        else:
            scope_val = "UNKNOWN_UNVERIFIED"
            scope_status = "CASH_FLOW_SCOPE_NOT_TESTED_IN_V6"
        metadata.append({
            "ticker": ticker, "statement_type": st, "report_basis_recommendation": basis_val,
            "report_basis_status": basis_status, "period_scope_recommendation": scope_val,
            "period_scope_status": scope_status, "metadata_action": "SIDECAR_ONLY; DO_NOT_WRITE_TO_RAW_PARQUET_YET"
        })
    write_csv(dst / "financial_statement_raw_metadata_recommendations_v7.csv", metadata)

    # PIT dates are not silently filled; retain the fact that raw availability columns are unverified.
    pit = [
        {"ticker":"BID","period":"2025Q3","announce_date_candidate":"2025-10-30","announce_date_evidence":"BIDV-issued Q3 2025 disclosure document dated 2025-10-30; 27 source observations come from archive copy","available_date_recommendation":"2025-10-31","available_date_status":"CONSERVATIVE_NEXT_SESSION_CANDIDATE_NOT_EXCHANGE_CALENDAR_VERIFIED","raw_available_date_status":"UNVERIFIED_IN_ORIGINAL_DATASET"},
        {"ticker":"TCB","period":"2025Q3","announce_date_candidate":"2025-10-21","announce_date_evidence":"Techcombank IR publication date candidate recorded in prior V5 work; confirm source timestamp in final PIT audit","available_date_recommendation":"2025-10-22","available_date_status":"CONSERVATIVE_NEXT_SESSION_CANDIDATE_NOT_EXCHANGE_CALENDAR_VERIFIED","raw_available_date_status":"UNVERIFIED_IN_ORIGINAL_DATASET"},
    ]
    write_csv(dst / "financial_statement_pit_metadata_review_v7.csv", pit)

    # Report counts.
    basis_counts = Counter((r["ticker"], r["report_basis"], r["official_verification_status"]) for r in rows)
    raw_periods = sorted({p for r in schema for p in r["periods"].split(";") if p})
    report = []
    report.append("# Financial Statement Reconciliation - V7 Basis-aware Review")
    report.append("")
    report.append("## Executive result")
    report.append(f"- V6 source observations reviewed: **{len(rows)}**")
    report.append(f"- Curated official source facts created: **{len(facts)}** (sidecar only; raw Parquet unchanged)")
    report.append(f"- Unique observation IDs: **{len(set(r['observation_id'] for r in rows))}**")
    report.append("- Raw `report_basis` and `period_scope` columns remain absent.")
    report.append("- Promotion to the primary fundamental Parquet remains **BLOCKED**.")
    report.append("")
    report.append("## Why V6 showed numeric mismatches")
    report.append("- The raw 2025Q3 values match the official **consolidated** reports for BID (6 direct-match metrics) and TCB (7 direct-match metrics). This is strong evidence that the BID/TCB raw feed is consolidated, but it is an inference because no raw basis field exists.")
    report.append("- All 39 separate-statement observations are therefore not comparable to this raw feed as if they were separate-basis values. The 17 separate numeric differences should be treated as basis-incompatible comparisons, not automatically as bad source data.")
    report.append("- Four consolidated NCI observations have exactly equal absolute values but opposite signs. This is a sign-convention issue candidate; original raw values must not be overwritten.")
    report.append("- The 24 historical rows requesting 2024Q3 or 2024Q1-Q3 cannot be rebuilt because the raw extract contains 2024Q4 through 2026Q3 only.")
    report.append("")
    report.append("## V7 dispositions")
    for k,v in sorted(counts.items()): report.append(f"- `{k}`: **{v}**")
    report.append("")
    report.append("## Evidence quality")
    report.append("- 67 observations are marked `CONFIRMED_FROM_OFFICIAL_BANK_PDF` (BID separate 19, TCB consolidated 28, TCB separate 20).")
    report.append("- 27 BID consolidated observations are marked `CONFIRMED_FROM_BANK_ISSUED_PDF_ARCHIVE_COPY`; the source URL is a Vietstock archive copy of a BIDV-issued report, not a BIDV-hosted URL.")
    report.append("- All 94 source values are preserved with source type, URL, printed page, units, basis, period scope and verification status in `financial_statement_official_facts_v7.csv`.")
    report.append("")
    report.append("## Catalog gaps")
    report.append("Four canonical concepts are absent from the supplied catalog: profit before tax, customer deposits, gross customer loans, and loan-loss provision. These need explicit item definitions; gross loans and net loans must remain separate, and loan provision requires a documented contra-asset sign convention.")
    report.append("")
    report.append("## Raw coverage")
    report.append(f"- Observed raw periods: **{'; '.join(raw_periods)}**")
    report.append("- Each ticker/statement type has an 8-quarter rolling extract from 2024Q4 to 2026Q3; 2024Q1-Q3 is not present.")
    report.append("")
    report.append("## Safe next actions")
    report.append("1. Keep original `fund_quarterly_unverified.parquet` unchanged.")
    report.append("2. Use `financial_statement_official_facts_v7.csv` as a separate, source-provenance-rich table for BID/TCB Q3 2025 facts.")
    report.append("3. Add basis metadata only after validating whether the VCI feed is consolidated for all seven banks; BID and TCB have strong numeric evidence, while ACB/CTG/MBB/VCB/VPB remain untested in this reconciliation.")
    report.append("4. Review the NCI sign convention and loan crosswalk before any feature generation.")
    report.append("5. Expand raw history or retain 2024 comparatives as source-only facts; do not fill missing periods with fabricated values.")
    report.append("6. Verify official publication timestamp and exchange next-session calendar before setting point-in-time `available_date`.")
    (dst / "financial_statement_reconciliation_final_report_v7.md").write_text("\n".join(report)+"\n", encoding="utf-8")

    manifest = {
        "version":"v7", "source_v6_observations":len(rows), "official_fact_sidecar_rows":len(facts),
        "triage_disposition_counts":dict(counts), "raw_source_files_modified":False,
        "raw_parquet_modified":False, "automatic_promotion":False,
        "basis_inference":{"BID":BASIS_EVIDENCE["BID"],"TCB":BASIS_EVIDENCE["TCB"]},
        "notes":[
            "BID/TCB consolidated basis is inferred from exact numeric matches; not stored in raw dataset.",
            "Separate reports are valid official facts but are incompatible with the inferred consolidated raw feed.",
            "NCI sign normalization is diagnostic only.",
            "24 historical rows are outside the 8-quarter raw coverage window.",
            "No Parquet promotion or source-data mutation was performed."
        ],
    }
    (dst / "financial_statement_finalization_manifest_v7.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("===== FINANCIAL STATEMENT FINALIZATION V7 =====")
    print(f"V6 observations: {len(rows)} | Official fact sidecar rows: {len(facts)}")
    print("V7 dispositions:", dict(counts))
    print("Raw Parquet modified: False | Automatic promotion: BLOCKED")
    print(f"Outputs: {dst}")

if __name__ == "__main__":
    main()
