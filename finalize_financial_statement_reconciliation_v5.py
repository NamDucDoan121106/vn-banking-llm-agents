#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V5: official publication-date enrichment + raw-fundamental alignment audit.

SAFE BY DESIGN:
- Reads the V4 reconciliation outputs and raw fundamental Parquet.
- Writes additive CSV/Markdown outputs to a new directory.
- Never edits PDFs, OCR, raw fundamental Parquet, or the V4 results.
- Never promotes/replaces values in the research Parquet automatically.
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

VERSION = "v5"
PERIOD = "2025Q3"

# A semantic crosswalk. Items marked LOW are only candidate mappings and
# must not be treated as validated equivalence.
CROSSWALK = {
    "total_assets": ("balance", "BS_TOTAL_ASSETS", "HIGH", "Total assets"),
    "total_liabilities": ("balance", "BS_TOTAL_LIABILITIES", "HIGH", "Total liabilities"),
    "total_equity": ("balance", "BS_EQUITY", "HIGH", "Equity"),
    "total_liabilities_and_equity": ("balance", "BS_TOTAL_LIABILITIES_AND_EQUITY", "HIGH", "Total liabilities and equity"),
    "net_customer_loans": ("balance", "BS_LOANS_TO_CUSTOMERS", "LOW", "Loans to customers; gross/net classification must be checked against source statement presentation"),
    "net_interest_income": ("income", "IS_NET_INTEREST_INCOME", "HIGH", "Net interest income; Q3 standalone vs 9M YTD remains scope-sensitive"),
    "profit_after_tax": ("income", "IS_NET_PROFIT_AFTER_TAX", "HIGH", "Profit after tax; Q3 standalone vs 9M YTD remains scope-sensitive"),
    "non_controlling_interests": ("income", "IS_MINORITY_INTEREST", "MEDIUM", "NCI sign convention must be preserved exactly"),
    "parent_profit": ("income", "IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY", "HIGH", "Profit attributable to parent shareholders"),
}

# Official IR pages establish day-level publication dates for both report bases.
OFFICIAL_PUBLICATION = {
    "BID": {
        "date": "2025-10-30",
        "url": "https://bidv.com.vn/wps/wcm/connect/145737da-3936-46cf-9f8a-c69230b2b146/20251030%2B-%2BBID%2B-%2BInterim%2BSeparate%2BFinancial%2BStatements%2BQuarter%2BIII%2B2025.pdf?CACHEID=ROOTWORKSPACE-145737da-3936-46cf-9f8a-c69230b2b146-pEUq0zx&MOD=AJPERES",
        "basis_note": "BIDV disclosure notice 9370/BIDV-TK&QHCD states its Q3/2025 separate and consolidated financial statements were published on BIDV website on 30/10/2025. Consolidated PDF copy used for figures is archived by Vietstock, not hosted directly on BIDV in the retrieved copy.",
    },
    "TCB": {
        "date": "2025-10-21",
        "url": "https://techcombank.com/nha-dau-tu/thong-tin-tai-chinh/bao-cao-tai-chinh-vas?quarter=3&year=2025",
        "basis_note": "Techcombank official investor-relations financial statements page lists 9M/2025 financial statements as published on 21/10/2025; this page offers both consolidated and separate signed/searchable reports.",
    },
}


def norm_period(value: Any) -> str:
    s = str(value).upper().strip().replace(" ", "")
    s = s.replace("-", "").replace("_", "")
    m = re.search(r"(20\d{2})Q?([1-4])", s)
    return f"{m.group(1)}Q{m.group(2)}" if m else s


def raw_period_for_scope(scope: str) -> str | None:
    s = str(scope).upper()
    if s.startswith("AS_OF_2025") or s.endswith("2025"):
        return "2025Q3"
    if s.endswith("2024"):
        return "2024Q3"
    return None


def unit_to_vnd_million(value: Any, unit: Any, catalog_unit: Any = None) -> tuple[float | None, str]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "NON_NUMERIC"
    if not np.isfinite(number):
        return None, "NON_FINITE"

    u = str(unit).strip().upper() if unit is not None else ""
    if u in {"", "NAN", "NONE", "UNKNOWN"} and catalog_unit is not None:
        u = str(catalog_unit).strip().upper()
    u = u.replace("Đ", "D").replace("Ồ", "O")
    if "MILLION" in u or "TRIEU" in u:
        return number, "MILLION_VND"
    if "THOUSAND" in u or "NGHIN" in u:
        return number / 1000.0, "THOUSAND_VND_TO_MILLION"
    if "VND" in u or "VN D" in u or "DONG" in u or u in {"VNĐ", "VND"}:
        return number / 1_000_000.0, "VND_TO_MILLION"
    return None, f"UNSUPPORTED_UNIT:{u or 'BLANK'}"


def read_csv_required(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input: {path}")
    df = pd.read_csv(path)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return df


def enrich_publication_dates(observations: pd.DataFrame) -> pd.DataFrame:
    df = observations.copy()
    for col in ["official_publication_url", "official_publication_note", "safe_feature_available_date_candidate"]:
        if col not in df.columns:
            df[col] = ""
    for ticker, meta in OFFICIAL_PUBLICATION.items():
        mask = df["ticker"].astype(str).str.upper().eq(ticker)
        pub_date = pd.Timestamp(meta["date"])
        # Conservative next-weekday candidate because an intraday publication timestamp is unavailable.
        safe_date = (pub_date + pd.offsets.BDay(1)).date().isoformat()
        df.loc[mask, "report_signed_or_disclosure_date"] = meta["date"]
        df.loc[mask, "date_semantics"] = "OFFICIAL_IR_OR_DISCLOSURE_PAGE_PUBLICATION_DATE_DAY_LEVEL"
        df.loc[mask, "available_date_candidate"] = meta["date"]
        df.loc[mask, "available_date_status"] = "OFFICIAL_PUBLICATION_DATE_DAY_LEVEL_CONFIRMED"
        df.loc[mask, "source_date_note"] = meta["basis_note"] + " Intraday timestamp not established; next weekday is provided as a conservative modeling candidate only."
        df.loc[mask, "official_publication_url"] = meta["url"]
        df.loc[mask, "official_publication_note"] = meta["basis_note"]
        df.loc[mask, "safe_feature_available_date_candidate"] = safe_date
    return df


def build_alignment(observations: pd.DataFrame, fund: pd.DataFrame, catalog: pd.DataFrame, tolerance_million: float) -> pd.DataFrame:
    required_fund = {"ticker", "fiscal_period", "statement_type", "item_code", "value"}
    missing = required_fund - set(fund.columns)
    if missing:
        raise ValueError(f"fund_quarterly_unverified.parquet missing columns: {sorted(missing)}")
    f = fund.copy()
    f["ticker_norm"] = f["ticker"].astype(str).str.upper().str.strip()
    f["period_norm"] = f["fiscal_period"].map(norm_period)
    f["item_code_norm"] = f["item_code"].astype(str).str.upper().str.strip()
    f["statement_type_norm"] = f["statement_type"].astype(str).str.lower().str.strip()
    if "unit" not in f.columns:
        f["unit"] = "UNKNOWN"
    if "available_date" not in f.columns:
        f["available_date"] = pd.NaT
    if "announce_date" not in f.columns:
        f["announce_date"] = pd.NaT
    if "availability_status" not in f.columns:
        f["availability_status"] = "MISSING_COLUMN"

    catmap = {}
    if not catalog.empty and {"item_code", "unit"}.issubset(catalog.columns):
        catmap = dict(zip(catalog["item_code"].astype(str).str.upper(), catalog["unit"].astype(str)))

    out: list[dict[str, Any]] = []
    for _, obs in observations.iterrows():
        metric = str(obs.get("metric_code", ""))
        mapping = CROSSWALK.get(metric)
        common = {
            "observation_id": obs.get("observation_id", ""),
            "ticker": obs.get("ticker", ""),
            "period": obs.get("period", ""),
            "report_basis": obs.get("report_basis", ""),
            "metric_code": metric,
            "period_scope": obs.get("period_scope", ""),
            "official_value_vnd_million": obs.get("value", np.nan),
            "official_unit": obs.get("unit", ""),
            "official_source_type": obs.get("source_type", ""),
            "official_source_url": obs.get("source_url", ""),
            "official_printed_page": obs.get("printed_page", ""),
        }
        if mapping is None:
            out.append({**common, "fundamental_item_code": "", "mapping_confidence": "NONE", "mapping_note": "No semantically safe crosswalk in the project's 36-item catalog.", "raw_row_count": 0, "raw_value": np.nan, "raw_unit": "", "raw_value_vnd_million": np.nan, "difference_vnd_million": np.nan, "abs_difference_vnd_million": np.nan, "unit_conversion": "", "alignment_status": "NOT_MAPPED_IN_FUNDAMENTAL_CATALOG", "basis_scope_conclusion": "NOT_EVALUATED", "raw_announce_date": "", "raw_available_date": "", "raw_availability_status": ""})
            continue
        statement_type, item_code, confidence, mapping_note = mapping
        raw_period = raw_period_for_scope(str(obs.get("period_scope", "")))
        candidates = f[(f["ticker_norm"] == str(obs.get("ticker", "")).upper()) & (f["period_norm"] == raw_period) & (f["statement_type_norm"] == statement_type) & (f["item_code_norm"] == item_code)] if raw_period else f.iloc[0:0]
        if candidates.empty:
            out.append({**common, "fundamental_item_code": item_code, "raw_fiscal_period": raw_period or "", "mapping_confidence": confidence, "mapping_note": mapping_note, "raw_row_count": 0, "raw_value": np.nan, "raw_unit": "", "raw_value_vnd_million": np.nan, "difference_vnd_million": np.nan, "abs_difference_vnd_million": np.nan, "unit_conversion": "", "alignment_status": "NO_MATCHING_RAW_FUNDAMENTAL_ROW", "basis_scope_conclusion": "NO_RAW_ROW_TO_INFER_BASIS_OR_SCOPE", "raw_announce_date": "", "raw_available_date": "", "raw_availability_status": ""})
            continue
        for _, raw in candidates.iterrows():
            catalog_unit = catmap.get(item_code)
            raw_million, conversion = unit_to_vnd_million(raw.get("value"), raw.get("unit", "UNKNOWN"), catalog_unit)
            try:
                official = float(obs.get("value"))
            except (TypeError, ValueError):
                official = np.nan
            if raw_million is None or not np.isfinite(official):
                diff = np.nan
                status = "UNIT_OR_VALUE_NOT_COMPARABLE"
            else:
                diff = raw_million - official
                if abs(diff) <= tolerance_million:
                    status = "VALUE_MATCH_CANDIDATE"
                else:
                    status = "VALUE_MISMATCH"
            if confidence == "LOW" and status == "VALUE_MATCH_CANDIDATE":
                status = "VALUE_MATCH_BUT_CROSSWALK_PROVISIONAL"
            out.append({
                **common,
                "fundamental_item_code": item_code,
                "raw_fiscal_period": raw.get("fiscal_period", raw_period),
                "mapping_confidence": confidence,
                "mapping_note": mapping_note,
                "raw_row_count": len(candidates),
                "raw_value": raw.get("value"),
                "raw_unit": raw.get("unit", "UNKNOWN"),
                "raw_value_vnd_million": raw_million,
                "difference_vnd_million": diff,
                "abs_difference_vnd_million": abs(diff) if np.isfinite(diff) else np.nan,
                "unit_conversion": conversion,
                "alignment_status": status,
                "basis_scope_conclusion": "NUMERIC_MATCH_ONLY_BASIS_NOT_STORED_IN_RAW_DATA" if status.startswith("VALUE_MATCH") else "NO_NUMERIC_MATCH",
                "raw_announce_date": raw.get("announce_date", ""),
                "raw_available_date": raw.get("available_date", ""),
                "raw_availability_status": raw.get("availability_status", ""),
            })
    return pd.DataFrame(out)


def build_gate(observations: pd.DataFrame, alignment: pd.DataFrame) -> pd.DataFrame:
    # One gate row per source observation. Even a numeric match does not prove
    # report basis if the original raw table does not record it.
    agg = {}
    if not alignment.empty:
        for obs_id, group in alignment.groupby("observation_id", dropna=False):
            statuses = set(group["alignment_status"].astype(str))
            if any(s == "VALUE_MATCH_CANDIDATE" for s in statuses):
                summary = "RAW_VALUE_MATCH_CANDIDATE"
            elif any(s == "VALUE_MATCH_BUT_CROSSWALK_PROVISIONAL" for s in statuses):
                summary = "RAW_VALUE_MATCH_BUT_MAPPING_PROVISIONAL"
            elif "VALUE_MISMATCH" in statuses:
                summary = "RAW_VALUE_MISMATCH"
            elif "NO_MATCHING_RAW_FUNDAMENTAL_ROW" in statuses:
                summary = "NO_MATCHING_RAW_FUNDAMENTAL_ROW"
            else:
                summary = sorted(statuses)[0] if statuses else "NO_ALIGNMENT_RESULT"
            agg[str(obs_id)] = summary
    rows = []
    for _, obs in observations.iterrows():
        obs_id = str(obs.get("observation_id", ""))
        pub = str(obs.get("available_date_candidate", ""))
        raw_status = agg.get(obs_id, "NOT_EVALUATED")
        rows.append({
            "observation_id": obs_id,
            "ticker": obs.get("ticker", ""),
            "period": obs.get("period", ""),
            "report_basis": obs.get("report_basis", ""),
            "metric_code": obs.get("metric_code", ""),
            "period_scope": obs.get("period_scope", ""),
            "official_source_verified": obs.get("verification_status", "") == "CONFIRMED_FROM_OFFICIAL_BANK_PDF",
            "official_publication_date_day_level": pub,
            "safe_feature_available_date_candidate": obs.get("safe_feature_available_date_candidate", ""),
            "raw_fundamental_alignment": raw_status,
            "raw_dataset_has_report_basis_column": False,
            "automatic_promotion": "BLOCKED",
            "blocking_reason": "Không tự promote: raw fundamental không lưu report_basis; cần xác nhận basis/scope của từng dòng và cập nhật PIT availability theo quy tắc an toàn sau phiên công bố.",
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="V5 official date enrichment and raw fundamental alignment audit")
    ap.add_argument("--reconciliation-dir", default="outputs/quality/reconciliation_v2/final_v4")
    ap.add_argument("--fundamental-parquet", default="data/research/fund_quarterly_unverified.parquet")
    ap.add_argument("--catalog-file", default="outputs/quality/fundamental_item_catalog.csv")
    ap.add_argument("--output-dir", default="outputs/quality/reconciliation_v2/final_v5")
    ap.add_argument("--tolerance-million", type=float, default=0.5)
    args = ap.parse_args()

    recon_dir = Path(args.reconciliation_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = recon_dir / "financial_statement_source_verified_observations_v4.csv"
    obs = read_csv_required(obs_path, {"observation_id", "ticker", "period", "report_basis", "metric_code", "period_scope", "value", "unit", "source_url", "printed_page", "verification_status"})
    obs = enrich_publication_dates(obs)

    parquet_path = Path(args.fundamental_parquet)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Fundamental Parquet not found: {parquet_path}")
    try:
        fund = pd.read_parquet(parquet_path)
    except Exception as exc:
        raise RuntimeError("Không đọc được Parquet. Hãy chạy bằng .venv của project có pandas + pyarrow/fastparquet. Không có dữ liệu nguồn nào bị thay đổi.") from exc

    catalog_path = Path(args.catalog_file)
    catalog = pd.read_csv(catalog_path) if catalog_path.exists() else pd.DataFrame(columns=["item_code", "unit"])
    alignment = build_alignment(obs, fund, catalog, args.tolerance_million)
    gate = build_gate(obs, alignment)

    summary = (alignment.groupby(["ticker", "metric_code", "fundamental_item_code", "mapping_confidence", "alignment_status"], dropna=False)
               .size().reset_index(name="comparison_rows")) if not alignment.empty else pd.DataFrame()

    # Preserve the previous source checks/review decisions and add TCB publication provenance.
    checks_in = recon_dir / "financial_statement_source_verified_checks_v4.csv"
    checks = pd.read_csv(checks_in) if checks_in.exists() else pd.DataFrame()
    if not checks.empty:
        checks["publication_date_candidate"] = checks["ticker"].map({k: v["date"] for k, v in OFFICIAL_PUBLICATION.items()})
        checks["publication_date_source_url"] = checks["ticker"].map({k: v["url"] for k, v in OFFICIAL_PUBLICATION.items()})

    review_in = recon_dir / "financial_statement_review_decisions_v4.csv"
    review = pd.read_csv(review_in) if review_in.exists() else pd.DataFrame()
    summary_in = recon_dir / "financial_statement_reconciliation_final_summary_v4.csv"
    final_summary = pd.read_csv(summary_in) if summary_in.exists() else pd.DataFrame()
    final_checks_in = recon_dir / "financial_statement_reconciliation_final_checks_v4.csv"
    final_checks = pd.read_csv(final_checks_in) if final_checks_in.exists() else pd.DataFrame()
    if not final_checks.empty:
        final_checks["publication_date_candidate"] = final_checks["ticker"].map({k: v["date"] for k, v in OFFICIAL_PUBLICATION.items()})
        final_checks["publication_date_source_url"] = final_checks["ticker"].map({k: v["url"] for k, v in OFFICIAL_PUBLICATION.items()})
    if not final_summary.empty:
        final_summary["official_publication_date_candidate"] = final_summary["ticker"].map({k: v["date"] for k, v in OFFICIAL_PUBLICATION.items()})
        final_summary["safe_feature_available_date_candidate"] = final_summary["ticker"].map({k: (pd.Timestamp(v["date"]) + pd.offsets.BDay(1)).date().isoformat() for k, v in OFFICIAL_PUBLICATION.items()})

    # Output only to a new directory; do not overwrite inputs.
    obs.to_csv(out_dir / "financial_statement_source_verified_observations_v5.csv", index=False, encoding="utf-8-sig")
    alignment.to_csv(out_dir / "financial_statement_fundamental_alignment_v5.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "financial_statement_fundamental_alignment_summary_v5.csv", index=False, encoding="utf-8-sig")
    gate.to_csv(out_dir / "financial_statement_promotion_gate_v5.csv", index=False, encoding="utf-8-sig")
    if not checks.empty:
        checks.to_csv(out_dir / "financial_statement_source_verified_checks_v5.csv", index=False, encoding="utf-8-sig")
    if not review.empty:
        review.to_csv(out_dir / "financial_statement_review_decisions_v5.csv", index=False, encoding="utf-8-sig")
    if not final_summary.empty:
        final_summary.to_csv(out_dir / "financial_statement_reconciliation_final_summary_v5.csv", index=False, encoding="utf-8-sig")
    if not final_checks.empty:
        final_checks.to_csv(out_dir / "financial_statement_reconciliation_final_checks_v5.csv", index=False, encoding="utf-8-sig")

    counts = alignment["alignment_status"].value_counts(dropna=False).to_dict() if not alignment.empty else {}
    raw_status_unverified = int(fund.get("availability_status", pd.Series(dtype=str)).astype(str).str.contains("UNVERIFIED", case=False, na=False).sum()) if "availability_status" in fund.columns else None
    basis_col_present = "report_basis" in fund.columns
    report = [
        "# FINAL V5 - Publication date and raw fundamental alignment audit",
        "",
        f"- Official source observations: **{len(obs)}**",
        f"- Metric candidates source-verified in V4: **{int(final_summary['metric_candidates_source_verified'].sum()) if 'metric_candidates_source_verified' in final_summary.columns else 'see V4 summary'} / {int(final_summary['metric_candidates_in_review_queue'].sum()) if 'metric_candidates_in_review_queue' in final_summary.columns else 'see V4 summary'}**",
        f"- Review queue decisions in V4: **{len(review)}**",
        f"- Source-verified accounting checks in V4: **{len(checks)}**",
        f"- Raw fundamental rows loaded: **{len(fund)}**",
        f"- Alignment comparisons generated: **{len(alignment)}**",
        f"- Raw dataset stores report_basis: **{'Yes' if basis_col_present else 'No'}**",
        f"- Rows marked UNVERIFIED in raw fundamental: **{raw_status_unverified if raw_status_unverified is not None else 'column unavailable'}**",
        "",
        "## Official publication dates established",
        "",
        "| Ticker | Official publication date | Conservative next-weekday candidate |",
        "|---|---:|---:|",
        "| BID | 2025-10-30 | 2025-10-31 |",
        "| TCB | 2025-10-21 | 2025-10-22 |",
        "",
        "The public release date is supported at day-level. Exact intraday release times were not established. The next-weekday candidate is conservative and should be cross-checked against the project's actual exchange trading calendar before model use.",
        "",
        "## Alignment results",
        "",
        "```json",
        json.dumps({str(k): int(v) for k, v in counts.items()}, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Interpretation and promotion decision",
        "",
        "- Numeric match is a diagnostic only; it does not prove separate/consolidated basis if the raw data lacks a basis field.",
        "- The `BS_LOANS_TO_CUSTOMERS` crosswalk is deliberately marked LOW confidence because the catalog label alone does not resolve gross-versus-net presentation.",
        "- Q3 standalone and 9M YTD income values are compared separately; do not conflate them.",
        "- Cash-flow metrics, deposits, gross loans, provisions and pretax profit are not mapped when the project's standardized fundamental catalog lacks a safe matching code.",
        "- All automatic promotion remains **BLOCKED**. This is intentional: no raw Parquet row was updated.",
        "",
        "## Next required project action",
        "",
        "Review `financial_statement_fundamental_alignment_v5.csv` and select a single documented report basis and income scope. Then revise the raw data model to carry `report_basis`, `period_scope`, `available_date` and source provenance before producing a new versioned research Parquet.",
    ]
    (out_dir / "financial_statement_final_report_v5.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "version": VERSION,
        "source_observations": len(obs),
        "v4_review_decision_rows": len(review),
        "v4_source_verified_check_rows": len(checks),
        "v4_metric_candidates_verified": int(final_summary['metric_candidates_source_verified'].sum()) if 'metric_candidates_source_verified' in final_summary.columns else None,
        "v4_metric_candidates_total": int(final_summary['metric_candidates_in_review_queue'].sum()) if 'metric_candidates_in_review_queue' in final_summary.columns else None,
        "fundamental_rows": len(fund),
        "alignment_rows": len(alignment),
        "alignment_status_counts": {str(k): int(v) for k, v in counts.items()},
        "raw_dataset_has_report_basis": basis_col_present,
        "automatic_promotion": False,
        "source_parquet_modified": False,
        "output_dir": str(out_dir),
        "official_publication_dates": {k: v["date"] for k, v in OFFICIAL_PUBLICATION.items()},
    }
    (out_dir / "financial_statement_finalization_manifest_v5.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("===== FINANCIAL STATEMENT FINALIZATION V5 =====")
    print(f"Observations: {len(obs)} | Fundamental rows: {len(fund)} | Alignment rows: {len(alignment)}")
    print("Publication dates: BID 2025-10-30 | TCB 2025-10-21")
    print("Raw basis column:", basis_col_present)
    print("Alignment statuses:", counts)
    print("Automatic Parquet promotion: BLOCKED (no source data modified)")
    print("Outputs:", out_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
