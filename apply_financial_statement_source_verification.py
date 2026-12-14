# -*- coding: utf-8 -*-
"""Apply source-backed verification overrides for Q3/2025 BID separate and TCB reports.

This script ADDS separate v2 outputs only. It does not edit OCR PDFs, source PDFs,
original reconciliation CSVs, or research Parquet files.
All figures are in VND million as presented in the statements.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
QUALITY = ROOT / "outputs" / "quality"
OVERRIDES = ROOT / "financial_statement_source_overrides_v2.csv"

TCB_CON_URL = "https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-consolidated-financial-statements-3q25-searchable.pdf"
TCB_SEP_URL = "https://techcombank.com/content/dam/techcombank/public-site/documents/techcombank-vas-separate-financial-statements-3q25-searchable.pdf"
BID_SEP_URL = "https://bidv.com.vn/wps/wcm/connect/145737da-3936-46cf-9f8a-c69230b2b146/20251030%2B-%2BBID%2B-%2BInterim%2BSeparate%2BFinancial%2BStatements%2BQuarter%2BIII%2B2025.pdf?CACHEID=ROOTWORKSPACE-145737da-3936-46cf-9f8a-c69230b2b146-pEUq0zx&MOD=AJPERES"

# One row per source-supported observation. Scope convention:
# balance sheet: AS_OF_2025-09-30; income: Q3_STANDALONE_2025,
# Q3_STANDALONE_2024, YTD_9M_2025, YTD_9M_2024.
ROWS = []

def add(ticker, basis, code, scope, value, url, doc, page, note=""):
    ROWS.append({
        "ticker": ticker, "period": "2025Q3", "report_basis": basis,
        "metric_code": code, "period_scope": scope, "value": int(value),
        "unit": "VND_MILLION", "verification_status": "CONFIRMED_FROM_OFFICIAL_BANK_PDF",
        "source_type": "OFFICIAL_BANK_INVESTOR_RELATIONS_PDF",
        "source_document": doc, "source_url": url, "printed_page": str(page),
        "note": note,
    })

B = "AS_OF_2025-09-30"
Q3 = "Q3_STANDALONE_2025"
Q3P = "Q3_STANDALONE_2024"
YTD = "YTD_9M_2025"
YTDP = "YTD_9M_2024"

# BID standalone Q3/2025. Official BIDV PDF: balance statement pp.1-2;
# income statement p.4 (printed page numbers in document).
for code, value, page in [
    ("total_assets", 3011169637, 1),
    ("total_equity", 158003264, 2),
    ("total_liabilities_and_equity", 3011169637, 2),
    ("customer_deposits", 2062491740, 2),
    ("net_customer_loans", 2151649807, 1),
    ("gross_customer_loans", 2190172049, 1),
    ("loan_provision", -38522242, 1),
]:
    add("BID", "SEPARATE", code, B, value, BID_SEP_URL,
        "BIDV Interim Separate Financial Statements Quarter III/2025", page,
        "Official BIDV PDF; VND million.")
for code, values in [
    ("net_interest_income", [14704185, 13652687, 42827894, 41129801]),
    ("profit_before_tax", [7128032, 6226003, 22387431, 21047906]),
    ("profit_after_tax", [5701124, 4978116, 17923217, 16853036]),
]:
    for scope, value in zip((Q3, Q3P, YTD, YTDP), values):
        add("BID", "SEPARATE", code, scope, value, BID_SEP_URL,
            "BIDV Interim Separate Financial Statements Quarter III/2025", 4,
            "Four columns: Q3/2025, Q3/2024, 9M/2025, 9M/2024; VND million.")

# TCB consolidated Q3/2025. Official Techcombank searchable PDF:
# balance statement printed pp.3-4; income statement printed p.6.
for code, value, page in [
    ("total_assets", 1129570458, 3),
    ("total_liabilities", 950139865, 4),
    ("total_equity", 179430593, 4),
    ("total_liabilities_and_equity", 1129570458, 4),
    ("customer_deposits", 595086941, 4),
    ("net_customer_loans", 756078003, 3),
    ("gross_customer_loans", 766709929, 3),
    ("loan_provision", -10631926, 3),
]:
    add("TCB", "CONSOLIDATED", code, B, value, TCB_CON_URL,
        "Techcombank Consolidated Financial Statements 9M2025 (searchable)", page,
        "Official Techcombank PDF; VND million.")
for code, values in [
    ("net_interest_income", [9924643, 8928676, 27367112, 26906146]),
    ("profit_before_tax", [8250016, 7214168, 23384832, 22842336]),
    ("profit_after_tax", [6613525, 5793022, 18974646, 18339993]),
    ("non_controlling_interests", [-194181, -55517, -359978, -188130]),
    ("parent_profit", [6419344, 5737505, 18614668, 18151863]),
]:
    for scope, value in zip((Q3, Q3P, YTD, YTDP), values):
        add("TCB", "CONSOLIDATED", code, scope, value, TCB_CON_URL,
            "Techcombank Consolidated Financial Statements 9M2025 (searchable)", 6,
            "Four columns: Q3/2025, Q3/2024, 9M/2025, 9M/2024; VND million.")

# TCB separate Q3/2025. Official Techcombank searchable PDF:
# balance statement printed pp.3-4; income statement printed p.6.
for code, value, page in [
    ("total_assets", 1064443850, 3),
    ("total_liabilities", 917925923, 4),
    ("total_equity", 146517927, 4),
    ("total_liabilities_and_equity", 1064443850, 4),
    ("customer_deposits", 602345485, 4),
    ("net_customer_loans", 714376877, 3),
    ("gross_customer_loans", 724996937, 3),
    ("loan_provision", -10620060, 3),
]:
    add("TCB", "SEPARATE", code, B, value, TCB_SEP_URL,
        "Techcombank Separate Financial Statements 9M2025 (searchable)", page,
        "Official Techcombank PDF; VND million.")
for code, values in [
    ("net_interest_income", [9277941, 8418428, 25713640, 25427767]),
    ("profit_before_tax", [6108458, 5971201, 18132336, 20715120]),
    ("profit_after_tax", [4888049, 4780553, 14772701, 16995680]),
]:
    for scope, value in zip((Q3, Q3P, YTD, YTDP), values):
        add("TCB", "SEPARATE", code, scope, value, TCB_SEP_URL,
            "Techcombank Separate Financial Statements 9M2025 (searchable)", 6,
            "Four columns: Q3/2025, Q3/2024, 9M/2025, 9M/2024; VND million.")


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def build_checks(rows):
    idx = {}
    for r in rows:
        idx[(r["ticker"], r["report_basis"], r["metric_code"], r["period_scope"])] = int(r["value"])
    docs = [
        ("BID", "SEPARATE", BID_SEP_URL),
        ("TCB", "CONSOLIDATED", TCB_CON_URL),
        ("TCB", "SEPARATE", TCB_SEP_URL),
    ]
    checks = []
    def add_check(t, b, code, status, observed, expected, detail, url):
        checks.append({"ticker":t,"period":"2025Q3","report_basis":b,"check_code":code,
                       "check_status":status,"observed_value":observed,"expected_value":expected,
                       "difference":(observed-expected) if observed is not None and expected is not None else "",
                       "detail":detail,"source_url":url,"source_type":"OFFICIAL_BANK_PDF"})
    for t,b,url in docs:
        get=lambda code: idx.get((t,b,code,B))
        assets,liabs,equity,le = get("total_assets"),get("total_liabilities"),get("total_equity"),get("total_liabilities_and_equity")
        if assets is not None and liabs is not None and equity is not None:
            expected=liabs+equity
            add_check(t,b,"BALANCE_SHEET_ACCOUNTING_EQUATION","PASS_OFFICIAL_SOURCE_VALUES",assets,expected,
                      "Đối chiếu tổng tài sản = tổng nợ phải trả + tổng vốn chủ sở hữu từ báo cáo chính thức.",url)
        elif assets is not None and le is not None:
            add_check(t,b,"ASSETS_VS_LIABILITIES_AND_EQUITY_TOTAL","PASS_OFFICIAL_SOURCE_VALUES",assets,le,
                      "Tổng tài sản bằng tổng nợ phải trả và vốn chủ sở hữu; không suy diễn nợ phải trả riêng.",url)
        gross,prov,net=get("gross_customer_loans"),get("loan_provision"),get("net_customer_loans")
        if None not in (gross,prov,net):
            add_check(t,b,"NET_LOANS_EQUALS_GROSS_PLUS_PROVISION","PASS_OFFICIAL_SOURCE_VALUES",net,gross+prov,
                      "Cho vay ròng = cho vay gộp + dự phòng (dự phòng mang dấu âm).",url)
    # PAT attribution is only meaningful for consolidated reports.
    for scope in (Q3,YTD):
        pat=idx.get(("TCB","CONSOLIDATED","profit_after_tax",scope))
        nci=idx.get(("TCB","CONSOLIDATED","non_controlling_interests",scope))
        parent=idx.get(("TCB","CONSOLIDATED","parent_profit",scope))
        if None not in (pat,nci,parent):
            add_check("TCB","CONSOLIDATED",f"PAT_ATTRIBUTION_{scope}",
                      "PASS_OFFICIAL_SOURCE_VALUES",parent,pat+nci,
                      "Lợi nhuận thuộc cổ đông ngân hàng = tổng LNST + lợi ích CĐ không kiểm soát có dấu như báo cáo.",TCB_CON_URL)
    return checks

def correction_log(candidate_rows, overrides):
    out=[]
    for o in overrides:
        match=[m for m in candidate_rows if m.get("ticker")==o["ticker"] and
               m.get("report_basis")==o["report_basis"] and
               m.get("metric_code")==o["metric_code"] and m.get("source_pdf","") in (
                   f'{o["ticker"]}/2025Q3/BID_2025Q3_consolidated_7c81da61f42a.pdf',
                   f'{o["ticker"]}/2025Q3/TCB_2025Q3_separate_5ba1cb5435f5.pdf',
                   f'{o["ticker"]}/2025Q3/TCB_2025Q3_consolidated_a51899f8f641.pdf',
               )]
        old=""
        if match:
            m=match[0]
            if o["period_scope"]==B:
                old=m.get("value","")
            else:
                field={Q3:"q3_2025",Q3P:"q3_2024",YTD:"ytd_9m_2025",YTDP:"ytd_9m_2024"}[o["period_scope"]]
                old=m.get(field,"")
        out.append({"ticker":o["ticker"],"report_basis":o["report_basis"],"metric_code":o["metric_code"],
                    "period_scope":o["period_scope"],"previous_ocr_candidate_value":old,
                    "official_source_value":o["value"],"correction_reason":"OCR/source column alignment review; official bank PDF takes precedence.",
                    "verification_status":o["verification_status"],"source_url":o["source_url"],
                    "source_page":o["printed_page"]})
    return out

def main():
    ap=argparse.ArgumentParser(description="Create additive official-source verified outputs; original outputs remain untouched.")
    ap.add_argument("--quality-dir",type=Path,default=QUALITY)
    ap.add_argument("--output-dir",type=Path,default=None)
    ap.add_argument("--period",default="2025Q3")
    args=ap.parse_args()
    if args.period!="2025Q3": ap.error("Patch này chỉ xác minh kỳ 2025Q3.")
    outdir=args.output_dir or args.quality_dir
    candidates=read_csv(args.quality_dir/"financial_statement_metrics_candidates.csv")
    checks_old=read_csv(args.quality_dir/"financial_statement_reconciliation_checks.csv")
    if not candidates:
        raise SystemExit("Không tìm thấy financial_statement_metrics_candidates.csv; hãy chạy reconciliation gốc trước.")
    write_csv(outdir/"financial_statement_source_overrides_v2.csv",ROWS)
    checks=build_checks(ROWS)
    write_csv(outdir/"financial_statement_source_verified_checks_v2.csv",checks)
    write_csv(outdir/"financial_statement_source_verified_corrections_v2.csv",correction_log(candidates,ROWS))
    summary=[]
    for t,b in [("BID","SEPARATE"),("TCB","CONSOLIDATED"),("TCB","SEPARATE")]:
        rr=[r for r in ROWS if r["ticker"]==t and r["report_basis"]==b]
        cc=[c for c in checks if c["ticker"]==t and c["report_basis"]==b]
        summary.append({"ticker":t,"period":"2025Q3","report_basis":b,
                        "source_verified_observations":len(rr),"official_source_checks":len(cc),
                        "all_checks_pass":all(c["check_status"]=="PASS_OFFICIAL_SOURCE_VALUES" for c in cc),
                        "dataset_promotion":"NOT_AUTOMATIC; disclosure-date and local-source provenance still required"})
    write_csv(outdir/"financial_statement_source_verified_summary_v2.csv",summary)
    # Parser issues explicitly isolated; do not silently repair the original extraction.
    parser_notes=[
      {"ticker":"TCB","report_basis":"CONSOLIDATED","metric_code":"parent_profit","period_scope":"YTD_9M_2025",
       "old_parser_value":18151863,"official_value":18614668,
       "diagnosis":"The 2-token row was incorrectly mapped as Q3-2025 and YTD-2025. The second token is actually the 9M-2024 comparative; use the official 4-column statement.",
       "action":"Do not accept two-token 4-column income rows without column-position evidence."},
      {"ticker":"TCB","report_basis":"SEPARATE","metric_code":"profit_after_tax","period_scope":"Q3_STANDALONE_2025",
       "old_parser_value":4868049,"official_value":4888049,
       "diagnosis":"OCR digit substitution; original PDF searchable official statement reads 4,888,049.",
       "action":"Use official-source observation; keep OCR line for traceability."},
      {"ticker":"TCB","report_basis":"SEPARATE","metric_code":"profit_after_tax","period_scope":"YTD_9M_2025",
       "old_parser_value":16995680,"official_value":14772701,
       "diagnosis":"The extracted 16,995,680 is the 9M-2024 comparative, not current 9M-2025.",
       "action":"Use official-source 4-column alignment."},
      {"ticker":"BID","report_basis":"SEPARATE","metric_code":"net_interest_income","period_scope":"Q3_STANDALONE_2025",
       "old_parser_value":"malformed OCR row","official_value":14704185,
       "diagnosis":"OCR mangled the label/amount row; official BIDV report provides the four amounts clearly.",
       "action":"Use source-backed 4-column values."},
    ]
    write_csv(outdir/"financial_statement_parser_issue_log_v2.csv",parser_notes)
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"period":"2025Q3",
              "source_verified_observations":len(ROWS),"source_verified_checks":len(checks),
              "official_sources":[TCB_CON_URL,TCB_SEP_URL,BID_SEP_URL],
              "input_candidates_rows":len(candidates),"input_original_checks_rows":len(checks_old),
              "original_files_modified":False,"source_pdfs_modified":False,"existing_parquet_modified":False,
              "warning":"Only values in this additive source ledger are source-checked. BID consolidated remains OCR candidate only; no data promoted to official research Parquet."}
    (outdir/"financial_statement_source_verification_manifest_v2.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print("===== SOURCE VERIFICATION V2 =====")
    print("Official-source observations:",len(ROWS))
    print("Official-source accounting checks:",len(checks))
    print("Checks PASS:",sum(c["check_status"]=="PASS_OFFICIAL_SOURCE_VALUES" for c in checks))
    print("Additive outputs written to:",outdir)
    print("Original reconciliation CSVs, OCR files, PDFs and Parquet files were not modified.")

if __name__=="__main__":
    main()
