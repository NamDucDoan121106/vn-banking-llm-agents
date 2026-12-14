#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8: Hoan thien Fundamental Item Catalog va Mapping.

Bo sung 4 khai niem quan trong cho nganh ngan hang:
1. IS_PROFIT_BEFORE_TAX (Profit Before Tax - PBT)
2. BS_CUSTOMER_DEPOSITS (Customer Deposits / Tien gui cua khach hang)
3. BS_GROSS_LOANS (Gross Customer Loans / Cho vay khach hang truoc du phong)
4. BS_LOAN_LOSS_PROVISION (Loan-loss Provision / Du phong rui ro cho vay khach hang)

Phan biet ro rang giua Gross Loans va Net Loans:
Net Loans = Gross Loans - Loan-loss Provision.
"""
from __future__ import annotations

import csv
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
QUALITY_DIR = ROOT_DIR / "outputs" / "quality"
QUALITY_DIR.mkdir(parents=True, exist_ok=True)

# Catalog 36 item goc (tu fundamental_item_catalog_for_v8.csv)
BASE_CATALOG = [
    ("balance", "BS_BALANCES_WITH_SBV", "Tiền gửi tại Ngân hàng nhà nước Việt Nam", "VNĐ"),
    ("balance", "BS_CASH_AND_PRECIOUS_METALS", "Tiền và các khoản tương đương tiền", "VNĐ"),
    ("balance", "BS_DEBT_PURCHASES", "Hoạt động mua nợ", "VNĐ"),
    ("balance", "BS_DERIVATIVES_AND_OTHER_FINANCIAL_ASSETS", "Các công cụ tài chính phái sinh và các tài sản tài chính khác", "VNĐ"),
    ("balance", "BS_EQUITY", "VỐN CHỦ SỞ HỮU", "VNĐ"),
    ("balance", "BS_FIXED_ASSETS", "Tài sản cố định", "VNĐ"),
    ("balance", "BS_INVESTMENT_PROPERTIES", "Bất động sản đầu tư", "VNĐ"),
    ("balance", "BS_INVESTMENT_SECURITIES", "Chứng khoán đầu tư", "VNĐ"),
    ("balance", "BS_LOANS_TO_CUSTOMERS", "Cho vay khách hàng (Dư nợ ròng / Net loans)", "VNĐ"),
    ("balance", "BS_LONG_TERM_INVESTMENTS", "Góp vốn, đầu tư dài hạn", "VNĐ"),
    ("balance", "BS_MINORITY_INTEREST", "Lợi ích của cổ đông thiểu số", "VNĐ"),
    ("balance", "BS_OTHER_ASSETS", "Tài sản Có khác", "VNĐ"),
    ("balance", "BS_PLACEMENTS_AND_LOANS_TO_CREDIT_INSTITUTIONS", "Tiền gửi tại các TCTD khác và cho vay các TCTD khác", "VNĐ"),
    ("balance", "BS_TOTAL_ASSETS", "TỔNG CỘNG TÀI SẢN", "VNĐ"),
    ("balance", "BS_TOTAL_LIABILITIES", "TỔNG NỢ PHẢI TRẢ", "VNĐ"),
    ("balance", "BS_TOTAL_LIABILITIES_AND_EQUITY", "TỔNG CỘNG NGUỒN VỐN", "VNĐ"),
    ("balance", "BS_TRADING_SECURITIES", "Chứng khoán kinh doanh", "VNĐ"),
    ("balance", "BS_OFF_BALANCE_SHEET_ITEMS", "CÁC CHỈ TIÊU NGOÀI BÁO CÁO TÌNH HÌNH TÀI CHÍNH", "VNĐ"),
    ("cash_flow", "CF_CASH_AND_CASH_EQUIVALENTS_AT_BEGINNING_OF_PERIOD", "TIỀN VÀ TƯƠNG ĐƯƠNG TIỀN ĐẦU KỲ", "VNĐ"),
    ("cash_flow", "CF_CASH_AND_CASH_EQUIVALENTS_AT_END_OF_PERIOD", "TIỀN VÀ TƯƠNG ĐƯƠNG TIỀN CUỐI KỲ", "VNĐ"),
    ("cash_flow", "CF_EFFECT_OF_FOREIGN_EXCHANGE_DIFFERENCES", "Ảnh hưởng của thay đổi tỷ giá hối đoái quy đổi ngoại tệ", "VNĐ"),
    ("cash_flow", "CF_NET_CASH_FLOWS_DURING_THE_PERIOD", "LƯU CHUYỂN TIỀN THUẦN TRONG KỲ", "VNĐ"),
    ("cash_flow", "CF_NET_CASH_FLOWS_FROM_FINANCING_ACTIVITIES", "LƯU CHUYỂN TIỀN THUẦN TỪ HOẠT ĐỘNG TÀI CHÍNH", "VNĐ"),
    ("cash_flow", "CF_NET_CASH_FLOWS_FROM_INVESTING_ACTIVITIES", "LƯU CHUYỂN TIỀN THUẦN TỪ HOẠT ĐỘNG ĐẦU TƯ", "VNĐ"),
    ("cash_flow", "CF_NET_CASH_FLOWS_FROM_OPERATING_ACTIVITIES", "LƯU CHUYỂN TIỀN THUẦN TỪ HOẠT ĐỘNG KINH DOANH", "VNĐ"),
    ("income", "IS_BASIC_EARNINGS_PER_SHARE", "Lãi cơ bản trên cổ phiếu", "VNĐ"),
    ("income", "IS_CORPORATE_INCOME_TAX_EXPENSES", "CHI PHÍ THUẾ THU NHẬP DOANH NGHIỆP", "VNĐ"),
    ("income", "IS_DILUTED_EARNINGS_PER_SHARE", "Lãi suy giảm trên cổ phiếu", "VNĐ"),
    ("income", "IS_MINORITY_INTEREST", "Lợi ích của cổ đông không kiểm soát", "VNĐ"),
    ("income", "IS_NET_FEE_AND_COMMISSION_INCOME", "Lãi thuần từ hoạt động dịch vụ", "VNĐ"),
    ("income", "IS_NET_GAIN_LOSS_FROM_FOREIGN_CURRENCIES_AND_GOLD_TRADING", "Lãi/(lỗ) thuần từ hoạt động kinh doanh ngoại hối và vàng", "VNĐ"),
    ("income", "IS_NET_GAIN_LOSS_FROM_INVESTMENT_SECURITIES", "Lãi thuần từ mua bán chứng khoán đầu tư", "VNĐ"),
    ("income", "IS_NET_GAIN_LOSS_FROM_TRADING_SECURITIES", "Lãi thuần từ mua bán chứng khoán kinh doanh", "VNĐ"),
    ("income", "IS_NET_INTEREST_INCOME", "Thu nhập lãi thuần", "VNĐ"),
    ("income", "IS_NET_OTHER_INCOME", "Lãi thuần từ hoạt động khác", "VNĐ"),
    ("income", "IS_NET_PROFIT_AFTER_TAX", "LỢI NHUẬN SAU THUẾ THU NHẬP DOANH NGHIỆP", "VNĐ"),
    ("income", "IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY", "Lợi nhuận sau thuế của cổ đông công ty mẹ", "VNĐ"),
]

# 4 khai niem mo rong cho V8
V8_EXTENSIONS = [
    {
        "statement_type": "income",
        "item_code": "IS_PROFIT_BEFORE_TAX",
        "item_name": "TỔNG LỢI NHUẬN TRƯỚC THUẾ (PBT)",
        "unit": "VNĐ",
        "concept_category": "PROFITABILITY",
        "is_canonical_extension": True,
        "accounting_relation": "IS_NET_PROFIT_AFTER_TAX + IS_CORPORATE_INCOME_TAX_EXPENSES",
        "official_metric_code": "profit_before_tax",
        "description": "Lợi nhuận trước thuế phản ánh năng lực tạo lợi nhuận hoạt động chưa tính đến nghĩa vụ thuế TNDN.",
    },
    {
        "statement_type": "balance",
        "item_code": "BS_CUSTOMER_DEPOSITS",
        "item_name": "Tiền gửi của khách hàng",
        "unit": "VNĐ",
        "concept_category": "FUNDING_LIABILITY",
        "is_canonical_extension": True,
        "accounting_relation": "Khoản mục II trong Nợ phải trả (Báo cáo CĐKT ngân hàng)",
        "official_metric_code": "customer_deposits",
        "description": "Tiền gửi huy động trực tiếp từ khách hàng cá nhân và doanh nghiệp, phân biệt với vay liên ngân hàng.",
    },
    {
        "statement_type": "balance",
        "item_code": "BS_GROSS_LOANS",
        "item_name": "Cho vay khách hàng gộp (Gross Loans)",
        "unit": "VNĐ",
        "concept_category": "EARNING_ASSETS",
        "is_canonical_extension": True,
        "accounting_relation": "BS_NET_LOANS + BS_LOAN_LOSS_PROVISION",
        "official_metric_code": "gross_customer_loans",
        "description": "Tổng dư nợ cho vay khách hàng trước khi trích lập dự phòng rủi ro tín dụng.",
    },
    {
        "statement_type": "balance",
        "item_code": "BS_LOAN_LOSS_PROVISION",
        "item_name": "Dự phòng rủi ro cho vay khách hàng (Loan-loss Provision)",
        "unit": "VNĐ",
        "concept_category": "CONTRA_ASSET",
        "is_canonical_extension": True,
        "accounting_relation": "BS_GROSS_LOANS - BS_NET_LOANS (Lưu trữ dưới dạng số dư dương quy ước)",
        "official_metric_code": "loan_provision",
        "description": "Khoản dự phòng rủi ro tín dụng (chung và cụ thể) làm giảm giá trị ghi sổ của danh mục cho vay.",
    },
]


def build_catalog_v8():
    catalog_rows = []
    # Nap base
    for stype, code, name, unit in BASE_CATALOG:
        is_net = (code == "BS_LOANS_TO_CUSTOMERS")
        actual_code = "BS_NET_LOANS" if is_net else code
        actual_name = "Cho vay khách hàng thuần (Net customer loans)" if is_net else name
        catalog_rows.append({
            "statement_type": stype,
            "item_code": actual_code,
            "legacy_alias": code if is_net else "",
            "item_name": actual_name,
            "unit": unit,
            "concept_category": "CORE_RAW_ITEM",
            "is_canonical_extension": False,
            "accounting_relation": "Raw line item from financial statement",
            "official_metric_code": "net_customer_loans" if is_net else code.lower(),
            "description": f"Khoản mục gốc {code}"
        })

    # Nap extensions
    for ext in V8_EXTENSIONS:
        ext_row = {
            "statement_type": ext["statement_type"],
            "item_code": ext["item_code"],
            "legacy_alias": "",
            "item_name": ext["item_name"],
            "unit": ext["unit"],
            "concept_category": ext["concept_category"],
            "is_canonical_extension": ext["is_canonical_extension"],
            "accounting_relation": ext["accounting_relation"],
            "official_metric_code": ext["official_metric_code"],
            "description": ext["description"]
        }
        catalog_rows.append(ext_row)

    df_cat = pd.DataFrame(catalog_rows)
    out_csv = QUALITY_DIR / "fundamental_item_catalog_v8.csv"
    df_cat.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"✓ Đã xuất Fundamental Catalog V8: {len(df_cat)} chỉ tiêu tại {out_csv}")

    # Tạo bảng kiểm tra đối chiếu Mapping Audit
    audit_rows = []
    for r in catalog_rows:
        audit_rows.append({
            "item_code": r["item_code"],
            "legacy_alias": r["legacy_alias"],
            "statement_type": r["statement_type"],
            "official_metric_code": r["official_metric_code"],
            "mapping_status": "CANONICAL_CONFIRMED",
            "gross_net_distinction": "GROSS" if "GROSS" in r["item_code"] else ("NET" if "NET" in r["item_code"] or r["legacy_alias"] == "BS_LOANS_TO_CUSTOMERS" else "N/A"),
            "contra_asset_flag": "YES" if r["concept_category"] == "CONTRA_ASSET" else "NO",
            "formula": r["accounting_relation"]
        })
    df_audit = pd.DataFrame(audit_rows)
    out_audit = QUALITY_DIR / "fundamental_mapping_audit_v8.csv"
    df_audit.to_csv(out_audit, index=False, encoding="utf-8-sig")
    print(f"✓ Đã xuất Mapping Audit V8 tại {out_audit}")
    return df_cat


if __name__ == "__main__":
    build_catalog_v8()
