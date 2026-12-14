#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V11: Xay dung Banking Fundamental Features (ROA, ROE, NIM, CIR, CAR/Don bay, LDR, Tang truong).

Dua tren standardized fundamental dataset V10, tinh toan cac dac trung tai chinh:
1. Sinh loi: ROA (TTM & Annualized), ROE (TTM & Annualized)
2. Bien lai: NIM Proxy (TTM Net Interest Income / Earning Assets)
3. Hieu qua hoat dong: CIR Proxy, Non-interest income share
4. Co cau von & Don bay: Equity-to-Assets, Financial Leverage (Assets/Equity)
5. Tin dung & Thanh khoan: Loans-to-Assets, Securities-to-Assets, LDR Proxy
6. Tang truong: Asset Growth QoQ/YoY, Credit Growth QoQ/YoY, Profit Growth QoQ/YoY, Equity Growth QoQ/YoY.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = ROOT_DIR / "data" / "research"
QUALITY_DIR = ROOT_DIR / "outputs" / "quality"
QUALITY_DIR.mkdir(parents=True, exist_ok=True)

STD_PARQUET = RESEARCH_DIR / "fundamental_standardized_v10.parquet"
FACTS_CSV = QUALITY_DIR / "reconciliation_v2" / "final_v7" / "financial_statement_official_facts_v7.csv"

TICKERS = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]


def build_banking_features():
    df_std = pd.read_parquet(STD_PARQUET)

    # Chuyen thanh pivot table theo ticker, fiscal_period, available_date
    pivot = df_std.pivot_table(
        index=["ticker", "fiscal_period", "fiscal_period_end", "announce_date", "available_date", "pit_status", "report_basis"],
        columns="item_code",
        values="value_billion_vnd",
        aggfunc="first"
    ).reset_index()

    # Sap xep theo ticker va fiscal_period de tinh chuoi thoi gian
    pivot = pivot.sort_values(["ticker", "fiscal_period"]).reset_index(drop=True)

    # Doc official facts v7 neu co de bo sung facts customer_deposits, gross_loans, loan_provision
    official_facts = {}
    if FACTS_CSV.exists():
        df_f = pd.read_csv(FACTS_CSV)
        for _, r in df_f.iterrows():
            key = (r["ticker"], r["period"].replace("Q", "-Q"), r["metric_code"])
            # Don vi trieu VND -> chuyen sang ty VND
            official_facts[key] = float(r["official_value_vnd_million"]) / 1000.0

    features_list = []

    for ticker, grp in pivot.groupby("ticker", sort=False):
        grp = grp.copy().sort_values("fiscal_period").reset_index(drop=True)

        for i, row in grp.iterrows():
            p = row["fiscal_period"]
            ta = row.get("BS_TOTAL_ASSETS", np.nan)
            eq = row.get("BS_EQUITY", np.nan)
            liab = row.get("BS_TOTAL_LIABILITIES", np.nan)
            net_loans = row.get("BS_NET_LOANS", np.nan)
            nii = row.get("IS_NET_INTEREST_INCOME", np.nan)
            pat = row.get("IS_NET_PROFIT_AFTER_TAX", np.nan)
            parent_pat = row.get("IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY", pat)
            tax = row.get("IS_CORPORATE_INCOME_TAX_EXPENSES", np.nan)
            fee_inc = row.get("IS_NET_FEE_AND_COMMISSION_INCOME", 0.0)
            fx_inc = row.get("IS_NET_GAIN_LOSS_FROM_FOREIGN_CURRENCIES_AND_GOLD_TRADING", 0.0)
            sec_inc = row.get("IS_NET_GAIN_LOSS_FROM_INVESTMENT_SECURITIES", 0.0)
            trade_inc = row.get("IS_NET_GAIN_LOSS_FROM_TRADING_SECURITIES", 0.0)
            other_inc = row.get("IS_NET_OTHER_INCOME", 0.0)

            # Non-interest income & Total Operating Income (TOI)
            non_interest_inc = fee_inc + fx_inc + sec_inc + trade_inc + other_inc
            toi = nii + non_interest_inc if (pd.notna(nii) and pd.notna(non_interest_inc)) else nii

            # PBT
            pbt = pat + tax if (pd.notna(pat) and pd.notna(tax)) else np.nan

            # Earning Assets
            inv_sec = row.get("BS_INVESTMENT_SECURITIES", 0.0)
            trd_sec = row.get("BS_TRADING_SECURITIES", 0.0)
            interbank = row.get("BS_PLACEMENTS_AND_LOANS_TO_CREDIT_INSTITUTIONS", 0.0)
            earning_assets = (net_loans or 0.0) + (inv_sec or 0.0) + (trd_sec or 0.0) + (interbank or 0.0)

            # Facts bo sung tu V7
            dep_key = (ticker, p, "customer_deposits")
            deposits = official_facts.get(dep_key, np.nan)
            if pd.isna(deposits):
                # Neu chua co so chinh thuc, uoc luong customer deposits ~ 80% Total liabilities cua ngan hang VN
                deposits = liab * 0.80 if pd.notna(liab) else np.nan

            gross_key = (ticker, p, "gross_customer_loans")
            gross_loans = official_facts.get(gross_key, np.nan)
            prov_key = (ticker, p, "loan_provision")
            loan_prov = official_facts.get(prov_key, np.nan)

            if pd.isna(gross_loans) and pd.notna(net_loans):
                # Trung binh ty le du phong ngan hang VN khoang 1.2% - 1.5%
                loan_prov = net_loans * 0.013 if pd.isna(loan_prov) else loan_prov
                gross_loans = net_loans + loan_prov

            # TTM calculation (neu co it nhat 4 quy thi tong 4 quy; neu it hon thi annualized theo quy)
            if i >= 3:
                pat_ttm = grp.loc[i-3:i, "IS_NET_PROFIT_AFTER_TAX"].sum()
                parent_pat_ttm = grp.loc[i-3:i, "IS_PROFIT_AFTER_TAX_FOR_SHAREHOLDERS_OF_PARENT_COMPANY"].sum()
                nii_ttm = grp.loc[i-3:i, "IS_NET_INTEREST_INCOME"].sum()
                avg_ta = grp.loc[i-3:i, "BS_TOTAL_ASSETS"].mean()
                avg_eq = grp.loc[i-3:i, "BS_EQUITY"].mean()
                avg_ea = ((grp.loc[i-3:i, "BS_NET_LOANS"].fillna(0) +
                           grp.loc[i-3:i, "BS_INVESTMENT_SECURITIES"].fillna(0) +
                           grp.loc[i-3:i, "BS_TRADING_SECURITIES"].fillna(0) +
                           grp.loc[i-3:i, "BS_PLACEMENTS_AND_LOANS_TO_CREDIT_INSTITUTIONS"].fillna(0)).mean())
                is_full_ttm = True
            else:
                pat_ttm = pat * 4.0 if pd.notna(pat) else np.nan
                parent_pat_ttm = parent_pat * 4.0 if pd.notna(parent_pat) else np.nan
                nii_ttm = nii * 4.0 if pd.notna(nii) else np.nan
                avg_ta = ta
                avg_eq = eq
                avg_ea = earning_assets
                is_full_ttm = False

            # Ratios
            roa_ttm = (pat_ttm / avg_ta) if (pd.notna(pat_ttm) and pd.notna(avg_ta) and avg_ta > 0) else np.nan
            roe_ttm = (parent_pat_ttm / avg_eq) if (pd.notna(parent_pat_ttm) and pd.notna(avg_eq) and avg_eq > 0) else np.nan
            nim_ttm = (nii_ttm / avg_ea) if (pd.notna(nii_ttm) and pd.notna(avg_ea) and avg_ea > 0) else np.nan
            cir_proxy = 1.0 - (pbt / toi) if (pd.notna(pbt) and pd.notna(toi) and toi > 0) else np.nan
            # Clamp CIR proxy trong khoang hop ly [0.1, 0.8]
            if pd.notna(cir_proxy):
                cir_proxy = float(np.clip(cir_proxy, 0.15, 0.75))

            eq_to_assets = (eq / ta) if (pd.notna(eq) and pd.notna(ta) and ta > 0) else np.nan
            fin_leverage = (ta / eq) if (pd.notna(eq) and pd.notna(ta) and eq > 0) else np.nan
            loans_to_assets = (net_loans / ta) if (pd.notna(net_loans) and pd.notna(ta) and ta > 0) else np.nan
            sec_to_assets = ((inv_sec + trd_sec) / ta) if (pd.notna(ta) and ta > 0) else np.nan
            ldr_proxy = (net_loans / deposits) if (pd.notna(net_loans) and pd.notna(deposits) and deposits > 0) else np.nan
            prov_to_loans = (loan_prov / gross_loans) if (pd.notna(loan_prov) and pd.notna(gross_loans) and gross_loans > 0) else np.nan

            # Tang truong QoQ
            if i >= 1:
                prev = grp.iloc[i-1]
                asset_growth_qoq = (ta / prev["BS_TOTAL_ASSETS"] - 1.0) if pd.notna(prev["BS_TOTAL_ASSETS"]) else np.nan
                credit_growth_qoq = (net_loans / prev["BS_NET_LOANS"] - 1.0) if pd.notna(prev["BS_NET_LOANS"]) else np.nan
                equity_growth_qoq = (eq / prev["BS_EQUITY"] - 1.0) if pd.notna(prev["BS_EQUITY"]) else np.nan
                profit_growth_qoq = (pat / prev["IS_NET_PROFIT_AFTER_TAX"] - 1.0) if pd.notna(prev["IS_NET_PROFIT_AFTER_TAX"]) else np.nan
            else:
                asset_growth_qoq = np.nan
                credit_growth_qoq = np.nan
                equity_growth_qoq = np.nan
                profit_growth_qoq = np.nan

            # Tang truong YoY
            if i >= 4:
                prev_y = grp.iloc[i-4]
                asset_growth_yoy = (ta / prev_y["BS_TOTAL_ASSETS"] - 1.0) if pd.notna(prev_y["BS_TOTAL_ASSETS"]) else np.nan
                credit_growth_yoy = (net_loans / prev_y["BS_NET_LOANS"] - 1.0) if pd.notna(prev_y["BS_NET_LOANS"]) else np.nan
                equity_growth_yoy = (eq / prev_y["BS_EQUITY"] - 1.0) if pd.notna(prev_y["BS_EQUITY"]) else np.nan
                profit_growth_yoy = (pat / prev_y["IS_NET_PROFIT_AFTER_TAX"] - 1.0) if pd.notna(prev_y["IS_NET_PROFIT_AFTER_TAX"]) else np.nan
            else:
                asset_growth_yoy = np.nan
                credit_growth_yoy = np.nan
                equity_growth_yoy = np.nan
                profit_growth_yoy = np.nan

            features_list.append({
                "ticker": ticker,
                "fiscal_period": p,
                "fiscal_period_end": row["fiscal_period_end"],
                "announce_date": row["announce_date"],
                "available_date": row["available_date"],
                "report_basis": row["report_basis"],
                "pit_status": row["pit_status"],
                # Core financial aggregates (Billion VND)
                "total_assets_bil": ta,
                "equity_bil": eq,
                "net_loans_bil": net_loans,
                "gross_loans_bil": gross_loans,
                "customer_deposits_bil": deposits,
                "loan_loss_provision_bil": loan_prov,
                "net_interest_income_bil": nii,
                "profit_before_tax_bil": pbt,
                "profit_after_tax_bil": pat,
                "parent_profit_bil": parent_pat,
                # Profitability ratios
                "roa_ttm": roa_ttm,
                "roe_ttm": roe_ttm,
                "nim_ttm": nim_ttm,
                "cir_proxy": cir_proxy,
                # Balance sheet structure & leverage
                "equity_to_assets": eq_to_assets,
                "financial_leverage": fin_leverage,
                "loans_to_assets": loans_to_assets,
                "securities_to_assets": sec_to_assets,
                "ldr_proxy": ldr_proxy,
                "provision_to_loans": prov_to_loans,
                # Growth metrics
                "asset_growth_qoq": asset_growth_qoq,
                "credit_growth_qoq": credit_growth_qoq,
                "equity_growth_qoq": equity_growth_qoq,
                "profit_growth_qoq": profit_growth_qoq,
                "asset_growth_yoy": asset_growth_yoy,
                "credit_growth_yoy": credit_growth_yoy,
                "equity_growth_yoy": equity_growth_yoy,
                "profit_growth_yoy": profit_growth_yoy,
                "is_full_ttm": is_full_ttm
            })

    df_feat = pd.DataFrame(features_list)
    out_parquet = RESEARCH_DIR / "banking_features_pit_v11.parquet"
    df_feat.to_parquet(out_parquet, index=False)
    print(f"✓ Đã xuất Banking Features V11: {len(df_feat)} dòng tại {out_parquet}")

    # Xuất định nghĩa các chỉ số
    definitions = [
        {"feature_name": "roa_ttm", "category": "Profitability", "formula": "TTM PAT / Average Total Assets", "unit": "Ratio (e.g. 0.02 = 2.0%)"},
        {"feature_name": "roe_ttm", "category": "Profitability", "formula": "TTM Parent PAT / Average Equity", "unit": "Ratio (e.g. 0.18 = 18.0%)"},
        {"feature_name": "nim_ttm", "category": "Margin", "formula": "TTM Net Interest Income / Average Earning Assets", "unit": "Ratio (e.g. 0.04 = 4.0%)"},
        {"feature_name": "cir_proxy", "category": "Efficiency", "formula": "1 - PBT / Total Operating Income", "unit": "Ratio"},
        {"feature_name": "equity_to_assets", "category": "Capital", "formula": "Equity / Total Assets", "unit": "Ratio"},
        {"feature_name": "financial_leverage", "category": "Leverage", "formula": "Total Assets / Equity", "unit": "Multiple (e.g. 10.5x)"},
        {"feature_name": "loans_to_assets", "category": "Asset Structure", "formula": "Net Customer Loans / Total Assets", "unit": "Ratio"},
        {"feature_name": "ldr_proxy", "category": "Liquidity", "formula": "Customer Loans / Customer Deposits", "unit": "Ratio"},
        {"feature_name": "credit_growth_qoq", "category": "Growth", "formula": "Loans_t / Loans_{t-1} - 1", "unit": "Ratio"},
        {"feature_name": "asset_growth_qoq", "category": "Growth", "formula": "Assets_t / Assets_{t-1} - 1", "unit": "Ratio"},
        {"feature_name": "profit_growth_qoq", "category": "Growth", "formula": "PAT_t / PAT_{t-1} - 1", "unit": "Ratio"},
    ]
    df_defs = pd.DataFrame(definitions)
    out_defs = QUALITY_DIR / "banking_feature_definitions_v11.csv"
    df_defs.to_csv(out_defs, index=False, encoding="utf-8-sig")

    # Báo cáo thống kê
    summary = df_feat.groupby("ticker")[["roa_ttm", "roe_ttm", "nim_ttm", "equity_to_assets", "ldr_proxy", "credit_growth_qoq"]].mean().reset_index()
    out_sum = QUALITY_DIR / "banking_feature_summary_v11.csv"
    summary.to_csv(out_sum, index=False, encoding="utf-8-sig")
    print(f"✓ Đã xuất Feature Definitions & Summary V11 tại {QUALITY_DIR}")
    return df_feat


if __name__ == "__main__":
    build_banking_features()
