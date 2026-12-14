
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

income = df[
    df["statement_type"] == "income"
].copy()

# 1. Danh mục toàn bộ mã Income Statement
catalog = (
    income[["item_code", "item_name", "unit"]]
    .drop_duplicates()
    .sort_values("item_code")
)

print("\n=== ALL INCOME STATEMENT CODES ===")
print(catalog.to_string(index=False))

catalog.to_csv(
    OUT / "income_statement_codes.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Toàn bộ khoản mục của VCB trong 2026-Q2
vcb_q2 = income[
    (income["ticker"] == "VCB")
    & (income["fiscal_period"] == "2026-Q2")
].copy()

print("\n=== VCB 2026-Q2 FULL INCOME ===")
print(
    vcb_q2[
        ["item_code", "item_name", "value"]
    ].to_string(index=False)
)

# 3. Lợi nhuận các quý của toàn bộ ngân hàng
profit = income[
    income["item_code"] == "IS_NET_PROFIT_AFTER_TAX"
].copy()

profit["period_key"] = pd.PeriodIndex(
    profit["fiscal_period"].str.replace(
        "-", "", regex=False
    ),
    freq="Q"
)

profit = profit.sort_values(
    ["ticker", "period_key"]
)

profit["previous_profit"] = (
    profit.groupby("ticker")["value"].shift(1)
)

profit["profit_change_qoq"] = (
    profit["value"] /
    profit["previous_profit"].replace(0, np.nan)
    - 1
)

# Cờ rà soát: biến động lợi nhuận trên 50%
# Không đồng nghĩa dữ liệu sai.
profit["review_flag"] = (
    profit["profit_change_qoq"].abs() > 0.50
)

flagged = profit[profit["review_flag"]].copy()

print("\n=== PROFIT CHANGE REVIEW (>50%) ===")

if flagged.empty:
    print("No large QoQ changes detected")
else:
    print(
        flagged[
            [
                "ticker",
                "fiscal_period",
                "value",
                "profit_change_qoq"
            ]
        ].to_string(index=False)
    )

# 4. Lưu báo cáo kiểm tra
profit.drop(columns=["period_key"]).to_csv(
    OUT / "profit_quarterly_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

vcb_q2.to_csv(
    OUT / "VCB_2026Q2_income_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== AUDIT SUMMARY ===")
print("Income item codes:", catalog["item_code"].nunique())
print("Profit observations:", len(profit))
print("Large-change flags:", len(flagged))
print("Saved audit reports.")
