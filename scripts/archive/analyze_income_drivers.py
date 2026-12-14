
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

# Các nguồn thu không chồng lấn theo danh mục API
revenue_codes = {
    "IS_NET_INTEREST_INCOME": "Net interest income",
    "IS_NET_FEE_AND_COMMISSION_INCOME": "Net fee income",
    "IS_NET_GAIN_LOSS_FROM_FOREIGN_CURRENCIES_AND_GOLD_TRADING": "FX & gold",
    "IS_NET_GAIN_LOSS_FROM_INVESTMENT_SECURITIES": "Investment securities",
    "IS_NET_GAIN_LOSS_FROM_TRADING_SECURITIES": "Trading securities",
    "IS_NET_OTHER_INCOME": "Other income",
}

codes = list(revenue_codes) + [
    "IS_NET_PROFIT_AFTER_TAX"
]

vcb = df[
    (df["ticker"] == "VCB")
    & (df["statement_type"] == "income")
    & (df["fiscal_period"].isin(["2026-Q1", "2026-Q2"]))
    & (df["item_code"].isin(codes))
].copy()

pivot = vcb.pivot(
    index="item_code",
    columns="fiscal_period",
    values="value"
).reindex(codes)

if pivot.isna().any().any():
    raise ValueError("Missing required income items")

pivot["change_vnd"] = (
    pivot["2026-Q2"] - pivot["2026-Q1"]
)

pivot["change_pct"] = np.where(
    pivot["2026-Q1"] != 0,
    pivot["change_vnd"]
    / pivot["2026-Q1"].abs() * 100,
    np.nan
)

pivot["description"] = [
    revenue_codes.get(code, "Net profit after tax")
    for code in pivot.index
]

# Đổi sang nghìn tỷ VNĐ để dễ đọc
for col in ["2026-Q1", "2026-Q2", "change_vnd"]:
    pivot[col] = pivot[col] / 1e12

pivot = pivot.rename(columns={
    "2026-Q1": "Q1_trillion_vnd",
    "2026-Q2": "Q2_trillion_vnd",
    "change_vnd": "change_trillion_vnd",
})

print("\n=== VCB 2026 Q1 VS Q2 ===")
print(
    pivot[
        [
            "description",
            "Q1_trillion_vnd",
            "Q2_trillion_vnd",
            "change_trillion_vnd",
            "change_pct",
        ]
    ].round(2).to_string()
)

# Tổng 6 thành phần thu nhập chỉ để phân tích
revenue_q1 = pivot.loc[
    list(revenue_codes), "Q1_trillion_vnd"
].sum()

revenue_q2 = pivot.loc[
    list(revenue_codes), "Q2_trillion_vnd"
].sum()

print("\n=== REVENUE COMPONENT CHECK ===")
print("Q1 component sum:", round(revenue_q1, 3))
print("Q2 component sum:", round(revenue_q2, 3))
print(
    "Revenue component change:",
    round(revenue_q2 - revenue_q1, 3),
    "trillion VND"
)

path = OUT / "VCB_2026Q2_income_drivers.csv"
pivot.reset_index().to_csv(
    path, index=False, encoding="utf-8-sig"
)

print("\nSaved:", path)
print("Component sum is NOT a verified official TOI.")
print("CIR and NIM have NOT been calculated.")
