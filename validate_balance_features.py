
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

balance = df[df["statement_type"] == "balance"].copy()

codes = {
    "BS_TOTAL_ASSETS": "total_assets",
    "BS_TOTAL_LIABILITIES": "total_liabilities",
    "BS_EQUITY": "equity",
    "BS_TOTAL_LIABILITIES_AND_EQUITY": "total_sources",
    "BS_LOANS_TO_CUSTOMERS": "customer_loans",
    "BS_INVESTMENT_SECURITIES": "investment_securities",
    "BS_TRADING_SECURITIES": "trading_securities",
    "BS_PLACEMENTS_AND_LOANS_TO_CREDIT_INSTITUTIONS":
        "interbank_placements_and_loans",
}

missing = set(codes) - set(balance["item_code"])
if missing:
    raise ValueError(f"Missing codes: {missing}")

# Mỗi ngân hàng/quý là một dòng
wide = balance.pivot(
    index=["ticker", "fiscal_period"],
    columns="item_code",
    values="value"
).reset_index()

wide.columns.name = None
wide = wide.rename(columns=codes)

required = list(codes.values())

if wide[required].isna().any().any():
    raise ValueError("Missing required balance values")

# 1. Kiểm tra phương trình kế toán
wide["balance_difference"] = (
    wide["total_assets"]
    - wide["total_liabilities"]
    - wide["equity"]
)

wide["balance_error_pct"] = (
    wide["balance_difference"].abs()
    / wide["total_assets"].abs().replace(0, np.nan)
    * 100
)

# Kiểm tra nguồn vốn bằng tổng tài sản
wide["sources_difference"] = (
    wide["total_assets"] - wide["total_sources"]
)

wide["sources_error_pct"] = (
    wide["sources_difference"].abs()
    / wide["total_assets"].abs().replace(0, np.nan)
    * 100
)

# Ngưỡng rà soát 0.1%, không phải chuẩn kế toán
THRESHOLD_PCT = 0.1

wide["review_flag"] = (
    (wide["total_assets"] <= 0)
    | (wide["total_liabilities"] < 0)
    | (wide["equity"] <= 0)
    | (wide["balance_error_pct"] > THRESHOLD_PCT)
    | (wide["sources_error_pct"] > THRESHOLD_PCT)
    | wide["balance_error_pct"].isna()
    | wide["sources_error_pct"].isna()
)

# 2. Các chỉ số cơ cấu tài sản
assets = wide["total_assets"].where(
    wide["total_assets"] > 0
)

wide["equity_to_assets"] = wide["equity"] / assets
wide["loans_to_assets"] = wide["customer_loans"] / assets

wide["investment_securities_to_assets"] = (
    wide["investment_securities"] / assets
)

wide["trading_securities_to_assets"] = (
    wide["trading_securities"] / assets
)

wide["interbank_assets_to_total_assets"] = (
    wide["interbank_placements_and_loans"] / assets
)

# Chưa xác minh ngày công bố
wide["availability_status"] = "UNVERIFIED"
wide["research_status"] = "EXPLORATORY_ONLY"

wide = wide.sort_values(
    ["ticker", "fiscal_period"]
).reset_index(drop=True)

output = DATA / "balance_features_exploratory.parquet"

wide.to_parquet(output, index=False)

wide.to_csv(
    OUT / "balance_accounting_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# 3. In kết quả
print("\n=== ACCOUNTING VALIDATION ===")
print("Banks:", wide["ticker"].nunique())
print("Periods:", wide["fiscal_period"].nunique())
print("Rows:", len(wide))
print("Flagged rows:", int(wide["review_flag"].sum()))

print(
    "Max balance error (%):",
    round(wide["balance_error_pct"].max(), 6)
)
print(
    "Max sources error (%):",
    round(wide["sources_error_pct"].max(), 6)
)

if wide["review_flag"].any():
    print("\n=== ROWS TO REVIEW ===")
    print(
        wide.loc[
            wide["review_flag"],
            [
                "ticker",
                "fiscal_period",
                "balance_error_pct",
                "sources_error_pct"
            ]
        ].to_string(index=False)
    )

print("\n=== LATEST BALANCE FEATURES 2026-Q3 (%) ===")

latest = wide[
    wide["fiscal_period"] == "2026-Q3"
].copy()

ratio_cols = [
    "equity_to_assets",
    "loans_to_assets",
    "investment_securities_to_assets",
    "trading_securities_to_assets",
    "interbank_assets_to_total_assets",
]

latest[ratio_cols] = latest[ratio_cols] * 100

print(
    latest[["ticker"] + ratio_cols]
    .round(2).to_string(index=False)
)

print("\nSaved:", output)
print("STATUS: EXPLORATORY ONLY")
