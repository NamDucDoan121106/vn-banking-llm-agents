
from pathlib import Path
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

balance = df[
    df["statement_type"] == "balance"
].copy()

# Liệt kê tất cả mã Balance Sheet, không lọc từ khóa
catalog = (
    balance[["item_code", "item_name", "unit"]]
    .drop_duplicates()
    .sort_values("item_code")
)

print("\n=== ALL BALANCE SHEET CODES ===")
print(catalog.to_string(index=False))

print("\n=== COVERAGE BY ITEM ===")
coverage = (
    balance.groupby(["item_code", "item_name"])
    .agg(
        banks=("ticker", "nunique"),
        quarters=("fiscal_period", "nunique"),
        records=("value", "size")
    )
    .reset_index()
)

print(coverage.to_string(index=False))

catalog.to_csv(
    OUT / "balance_sheet_codes.csv",
    index=False,
    encoding="utf-8-sig"
)

coverage.to_csv(
    OUT / "balance_sheet_item_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== SUMMARY ===")
print("Banks:", balance["ticker"].nunique())
print("Balance codes:", catalog["item_code"].nunique())
print("Total records:", len(balance))
print("Saved balance-sheet catalog and coverage.")
