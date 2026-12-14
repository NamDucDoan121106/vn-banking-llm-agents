
from pathlib import Path
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

path = DATA / "fund_quarterly_unverified.parquet"
df = pd.read_parquet(path)

# Kiểm tra tên và mã khoản mục theo dữ liệu thực tế
catalog = (
    df[["statement_type", "item_code", "item_name", "unit"]]
    .drop_duplicates()
    .sort_values(["statement_type", "item_code"])
)

catalog.to_csv(
    OUT / "fundamental_item_catalog.csv",
    index=False,
    encoding="utf-8-sig"
)

# Tìm các khoản mục quan trọng
patterns = [
    "ASSETS",
    "EQUITY",
    "PROFIT",
    "INCOME",
    "EXPENSE",
    "LOAN",
    "DEPOSIT",
    "PROVISION",
    "CREDIT",
]

mask = catalog["item_code"].str.contains(
    "|".join(patterns),
    case=False,
    na=False
)

important = catalog.loc[mask].copy()

print("\n=== IMPORTANT FINANCIAL ITEMS ===")
print(important.to_string(index=False))

important.to_csv(
    OUT / "important_fundamental_items.csv",
    index=False,
    encoding="utf-8-sig"
)

# Kiểm tra một số giá trị theo từng quý của VCB
vcb = df[
    (df["ticker"] == "VCB")
    & (df["item_code"].isin(important["item_code"]))
].copy()

pivot = vcb.pivot_table(
    index=["item_code", "item_name"],
    columns="fiscal_period",
    values="value",
    aggfunc="first"
)

pivot.to_csv(
    OUT / "VCB_financial_items_by_quarter.csv",
    encoding="utf-8-sig"
)

print("\n=== SUMMARY ===")
print("Unique item codes:", df["item_code"].nunique())
print("Important item codes:", important["item_code"].nunique())
print("Periods:", sorted(df["fiscal_period"].unique()))
print("Saved item catalog and VCB quarterly comparison.")
