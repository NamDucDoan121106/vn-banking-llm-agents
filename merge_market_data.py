
from pathlib import Path
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

BANK_FILE = DATA / "ohlcv_long.parquet"
VNI_FILE = DATA / "vnindex_clean.parquet"
OUTPUT_FILE = DATA / "market_merged.parquet"

# 1. Đọc dữ liệu
banks = pd.read_parquet(BANK_FILE)
vni = pd.read_parquet(VNI_FILE)

# 2. Chuẩn hóa ngày
for df in [banks, vni]:
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    ).dt.normalize()

    if df["date"].isna().any():
        raise ValueError("Invalid dates detected")

# 3. Kiểm tra khóa dữ liệu
if banks.duplicated(["ticker", "date"]).any():
    raise ValueError("Duplicate bank ticker/date")

if vni.duplicated(["date"]).any():
    raise ValueError("Duplicate VNINDEX dates")

# 4. Kiểm tra lịch giao dịch
bank_dates = set(banks["date"])
vni_dates = set(vni["date"])

missing = sorted(bank_dates - vni_dates)
extra = sorted(vni_dates - bank_dates)

print("\n=== CALENDAR CHECK ===")
print("Bank trading dates:", len(bank_dates))
print("VNINDEX trading dates:", len(vni_dates))
print("Missing VNINDEX dates:", len(missing))
print("Extra VNINDEX dates:", len(extra))

if missing or extra:
    raise ValueError(
        "Trading calendars differ. "
        "Review before merging."
    )

# 5. Chỉ lấy các cột VNINDEX cần thiết
vni_cols = [
    "date",
    "VNI_Open",
    "VNI_High",
    "VNI_Low",
    "VNI_Close",
    "VNI_Volume",
    "VNI_ret",
    "data_source",
]

merged = banks.merge(
    vni[vni_cols],
    on="date",
    how="left",
    validate="many_to_one",
    indicator=True
)

# 6. Kiểm tra sau khi ghép
if len(merged) != len(banks):
    raise ValueError("Row count changed")

if not merged["_merge"].eq("both").all():
    raise ValueError("Unmatched bank rows")

merged = merged.drop(columns=["_merge"])

required_market = [
    "VNI_Open", "VNI_High", "VNI_Low",
    "VNI_Close", "VNI_Volume"
]

if merged[required_market].isna().any().any():
    raise ValueError("Missing merged VNINDEX values")

if merged.duplicated(["ticker", "date"]).any():
    raise ValueError("Duplicate rows after merge")

merged = merged.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

# 7. Báo cáo
summary = merged.groupby("ticker").agg(
    rows=("date", "size"),
    first_date=("date", "min"),
    last_date=("date", "max"),
    missing_vni_close=("VNI_Close", lambda x: x.isna().sum())
).reset_index()

summary.to_csv(
    OUT / "market_merge_summary.csv",
    index=False
)

# 8. Lưu bộ dữ liệu tích hợp
merged.to_parquet(OUTPUT_FILE, index=False)

print("\n=== MARKET MERGE SUMMARY ===")
print(summary.to_string(index=False))
print("\nTotal rows:", len(merged))
print("Columns:", merged.columns.tolist())
print("Missing VNI_ret:", merged["VNI_ret"].isna().sum())
print("Saved to:", OUTPUT_FILE)
