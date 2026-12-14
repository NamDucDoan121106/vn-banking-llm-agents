
from pathlib import Path
import pandas as pd
from vnstock import Market

START = "2020-01-01"
END = "2026-09-30"
OUTPUT = Path("data/research")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Downloading full VNINDEX history from KBS...")

market = Market().index("VNINDEX")

df = market.ohlcv(
    start=START,
    end=END,
    source="kbs",
    limit=3000
)

if df.empty:
    raise RuntimeError("VNINDEX returned no data")

# Chuẩn hóa tên cột
df = df.copy()
df.columns = [str(c).lower() for c in df.columns]

date_col = "time" if "time" in df.columns else "date"

# Đảm bảo sử dụng ngày theo giờ Việt Nam
df["date"] = (
    pd.to_datetime(df[date_col], errors="coerce", utc=True)
    .dt.tz_convert("Asia/Ho_Chi_Minh")
    .dt.tz_localize(None)
    .dt.normalize()
)

cols = ["open", "high", "low", "close", "volume"]

for col in cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df[["date"] + cols].copy()
df = df.sort_values("date")

# Kiểm tra trước khi lưu
required = ["date"] + cols

if df[required].isna().any().any():
    raise ValueError("VNINDEX contains missing core values")

if df["date"].duplicated().any():
    raise ValueError("VNINDEX contains duplicate dates")

invalid = (
    (df["low"] <= 0) |
    (df["high"] < df[["open", "close", "low"]].max(axis=1)) |
    (df["low"] > df[["open", "close"]].min(axis=1)) |
    (df["volume"] < 0)
)

if invalid.any():
    print("\n=== INVALID VNINDEX ROWS ===")

    bad_rows = df.loc[
        invalid,
        ["date", "open", "high", "low", "close", "volume"]
    ].copy()

    bad_rows["invalid_low"] = (
        bad_rows["low"] <= 0
    )

    bad_rows["invalid_high"] = (
        bad_rows["high"] <
        bad_rows[["open", "close", "low"]].max(axis=1)
    )

    bad_rows["invalid_low_range"] = (
        bad_rows["low"] >
        bad_rows[["open", "close"]].min(axis=1)
    )

    bad_rows["invalid_volume"] = (
        bad_rows["volume"] < 0
    )

    print(bad_rows.to_string(index=False))

    # Lưu báo cáo để phục vụ NCKH
    output = Path("outputs/quality")
    output.mkdir(parents=True, exist_ok=True)

    bad_rows.to_csv(
        output / "invalid_vnindex_rows.csv",
        index=False
    )

    raise ValueError(
        f"Found {invalid.sum()} invalid OHLCV rows. "
        "Review before saving."
    )

# Đối chiếu lịch với 7 ngân hàng
bank_path = OUTPUT / "ohlcv_long.parquet"
banks = pd.read_parquet(bank_path)
banks["date"] = pd.to_datetime(banks["date"]).dt.normalize()

bank_dates = set(banks["date"])
vni_dates = set(df["date"])

print("\n=== DATE ALIGNMENT ===")
print("Bank trading dates:", len(bank_dates))
print("VNINDEX dates:", len(vni_dates))
print("Missing in VNINDEX:", len(bank_dates - vni_dates))
print("Extra in VNINDEX:", len(vni_dates - bank_dates))

if bank_dates != vni_dates:
    print("Missing dates:", sorted(bank_dates - vni_dates)[:10])
    print("Extra dates:", sorted(vni_dates - bank_dates)[:10])
    raise ValueError("Trading calendars differ; review before saving")

# Chuẩn hóa schema
df = df.rename(columns={
    "open": "VNI_Open",
    "high": "VNI_High",
    "low": "VNI_Low",
    "close": "VNI_Close",
    "volume": "VNI_Volume"
})

df["VNI_ret"] = df["VNI_Close"].pct_change(
    fill_method=None
)

# Lưu sau khi kiểm định thành công
path = OUTPUT / "vnindex.parquet"

if path.exists():
    backup = OUTPUT / "vnindex_previous.parquet"
    if not backup.exists():
        path.replace(backup)
    else:
        raise FileExistsError(
            "Backup already exists. Review before overwriting."
        )

df.to_parquet(path, index=False)

print("\n=== VNINDEX SUMMARY ===")
print("Rows:", len(df))
print("Start:", df["date"].min())
print("End:", df["date"].max())
print("Missing values:\n", df.isna().sum())
print("First rows:\n", df.head().to_string(index=False))
print("\nSaved to:", path)
