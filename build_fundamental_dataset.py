
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("data/research")
RAW = ROOT / "fundamental_raw"
OUT = Path("outputs/quality")

OUT.mkdir(parents=True, exist_ok=True)

TICKERS = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]
REPORTS = ["income", "balance", "cash_flow"]

records = []
coverage = []

for ticker in TICKERS:
    for report in REPORTS:
        path = RAW / f"{ticker}_{report}.parquet"

        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")

        df = pd.read_parquet(path)

        required = {"period", "id", "name", "value"}
        if not required.issubset(df.columns):
            raise ValueError(f"Invalid schema: {path}")

        if df.empty:
            raise ValueError(f"Empty report: {path}")

        x = pd.DataFrame({
            "ticker": ticker,
            "fiscal_period": df["period"].astype(str),
            "item_code": df["id"].astype(str),
            "item_name": df["name"].astype(str),
            "value": pd.to_numeric(
                df["value"], errors="coerce"
            ),
            "unit": (
                df["unit"].astype(str)
                if "unit" in df.columns
                else "UNKNOWN"
            ),
            "statement_type": report,
            "source": "VNStock",
        })

        valid = x["value"].notna() & np.isfinite(x["value"])

        coverage.append({
            "ticker": ticker,
            "report": report,
            "raw_rows": len(x),
            "valid_values": int(valid.sum()),
            "missing_values": int((~valid).sum()),
            "period_count": x["fiscal_period"].nunique(),
        })

        records.append(x.loc[valid].copy())

fund = pd.concat(records, ignore_index=True)

# Kiểm tra khóa duy nhất của mỗi khoản mục tài chính
key = [
    "ticker", "fiscal_period",
    "statement_type", "item_code"
]

duplicates = fund.duplicated(key, keep=False)

if duplicates.any():
    fund.loc[duplicates].to_csv(
        OUT / "fundamental_duplicates.csv",
        index=False
    )
    raise ValueError("Duplicate financial item keys found")

# Kiểm tra kỳ báo cáo
periods = sorted(fund["fiscal_period"].unique())
print("\nPERIODS:", periods)

# Kiểm tra các mã có dữ liệu giá trị trùng nhau
# Đây là cảnh báo kiểm tra, không tự kết luận là lỗi.
signatures = []

for (ticker, period, report), g in fund.groupby(
    ["ticker", "fiscal_period", "statement_type"]
):
    values = tuple(
        (str(row["item_code"]), float(row["value"]))
        for _, row in g.sort_values("item_code").iterrows()
    )

    signatures.append({
        "ticker": ticker,
        "period": period,
        "report": report,
        "signature": repr(values),
    })

sig = pd.DataFrame(signatures)
same = sig[
    sig.duplicated(
        ["period", "report", "signature"],
        keep=False
    )
]

if not same.empty:
    same.drop(columns="signature").to_csv(
        OUT / "fundamental_identical_reports.csv",
        index=False
    )
    print("WARNING: Identical reports detected between tickers")

# Chưa xác minh ngày công bố thực tế.
# Tuyệt đối không dùng ngày kết thúc quý
# làm ngày thông tin khả dụng.
fund["announce_date"] = pd.NaT
fund["available_date"] = pd.NaT
fund["availability_status"] = "UNVERIFIED"

fund = fund.sort_values(key).reset_index(drop=True)

coverage_df = pd.DataFrame(coverage)

coverage_df.to_csv(
    OUT / "fundamental_value_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

output = ROOT / "fund_quarterly_unverified.parquet"
fund.to_parquet(output, index=False)

print("\n=== FUNDAMENTAL QUALITY SUMMARY ===")
print(coverage_df.to_string(index=False))

print("\nTotal valid records:", len(fund))
print("Unique periods:", fund["fiscal_period"].nunique())
print("Duplicate keys:", int(duplicates.sum()))
print("Identical report groups:", len(same))
print("Availability status: UNVERIFIED")
print("Saved:", output)
