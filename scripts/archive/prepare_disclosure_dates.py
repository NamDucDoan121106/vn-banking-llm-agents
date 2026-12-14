
from pathlib import Path
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

# Mỗi ngân hàng và quý có một bản ghi
periods = (
    df[["ticker", "fiscal_period"]]
    .drop_duplicates()
    .sort_values(["ticker", "fiscal_period"])
    .reset_index(drop=True)
)

# Chuẩn hóa ngày kết thúc kỳ tài chính
q = pd.PeriodIndex(
    periods["fiscal_period"].str.replace(
        "-", "", regex=False
    ),
    freq="Q"
)

periods["fiscal_period_end"] = [
    p.end_time.normalize().date().isoformat()
    for p in q
]

# Các ô này phải được xác minh từ nguồn công bố
periods["announce_date"] = ""
periods["source_url"] = ""
periods["document_type"] = ""
periods["verification_status"] = "PENDING"

# Không tự động dùng ngày kết thúc quý
# hay một ngày ước lượng làm ngày công bố.
output = OUT / "financial_disclosure_dates.csv"

if output.exists():
    raise FileExistsError(
        f"{output} already exists. "
        "Not overwriting your verification work."
    )

periods.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n=== DISCLOSURE DATE PREPARATION ===")
print("Banks:", periods["ticker"].nunique())
print("Periods:", periods["fiscal_period"].nunique())
print("Rows:", len(periods))
print("Verified dates: 0")
print("Saved:", output)
print("\nSample:")
print(periods.head(5).to_string(index=False))
