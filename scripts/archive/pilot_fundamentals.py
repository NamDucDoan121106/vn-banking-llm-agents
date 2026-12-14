
from pathlib import Path
import pandas as pd
from vnstock import Fundamental

TICKER = "VCB"
OUTPUT = Path("data/research")
OUTPUT.mkdir(parents=True, exist_ok=True)

fund = Fundamental()
equity = fund.equity(TICKER)

reports = {
    "income": equity.income_statement(period="quarter"),
    "balance": equity.balance_sheet(period="quarter"),
    "cash_flow": equity.cash_flow(period="quarter")
}

all_records = []

for report_type, df in reports.items():
    print(f"\n=== {report_type.upper()} ===")
    print("Rows:", len(df))

    if df.empty:
        continue

    required = ["period", "id", "name", "value"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{report_type}: Missing columns {missing}"
        )

    # Lưu dữ liệu gốc riêng để phục vụ kiểm chứng
    raw_path = OUTPUT / f"{TICKER}_{report_type}_raw.parquet"
    df.to_parquet(raw_path, index=False)

    standardized = pd.DataFrame({
        "ticker": TICKER,
        "fiscal_period": df["period"].astype(str),
        "item_code": df["id"].astype(str),
        "item_name": df["name"].astype(str),
        "value": pd.to_numeric(
            df["value"], errors="coerce"
        ),
        "unit": (
            df["unit"].astype(str)
            if "unit" in df.columns else "UNKNOWN"
        ),
        "statement_type": report_type,
        "source": "VNStock"
    })

    standardized = standardized.dropna(
        subset=["value"]
    )

    all_records.append(standardized)

if not all_records:
    raise RuntimeError("No financial data returned")

combined = pd.concat(
    all_records, ignore_index=True
)

# Ước lượng ngày khả dụng; KHÔNG phải ngày công bố thật.
def assumed_available_date(period_text):
    period = pd.Period(
        str(period_text).replace("-", ""), freq="Q"
    )
    delay = 90 if period.quarter == 4 else 45
    return (
        period.end_time.normalize()
        + pd.Timedelta(days=delay)
    )

combined["available_date_estimated"] = (
    combined["fiscal_period"].map(
        assumed_available_date
    )
)

combined["availability_status"] = (
    "ESTIMATED_NOT_VERIFIED"
)

combined = combined.sort_values(
    ["fiscal_period", "statement_type", "item_code"]
).reset_index(drop=True)

path = OUTPUT / "fundamentals_pilot_VCB.parquet"
combined.to_parquet(path, index=False)

print("\n=== FUNDAMENTAL PILOT SUMMARY ===")
print("Total records:", len(combined))
print("Periods:")
print(
    sorted(combined["fiscal_period"].unique())
)

print("\nRecords by report:")
print(
    combined.groupby("statement_type").size()
)

print("\nSample:")
print(combined.head(5).to_string(index=False))

print("\nSaved to:", path)
print("Availability dates are estimates, not verified.")
