
from pathlib import Path
import pandas as pd

ROOT = Path("data/research")
RAW = ROOT / "fundamental_raw"
OUT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)

TICKERS = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]
REPORTS = ["income", "balance", "cash_flow"]

missing_records = []

for ticker in TICKERS:
    for report in REPORTS:
        path = RAW / f"{ticker}_{report}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path).copy()
        df["numeric_value"] = pd.to_numeric(
            df["value"], errors="coerce"
        )

        missing = df[
            df["numeric_value"].isna()
        ].copy()

        for _, row in missing.iterrows():
            missing_records.append({
                "ticker": ticker,
                "report": report,
                "period": row["period"],
                "item_code": row["id"],
                "item_name": row["name"],
                "original_value": str(row["value"])
            })

result = pd.DataFrame(
    missing_records,
    columns=[
        "ticker", "report", "period",
        "item_code", "item_name", "original_value"
    ]
)

print("\n=== MISSING FUNDAMENTAL ITEMS ===")
print("Total missing:", len(result))

if not result.empty:
    summary = (
        result.groupby(
            ["report", "item_code", "item_name"]
        )
        .agg(
            missing_count=("ticker", "size"),
            affected_banks=("ticker", "nunique"),
            affected_periods=("period", "nunique")
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    result.to_csv(
        OUT / "missing_fundamental_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUT / "missing_fundamental_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\nAudit completed.")
