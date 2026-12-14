
from pathlib import Path
import pandas as pd

DATA = Path("data/research")
OUT = Path("outputs/quality")

source = OUT / "financial_disclosure_dates.csv"
target = OUT / "financial_disclosure_details.csv"

if target.exists():
    raise FileExistsError(
        f"{target} already exists. Not overwriting."
    )

df = pd.read_csv(source, dtype=str).fillna("")

required = ["ticker", "fiscal_period", "fiscal_period_end"]
if any(col not in df.columns for col in required):
    raise ValueError("Missing required columns")

if df.duplicated(["ticker", "fiscal_period"]).any():
    raise ValueError("Duplicate ticker/period found")

reports = ["income", "balance", "cash_flow"]

rows = []

for _, row in df.iterrows():
    for report in reports:
        rows.append({
            "ticker": row["ticker"],
            "fiscal_period": row["fiscal_period"],
            "fiscal_period_end": row["fiscal_period_end"],
            "report_type": report,
            "announce_date": "",
            "source_url": "",
            "document_type": "",
            "verification_status": "PENDING",
            "notes": ""
        })

details = pd.DataFrame(rows)

details.to_csv(
    target,
    index=False,
    encoding="utf-8-sig"
)

print("\n=== DISCLOSURE DETAIL SUMMARY ===")
print("Banks:", details["ticker"].nunique())
print("Periods:", details["fiscal_period"].nunique())
print("Report types:", details["report_type"].nunique())
print("Total records:", len(details))
print("Verified:", 0)
print("Saved:", target)
