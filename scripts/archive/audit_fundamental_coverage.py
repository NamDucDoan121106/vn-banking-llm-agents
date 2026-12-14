
from pathlib import Path
import pandas as pd
from vnstock import Fundamental

TICKERS = ["VCB", "BID", "CTG", "MBB", "ACB", "TCB", "VPB"]

OUT = Path("data/research/fundamental_raw")
REPORT = Path("outputs/quality")
OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

fund = Fundamental()
results = []

for ticker in TICKERS:
    print(f"\n===== {ticker} =====")
    equity = fund.equity(ticker)

    methods = {
        "income": "income_statement",
        "balance": "balance_sheet",
        "cash_flow": "cash_flow",
    }

    for name, method_name in methods.items():
        try:
            df = getattr(equity, method_name)(
                period="quarter"
            )

            if not isinstance(df, pd.DataFrame):
                raise TypeError("Expected DataFrame")

            required = {"period", "id", "value"}
            if not required.issubset(df.columns):
                raise ValueError(
                    f"Missing columns: {required - set(df.columns)}"
                )

            if not df.empty:
                df.to_parquet(
                    OUT / f"{ticker}_{name}.parquet",
                    index=False
                )

            periods = sorted(
                df["period"].dropna().astype(str).unique()
            )

            results.append({
                "ticker": ticker,
                "report": name,
                "rows": len(df),
                "periods_count": len(periods),
                "first_period": periods[0] if periods else None,
                "last_period": periods[-1] if periods else None,
                "status": "OK" if periods else "EMPTY"
            })

            print(
                f"{name}: {len(df)} rows, "
                f"{len(periods)} periods"
            )

        except Exception as e:
            print(f"{name}: ERROR - {e}")
            results.append({
                "ticker": ticker,
                "report": name,
                "rows": 0,
                "periods_count": 0,
                "first_period": None,
                "last_period": None,
                "status": str(e)[:150]
            })

summary = pd.DataFrame(results)
path = REPORT / "fundamental_coverage_audit.csv"
summary.to_csv(path, index=False, encoding="utf-8-sig")

print("\n=== FUNDAMENTAL COVERAGE AUDIT ===")
print(summary.to_string(index=False))
print("\nSaved:", path)
