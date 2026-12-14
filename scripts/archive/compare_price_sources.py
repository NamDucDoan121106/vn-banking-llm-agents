
import pandas as pd
from pathlib import Path
from vnstock import Market

OUTPUT = Path("outputs/quality")
OUTPUT.mkdir(parents=True, exist_ok=True)

TICKERS = ["VCB", "ACB", "MBB"]
START = "2024-01-01"
END = "2024-12-31"

results = []

for ticker in TICKERS:
    print(f"\nChecking {ticker}...")

    sources = {}

    for source in ["kbs", "vci"]:
        try:
            df = Market().equity(ticker).ohlcv(
                start=START,
                end=END,
                source=source
            )

            if df.empty:
                print(f"{source}: No data")
                continue

            date_col = (
                "time" if "time" in df.columns else "date"
            )

            df = df[[date_col, "close"]].copy()
            df["date"] = pd.to_datetime(
                df[date_col]
            ).dt.date
            df = df[["date", "close"]]
            df = df.rename(
                columns={"close": f"close_{source}"}
            )

            sources[source] = df
            print(f"{source}: {len(df)} rows")

        except Exception as e:
            print(f"{source}: ERROR {e}")

    if len(sources) != 2:
        continue

    merged = sources["kbs"].merge(
        sources["vci"], on="date", how="inner"
    )

    merged["ticker"] = ticker
    merged["difference"] = (
        merged["close_kbs"] - merged["close_vci"]
    )

    merged["abs_pct_difference"] = (
        merged["difference"].abs()
        / merged["close_vci"].replace(0, float("nan"))
        * 100
    )

    results.append(merged)

if results:
    comparison = pd.concat(
        results, ignore_index=True
    )

    comparison.to_csv(
        OUTPUT / "price_source_comparison.csv",
        index=False
    )

    summary = comparison.groupby("ticker").agg(
        compared_days=("date", "count"),
        mean_abs_pct_diff=("abs_pct_difference", "mean"),
        max_abs_pct_diff=("abs_pct_difference", "max")
    )

    print("\n=== SOURCE COMPARISON ===")
    print(summary.to_string())
else:
    print("Not enough data to compare sources.")
