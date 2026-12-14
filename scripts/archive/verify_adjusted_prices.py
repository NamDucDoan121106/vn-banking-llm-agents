
from pathlib import Path
import pandas as pd

PATH = Path("data/research/ohlcv_long.parquet")
OUTPUT = Path("outputs/quality")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PATH)
df["date"] = pd.to_datetime(df["date"])

results = []
large_moves = []

for ticker, group in df.groupby("ticker"):
    group = group.sort_values("date").copy()

    group["return_1d"] = group["Close"].pct_change(
        fill_method=None
    )

    # Kiểm tra biến động lớn để đối chiếu sự kiện quyền.
    suspicious = group[
        group["return_1d"].abs() > 0.10
    ].copy()

    suspicious["ticker"] = ticker
    large_moves.append(suspicious)

    results.append({
        "ticker": ticker,
        "rows": len(group),
        "close_missing": int(group["Close"].isna().sum()),
        "adj_close_missing": int(
            group["Adj Close"].isna().sum()
        ),
        "large_moves_over_10pct": len(suspicious),
        "max_daily_return": group["return_1d"].max(),
        "min_daily_return": group["return_1d"].min()
    })

summary = pd.DataFrame(results)

print("\n=== ADJUSTED PRICE AUDIT ===")
print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT / "adjusted_price_audit.csv",
    index=False
)

if large_moves:
    review = pd.concat(large_moves, ignore_index=True)
    review.to_csv(
        OUTPUT / "large_price_moves.csv",
        index=False
    )
    print("\n=== LARGE PRICE MOVES ===")
    print(
        review[
            ["ticker", "date", "Close", "return_1d"]
        ].to_string(index=False)
    )

print("\nAudit completed.")
print("Price adjustment status: NOT YET VERIFIED")
