
from pathlib import Path
from vnstock import Market
import pandas as pd

OUTPUT = Path("outputs/quality")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Ba ngày KBS có dữ liệu OHLC không hợp lệ
DATES = [
    "2021-02-17",
    "2021-12-10",
    "2023-05-15",
]

# Chia thành từng khoảng ngắn để tránh giới hạn
# 1000 bản ghi khi truy xuất VCI.
WINDOWS = [
    ("2021-02-15", "2021-02-20"),
    ("2021-12-08", "2021-12-14"),
    ("2023-05-12", "2023-05-18"),
]

market = Market().index("VNINDEX")
results = []

for start, end in WINDOWS:
    print(f"\nChecking {start} -> {end}")

    for source in ["kbs", "vci"]:
        try:
            params = {
                "start": start,
                "end": end,
                "source": source,
            }

            if source == "kbs":
                params["limit"] = 100

            df = market.ohlcv(**params)

            if df.empty:
                print(f"{source}: empty")
                continue

            df = df.copy()

            date_col = (
                "time" if "time" in df.columns
                else "date"
            )

            dates = pd.to_datetime(
                df[date_col], errors="coerce",
                utc=True
            )

            df["date"] = (
                dates.dt.tz_convert("Asia/Ho_Chi_Minh")
                .dt.strftime("%Y-%m-%d")
            )

            matched = df[df["date"].isin(DATES)]

            for _, row in matched.iterrows():
                results.append({
                    "date": row["date"],
                    "source": source.upper(),
                    "open": row["open"],
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "volume": row["volume"],
                })

        except Exception as e:
            print(f"{source} ERROR: {e}")

if not results:
    raise RuntimeError("No comparison data returned")

result = pd.DataFrame(results)
result = result.drop_duplicates(["date", "source"])
result = result.sort_values(["date", "source"])

result["valid_ohlc"] = (
    (result["low"] > 0)
    & (result["high"] >= result[
        ["open", "close", "low"]
    ].max(axis=1))
    & (result["low"] <= result[
        ["open", "close"]
    ].min(axis=1))
    & (result["volume"] >= 0)
)

print("\n=== VNINDEX SOURCE COMPARISON ===")
print(result.to_string(index=False))

path = OUTPUT / "vnindex_source_review.csv"
result.to_csv(path, index=False)

print("\nSaved:", path)
print("No original data was modified.")
