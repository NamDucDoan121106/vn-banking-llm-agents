
from vnstock import Market
import pandas as pd

START = "2020-01-01"
END = "2026-09-30"

market = Market().index("VNINDEX")

for source in ["kbs", "vci"]:
    print(f"\n=== SOURCE: {source.upper()} ===")

    try:
        kwargs = {
            "start": START,
            "end": END,
            "source": source
        }

        if source == "kbs":
            kwargs["limit"] = 3000

        df = market.ohlcv(**kwargs)

        if df.empty:
            print("No data returned")
            continue

        date_col = (
            "time" if "time" in df.columns else "date"
        )

        dates = pd.to_datetime(
            df[date_col], errors="coerce", utc=True
        ).dt.tz_convert("Asia/Ho_Chi_Minh").dt.date

        print("Rows:", len(df))
        print("Start:", dates.min())
        print("End:", dates.max())
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))

    except Exception as e:
        print("ERROR:", repr(e))
