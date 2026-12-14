
from pathlib import Path
import pandas as pd

from src.data.prices import init_vnstock, fetch_ohlcv

START = "2020-01-01"
END = "2026-09-30"

BANKS = {
    "VCB": "state_owned",
    "BID": "state_owned",
    "CTG": "state_owned",
    "MBB": "private",
    "ACB": "private",
    "TCB": "private",
    "VPB": "private",
}

OUTPUT = Path("data/research")
OUTPUT.mkdir(parents=True, exist_ok=True)

if not init_vnstock():
    raise RuntimeError("VNStock authentication failed")

frames = []

for ticker, group in BANKS.items():
    print(f"\nDownloading {ticker}...")

    try:
        df = fetch_ohlcv(
            symbol=ticker,
            start=START,
            end=END,
            source="kbs",
            fallback_sources=["vci"]
        )

        if df.empty:
            print(f"WARNING: No data for {ticker}")
            continue

        # Normalize lowercase/uppercase column names
        df.columns = [str(c).strip() for c in df.columns]

        for col in ["Open", "High", "Low", "Close", "Volume"]:
            if col not in df.columns:
                if col.lower() in df.columns:
                    df[col] = df[col.lower()]

        required = ["date", "Open", "High", "Low",
                    "Close", "Volume"]

        missing = [c for c in required if c not in df.columns]
        if missing:
            print(f"Missing columns for {ticker}: {missing}")
            continue

        df = df[required].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        for col in required[1:]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["date", "Close"])
        df = df.drop_duplicates(subset=["date"])
        df = df.sort_values("date")

        # Adj Close is not automatically equivalent to Close.
        # Keep missing until an adjusted price source is verified.
        df["Adj Close"] = float("nan")
        df["ticker"] = ticker
        df["group"] = group

        df = df[
            ["date", "ticker", "group", "Open", "High",
             "Low", "Close", "Adj Close", "Volume"]
        ]

        path = OUTPUT / f"{ticker}.parquet"
        df.to_parquet(path, index=False)
        frames.append(df)

        print(
            f"{ticker}: {len(df)} rows | "
            f"{df['date'].min().date()} -> "
            f"{df['date'].max().date()}"
        )

    except Exception as e:
        print(f"ERROR {ticker}: {e}")

if frames:
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["ticker", "date"])

    path = OUTPUT / "ohlcv_long.parquet"
    combined.to_parquet(path, index=False)

    print("\n===== SUMMARY =====")
    print(combined.groupby("ticker").agg(
        rows=("date", "size"),
        start=("date", "min"),
        end=("date", "max")
    ).to_string())

    print(f"\nTotal rows: {len(combined)}")
    print(f"Saved to: {path}")
else:
    print("No data downloaded.")
