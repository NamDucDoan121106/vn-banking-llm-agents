
from pathlib import Path
import pandas as pd
from vnstock import Market

# === PATHS ===
DATA = Path("data/research")
QUALITY = Path("outputs/quality")
DATA.mkdir(parents=True, exist_ok=True)
QUALITY.mkdir(parents=True, exist_ok=True)

REVIEW_PATH = QUALITY / "vnindex_source_review.csv"

# === 1. DOWNLOAD ORIGINAL KBS DATA ===
print("Downloading VNINDEX from KBS...")

df = Market().index("VNINDEX").ohlcv(
    start="2020-01-01",
    end="2026-09-30",
    source="kbs",
    limit=3000
)

if df.empty:
    raise RuntimeError("KBS returned empty data")

df = df.copy()
df.columns = df.columns.str.lower()

date_col = "time" if "time" in df.columns else "date"

df["date"] = (
    pd.to_datetime(df[date_col], utc=True)
    .dt.tz_convert("Asia/Ho_Chi_Minh")
    .dt.tz_localize(None)
    .dt.normalize()
)

cols = ["open", "high", "low", "close", "volume"]

df = df[["date"] + cols].copy()

for col in cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate VNINDEX dates")

if df[["date"] + cols].isna().any().any():
    raise ValueError("Missing core values in KBS data")

# Preserve original data
raw_path = DATA / "vnindex_kbs_raw.parquet"
df.to_parquet(raw_path, index=False)

# === 2. LOAD VERIFIED VCI COMPARISON ===
review = pd.read_csv(REVIEW_PATH)
review["date"] = pd.to_datetime(review["date"])

bad_dates = pd.to_datetime([
    "2021-02-17",
    "2021-12-10",
    "2023-05-15"
])

vci = review[
    (review["source"].str.upper() == "VCI")
    & (review["date"].isin(bad_dates))
].copy()

if len(vci) != 3 or vci["date"].duplicated().any():
    raise ValueError("Expected 3 unique VCI records")

# Validate VCI OHLC
valid = (
    (vci["low"] > 0)
    & (vci["high"] >= vci[["open", "close", "low"]].max(axis=1))
    & (vci["low"] <= vci[["open", "close"]].min(axis=1))
    & (vci["volume"] >= 0)
)

if not valid.all():
    raise ValueError("VCI comparison contains invalid rows")

# === 3. APPLY CONTROLLED REPLACEMENTS ===
clean = df.copy()
clean["data_source"] = "KBS"

change_log = []

for _, replacement in vci.iterrows():
    date = replacement["date"]
    mask = clean["date"] == date

    if mask.sum() != 1:
        raise ValueError(f"Expected one KBS row for {date}")

    old = clean.loc[mask, cols].iloc[0]

    for col in cols:
        change_log.append({
            "date": date.date().isoformat(),
            "field": col,
            "old_value": old[col],
            "new_value": replacement[col],
            "old_source": "KBS",
            "new_source": "VCI",
            "reason": "KBS_OHLC_INCONSISTENCY"
        })

        clean.loc[mask, col] = replacement[col]

    clean.loc[mask, "data_source"] = "VCI"

# === 4. FINAL VALIDATION ===
invalid = (
    (clean["low"] <= 0)
    | (clean["high"] <
       clean[["open", "close", "low"]].max(axis=1))
    | (clean["low"] >
       clean[["open", "close"]].min(axis=1))
    | (clean["volume"] < 0)
)

if invalid.any():
    raise ValueError(
        f"Still contains {invalid.sum()} invalid rows"
    )

# Confirm market calendar matches bank data
banks = pd.read_parquet(DATA / "ohlcv_long.parquet")
bank_dates = set(pd.to_datetime(banks["date"]).dt.normalize())
vni_dates = set(clean["date"])

if bank_dates != vni_dates:
    print("Missing VNINDEX dates:", sorted(bank_dates - vni_dates))
    print("Extra VNINDEX dates:", sorted(vni_dates - bank_dates))
    raise ValueError("Bank and VNINDEX calendars differ")

# Preserve the original closing-price series
original_close = df.set_index("date")["close"]
clean_close = clean.set_index("date")["close"]

if not original_close.equals(clean_close):
    raise ValueError("Closing prices changed; investigate first")

# === 5. OUTPUT RESEARCH DATA ===
clean = clean.rename(columns={
    "open": "VNI_Open",
    "high": "VNI_High",
    "low": "VNI_Low",
    "close": "VNI_Close",
    "volume": "VNI_Volume"
})

clean["VNI_ret"] = clean["VNI_Close"].pct_change(
    fill_method=None
)

output = DATA / "vnindex_clean.parquet"
clean.to_parquet(output, index=False)

log = pd.DataFrame(change_log)
log.to_csv(
    QUALITY / "vnindex_cleaning_log.csv",
    index=False
)

print("\n=== CLEAN VNINDEX SUMMARY ===")
print("Rows:", len(clean))
print("Start:", clean["date"].min().date())
print("End:", clean["date"].max().date())
print("Invalid OHLC:", int(invalid.sum()))
print("VCI replacement rows:",
      int((clean["data_source"] == "VCI").sum()))
print("KBS original rows retained:",
      int((clean["data_source"] == "KBS").sum()))
print("Missing market dates:", len(bank_dates - vni_dates))
print("Saved:", output)
print("Cleaning log saved.")
