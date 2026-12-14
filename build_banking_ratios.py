
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/research")
QUALITY = Path("outputs/quality")
QUALITY.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fundamental_features_exploratory.parquet"
)

# Sắp xếp đúng thứ tự quý
df["period_key"] = pd.PeriodIndex(
    df["fiscal_period"].str.replace("-", "", regex=False),
    freq="Q"
)

df = df.sort_values(
    ["ticker", "period_key"]
).reset_index(drop=True)

if df.duplicated(["ticker", "fiscal_period"]).any():
    raise ValueError("Duplicate ticker/quarter")

# Kỳ trước của cùng ngân hàng
group = df.groupby("ticker")

df["previous_assets"] = group["total_assets"].shift(1)
df["previous_equity"] = group["equity"].shift(1)
previous_period = group["period_key"].shift(1)

consecutive = (
    previous_period.notna()
    & (
        df["period_key"].astype(int)
        - previous_period.astype(int)
        == 1
    )
)

# Bình quân vốn và tài sản
df["average_assets"] = (
    df["total_assets"] + df["previous_assets"]
) / 2

df["average_equity"] = (
    df["equity"] + df["previous_equity"]
) / 2

# ROE / ROA tạm tính: giả định lợi nhuận riêng quý
valid_profit = np.isfinite(df["net_profit_reported"])

df["roe_annualized_provisional"] = (
    4 * df["net_profit_reported"]
    / df["average_equity"].replace(0, np.nan)
).where(
    consecutive
    & valid_profit
    & (df["average_equity"] > 0)
)

df["roa_annualized_provisional"] = (
    4 * df["net_profit_reported"]
    / df["average_assets"].replace(0, np.nan)
).where(
    consecutive
    & valid_profit
    & (df["average_assets"] > 0)
)

# Gắn trạng thái để không bị dùng nhầm trong backtest
df["income_period_basis"] = "NOT_VERIFIED"
df["availability_status"] = "UNVERIFIED"
df["research_status"] = "EXPLORATORY_ONLY"

output = DATA / "banking_ratios_provisional.parquet"

# Không cần lưu PeriodIndex trong file đầu ra
df = df.drop(columns=["period_key"])
df.to_parquet(output, index=False)

# Xuất bảng phần trăm, dễ kiểm tra
report = df[
    [
        "ticker",
        "fiscal_period",
        "roe_annualized_provisional",
        "roa_annualized_provisional",
    ]
].copy()

report["ROE_pct"] = (
    report["roe_annualized_provisional"] * 100
)

report["ROA_pct"] = (
    report["roa_annualized_provisional"] * 100
)

report = report[
    ["ticker", "fiscal_period", "ROE_pct", "ROA_pct"]
]

report.to_csv(
    QUALITY / "banking_ratios_provisional.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== BANKING RATIOS SUMMARY ===")
print("Banks:", df["ticker"].nunique())
print("Periods:", df["fiscal_period"].nunique())
print("Rows:", len(df))

print("\n=== VCB ROE / ROA PROVISIONAL (%) ===")
print(
    report[report["ticker"] == "VCB"]
    .round(2)
    .to_string(index=False)
)

print("\n=== ALL BANKS LATEST QUARTER (%) ===")
print(
    report[
        report["fiscal_period"] == "2026-Q3"
    ].round(2).to_string(index=False)
)

print("\nMissing ROE:",
      df["roe_annualized_provisional"].isna().sum())
print("Missing ROA:",
      df["roa_annualized_provisional"].isna().sum())
print("Saved:", output)
print("STATUS: EXPLORATORY ONLY")
