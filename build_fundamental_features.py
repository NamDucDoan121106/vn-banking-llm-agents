
from pathlib import Path
import pandas as pd
import numpy as np

DATA = Path("data/research")
QUALITY = Path("outputs/quality")
QUALITY.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(
    DATA / "fund_quarterly_unverified.parquet"
)

# Chuẩn hóa thứ tự các kỳ báo cáo
df["period_key"] = pd.PeriodIndex(
    df["fiscal_period"].str.replace("-", "", regex=False),
    freq="Q"
)

# Kiểm tra các mã đã xác minh
required_codes = [
    "BS_TOTAL_ASSETS",
    "BS_EQUITY",
    "BS_LOANS_TO_CUSTOMERS",
    "IS_NET_PROFIT_AFTER_TAX",
    "IS_NET_INTEREST_INCOME",
]

missing_codes = set(required_codes) - set(df["item_code"])
if missing_codes:
    raise ValueError(f"Missing item codes: {missing_codes}")

# Pivot: mỗi dòng tương ứng một ngân hàng / quý
wide = df.pivot(
    index=["ticker", "fiscal_period", "period_key"],
    columns="item_code",
    values="value"
).reset_index()

wide.columns.name = None

wide = wide.sort_values(
    ["ticker", "period_key"]
).reset_index(drop=True)

# Các khoản mục gốc
wide["total_assets"] = wide["BS_TOTAL_ASSETS"]
wide["equity"] = wide["BS_EQUITY"]
wide["customer_loans"] = wide["BS_LOANS_TO_CUSTOMERS"]
wide["net_profit_reported"] = wide["IS_NET_PROFIT_AFTER_TAX"]
wide["net_interest_income_reported"] = (
    wide["IS_NET_INTEREST_INCOME"]
)

# Chỉ số cấu trúc bảng cân đối kế toán
wide["equity_to_assets"] = (
    wide["equity"] /
    wide["total_assets"].replace(0, np.nan)
)

wide["loans_to_assets"] = (
    wide["customer_loans"] /
    wide["total_assets"].replace(0, np.nan)
)

# Tăng trưởng theo quý, chỉ tính nếu đúng quý liền kề
wide["prev_period"] = wide.groupby("ticker")[
    "period_key"
].shift(1)

consecutive = (
    wide["prev_period"].notna()
    & ((wide["period_key"].astype(int)
        - wide["prev_period"].astype(int)) == 1)
)

for source_col, output_col in [
    ("total_assets", "asset_growth_qoq"),
    ("equity", "equity_growth_qoq"),
    ("customer_loans", "credit_growth_qoq"),
]:
    prev = wide.groupby("ticker")[source_col].shift(1)

    wide[output_col] = (
        (wide[source_col] / prev.replace(0, np.nan)) - 1
    ).where(consecutive & (prev > 0))

# Chưa tính ROE, ROA, NIM vì chưa xác nhận
# số liệu thu nhập theo quý hay lũy kế.

feature_cols = [
    "ticker",
    "fiscal_period",
    "total_assets",
    "equity",
    "customer_loans",
    "net_profit_reported",
    "net_interest_income_reported",
    "equity_to_assets",
    "loans_to_assets",
    "asset_growth_qoq",
    "equity_growth_qoq",
    "credit_growth_qoq",
]

result = wide[feature_cols].copy()

result["availability_status"] = "UNVERIFIED"

output = DATA / "fundamental_features_exploratory.parquet"
result.to_parquet(output, index=False)

# Xuất bảng để kiểm tra số liệu lợi nhuận theo quý
income_check = wide[
    [
        "ticker",
        "fiscal_period",
        "net_profit_reported",
        "net_interest_income_reported",
    ]
].copy()

income_check.to_csv(
    QUALITY / "income_period_check.csv",
    index=False,
    encoding="utf-8-sig"
)

# Xuất danh sách toàn bộ mã chỉ tiêu, không chỉ
# những mã đã tìm bằng bộ lọc từ khóa trước đó.
catalog = df[
    ["statement_type", "item_code", "item_name", "unit"]
].drop_duplicates().sort_values(
    ["statement_type", "item_code"]
)

catalog.to_csv(
    QUALITY / "all_fundamental_codes.csv",
    index=False,
    encoding="utf-8-sig"
)

# Báo cáo tổng hợp
print("\n=== FUNDAMENTAL FEATURES SUMMARY ===")
print("Banks:", result["ticker"].nunique())
print("Periods:", result["fiscal_period"].nunique())
print("Rows:", len(result))
print("Columns:", result.columns.tolist())

print("\n=== CREDIT GROWTH QoQ (%) ===")
growth_table = result.pivot(
    index="fiscal_period",
    columns="ticker",
    values="credit_growth_qoq"
) * 100

print(growth_table.round(2).to_string())

print("\n=== VCB INCOME PERIOD CHECK ===")
print(
    income_check[
        income_check["ticker"] == "VCB"
    ].to_string(index=False)
)

print("\n=== DATA QUALITY ===")
print(
    result.isna().sum().to_string()
)

print("\nSaved:", output)
print("Status: EXPLORATORY / NOT FOR BACKTESTING")
