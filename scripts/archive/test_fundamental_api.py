
import pandas as pd
import vnstock

print("=== VNSTOCK FUNDAMENTAL API TEST ===")

print("\nVNStock location:")
print(vnstock.__file__)

# Kiểm tra API đang được code dự án sử dụng
try:
    from vnstock import Fundamental
    print("\nFundamental import: SUCCESS")

    f = Fundamental()
    print("Fundamental initialization: SUCCESS")

    ticker = "VCB"

    methods = {
        "income": "income_statement",
        "balance": "balance_sheet",
        "cash_flow": "cash_flow"
    }

    equity = f.equity(ticker)

    for name, method_name in methods.items():
        print(f"\n=== {name.upper()} ===")

        try:
            method = getattr(equity, method_name)
            df = method(period="quarter")

            print("Type:", type(df))

            if isinstance(df, pd.DataFrame):
                print("Shape:", df.shape)
                print("Columns:", df.columns.tolist())
                print(df.head(3).to_string())
            else:
                print("Returned:", repr(df)[:500])

        except Exception as e:
            print("Method error:", repr(e))

except Exception as e:
    print("\nFundamental API error:", repr(e))
    print("Need to adapt the project to the installed VNStock API.")
