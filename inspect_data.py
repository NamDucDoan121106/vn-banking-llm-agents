
from pathlib import Path
import pandas as pd

data_dir = Path("data/processed")

for file in sorted(data_dir.glob("*.parquet")):
    print(f"\n{'=' * 50}")
    print(f"FILE: {file.name}")

    try:
        df = pd.read_parquet(file)
        print(f"Rows: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))
        print("\nMissing values:")
        print(df.isnull().sum().to_string())
    except Exception as e:
        print(f"ERROR: {e}")
