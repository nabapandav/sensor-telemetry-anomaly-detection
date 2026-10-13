
from pathlib import Path

import pandas as pd

# Locate the project and input data.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Find the first CSV file in the data folder.
csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}. "
        "Check where your simulated sensor data is stored."
    )

df = pd.read_csv(csv_files[0])

# Generate a data-quality report.
report = pd.DataFrame({
    "column": df.columns,
    "missing_values": df.isna().sum().values,
    "unique_values": df.nunique(dropna=True).values,
    "data_type": df.dtypes.astype(str).values,
})

duplicate_rows = int(df.duplicated().sum())

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
report_path = OUTPUT_DIR / "data_quality_report.csv"
report.to_csv(report_path, index=False)

print("Sensor Data Quality Analysis")
print("-" * 35)
print(f"Input file: {csv_files[0].name}")
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Duplicate rows: {duplicate_rows}")
print(f"Missing values: {int(df.isna().sum().sum())}")
print(f"Report saved to: {report_path}")
print("\nColumn-level report:")
print(report.to_string(index=False))
