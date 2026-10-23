
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "sensor_readings.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "cleaned_sensor_readings.csv"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required = [
    "timestamp_seconds",
    "sensor_id",
    "vibration_amplitude",
    "sampling_rate_hz",
]
missing_columns = [col for col in required if col not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

original_rows = len(df)

# Convert numeric fields and replace infinite values.
for col in ["timestamp_seconds", "vibration_amplitude", "sampling_rate_hz"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["timestamp_seconds", "sensor_id"])
df = df.sort_values(["sensor_id", "timestamp_seconds"]).reset_index(drop=True)

# Detect gaps independently for each sensor.
df["timestamp_gap_seconds"] = (
    df.groupby("sensor_id")["timestamp_seconds"].diff()
)
expected_interval = 1 / df["sampling_rate_hz"].replace(0, np.nan)
df["timestamp_gap_detected"] = (
    df["timestamp_gap_seconds"] > expected_interval * 1.5
).fillna(False)

gap_count = int(df["timestamp_gap_detected"].sum())

# Fill internal missing vibration values within each sensor only.
df["vibration_amplitude"] = (
    df.groupby("sensor_id")["vibration_amplitude"]
    .transform(lambda s: s.interpolate(method="linear", limit_area="inside"))
)

# Remove rows still missing vibration at the beginning or end of a sensor series.
remaining_missing_before_drop = int(df["vibration_amplitude"].isna().sum())
df = df.dropna(subset=["vibration_amplitude"]).copy()

# Median filter separately for each sensor to reduce short-lived noise.
df["vibration_amplitude_filtered"] = (
    df.groupby("sensor_id")["vibration_amplitude"]
    .transform(lambda s: s.rolling(window=5, center=True, min_periods=1).median())
)

# Min-max normalization of the filtered amplitude, separately per sensor.
def normalize_series(series):
    minimum = series.min()
    maximum = series.max()
    span = maximum - minimum
    if pd.isna(span) or span == 0:
        return pd.Series(0.0, index=series.index)
    return (series - minimum) / span

df["vibration_amplitude_normalized"] = (
    df.groupby("sensor_id")["vibration_amplitude_filtered"]
    .transform(normalize_series)
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("Time-Series Cleaning Report")
print("---------------------------")
print(f"Original rows: {original_rows}")
print(f"Cleaned rows: {len(df)}")
print(f"Timestamp gaps detected: {gap_count}")
print(f"Missing vibration values interpolated where possible: {remaining_missing_before_drop}")
print(f"Missing vibration values remaining: {int(df['vibration_amplitude'].isna().sum())}")
print(
    "Normalized amplitude range:",
    round(float(df["vibration_amplitude_normalized"].min()), 4),
    "to",
    round(float(df["vibration_amplitude_normalized"].max()), 4),
)
print(f"Output saved to: {OUTPUT_FILE}")
print("\nRows per sensor:")
print(df.groupby("sensor_id").size().to_string())
