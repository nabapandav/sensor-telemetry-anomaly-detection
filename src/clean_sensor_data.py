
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

for col in [
    "timestamp_seconds",
    "vibration_amplitude",
    "sampling_rate_hz",
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["timestamp_seconds"])
df = df.sort_values("timestamp_seconds").reset_index(drop=True)

df["timestamp_gap_seconds"] = df["timestamp_seconds"].diff()
df["timestamp_gap_detected"] = df["timestamp_gap_seconds"] > 1.5

df["vibration_amplitude"] = (
    df["vibration_amplitude"]
    .interpolate(method="linear", limit_area="inside")
)

df = df.dropna(subset=["vibration_amplitude"]).copy()

df["vibration_amplitude_filtered"] = (
    df["vibration_amplitude"]
    .rolling(window=5, center=True, min_periods=1)
    .median()
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("Time-Series Cleaning Report")
print("---------------------------")
print(f"Original rows: {original_rows}")
print(f"Cleaned rows: {len(df)}")
print(
    "Timestamp gaps detected:",
    int(df["timestamp_gap_detected"].sum())
)
print(
    "Missing vibration values remaining:",
    int(df["vibration_amplitude"].isna().sum())
)
print(f"Output saved to: {OUTPUT_FILE}")
