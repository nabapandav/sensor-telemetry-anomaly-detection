
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible simulated sensor data
rng = np.random.default_rng(42)

n = 10_000
sampling_rate_hz = 100
sensor_ids = ["SENSOR_001", "SENSOR_002", "SENSOR_003"]

frames = []

for sensor_id in sensor_ids:
    time_seconds = np.arange(n) / sampling_rate_hz

    # Simulated vibration: normal operating frequencies + noise
    signal = (
        1.2 * np.sin(2 * np.pi * 5 * time_seconds)
        + 0.25 * np.sin(2 * np.pi * 20 * time_seconds)
        + rng.normal(0, 0.12, n)
    )

    # Add three simulated anomaly events with a 35 Hz component
    for start in [2000, 5200, 8100]:
        end = min(start + 100, n)
        signal[start:end] += 2.5 * np.sin(
            2 * np.pi * 35 * time_seconds[start:end]
        )

    df = pd.DataFrame({
        "timestamp_seconds": time_seconds,
        "sensor_id": sensor_id,
        "vibration_amplitude": signal,
        "sampling_rate_hz": sampling_rate_hz,
    })

    frames.append(df)

# Combine all sensors
df = pd.concat(frames, ignore_index=True)

# Introduce controlled missing readings for cleaning tests
missing_indices = rng.choice(df.index, size=30, replace=False)
df.loc[missing_indices, "vibration_amplitude"] = np.nan

# Introduce timestamp dropouts by removing short intervals from SENSOR_002
dropout_mask = (
    (df["sensor_id"] == "SENSOR_002")
    & df["timestamp_seconds"].between(30.00, 30.10, inclusive="both")
)
df = df.loc[~dropout_mask].copy()

# Save generated dataset
project_root = Path(__file__).resolve().parent.parent
output_path = project_root / "data" / "sensor_readings.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"Generated {len(df)} sensor readings across {len(sensor_ids)} sensors.")
print(f"Missing vibration values introduced: {int(df['vibration_amplitude'].isna().sum())}")
print("A short timestamp dropout was introduced for SENSOR_002.")
print(f"Saved to: {output_path}")
print(df.groupby("sensor_id").size().to_string())
