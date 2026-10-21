
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible simulated sensor readings
rng = np.random.default_rng(42)

n = 10_000
sampling_rate_hz = 100
time_seconds = np.arange(n) / sampling_rate_hz

# Simulated vibration waveform
normal_signal = (
    1.2 * np.sin(2 * np.pi * 5 * time_seconds)
    + 0.25 * np.sin(2 * np.pi * 20 * time_seconds)
    + rng.normal(0, 0.12, n)
)

# Add several simulated anomaly events
signal = normal_signal.copy()

for start in [2000, 5200, 8100]:
    end = min(start + 100, n)
    signal[start:end] += 2.5 * np.sin(
        2 * np.pi * 35 * time_seconds[start:end]
    )

df = pd.DataFrame({
    "timestamp_seconds": time_seconds,
    "sensor_id": "SENSOR_001",
    "vibration_amplitude": signal,
    "sampling_rate_hz": sampling_rate_hz,
})

project_root = Path(__file__).resolve().parent.parent
output_path = project_root / "data" / "sensor_readings.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print(f"Generated {len(df)} sensor readings.")
print(f"Saved to: {output_path}")
print(df.head())
