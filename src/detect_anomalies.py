
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "sensor_readings.csv"
OUTPUT = ROOT / "outputs" / "detected_anomalies.csv"
PLOT = ROOT / "outputs" / "anomaly_detection.png"

# Load sensor readings
df = pd.read_csv(INPUT)
signal = df["vibration_amplitude"]

# Robust rolling baseline
window = 201
rolling_median = signal.rolling(
    window=window, center=True, min_periods=50
).median()

absolute_deviation = (signal - rolling_median).abs()
rolling_mad = absolute_deviation.rolling(
    window=window, center=True, min_periods=50
).median()

# MAD estimates the typical local variation robustly
robust_sigma = 1.4826 * rolling_mad
threshold = 4.5 * robust_sigma

df["baseline"] = rolling_median
df["anomaly_score"] = absolute_deviation / robust_sigma.clip(lower=0.05)
df["is_anomaly"] = absolute_deviation > threshold

# Save every reading with its detection result
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

# Plot the waveform and flagged readings
plt.figure(figsize=(14, 6))
plt.plot(
    df["timestamp_seconds"],
    signal,
    linewidth=0.7,
    label="Sensor signal"
)

flagged = df["is_anomaly"]
plt.scatter(
    df.loc[flagged, "timestamp_seconds"],
    signal[flagged],
    s=12,
    label="Flagged anomalies"
)

plt.title("Sensor Waveform — Anomaly Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("Vibration amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOT, dpi=150)
plt.show()

print(f"Total readings: {len(df)}")
print(f"Flagged readings: {int(flagged.sum())}")
print(f"Flagged percentage: {flagged.mean() * 100:.2f}%")
print(f"Results saved to: {OUTPUT}")
print(f"Plot saved to: {PLOT}")
