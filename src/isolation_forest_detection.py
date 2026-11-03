
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import IsolationForest

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "outputs" / "cleaned_sensor_readings.csv"
OUTPUT = ROOT / "outputs" / "isolation_forest_results.csv"
PLOT = ROOT / "outputs" / "isolation_forest_anomalies.png"

# Configuration
CONTAMINATION = 0.01
RANDOM_STATE = 42
WINDOW = 101  # Approximately one second at 100 Hz

# Load sensor data
df = pd.read_csv(INPUT)

required_columns = [
    "timestamp_seconds",
    "sensor_id",
    "vibration_amplitude",
    "sampling_rate_hz"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required sensor columns are missing.")

df = df.sort_values(
    ["sensor_id", "timestamp_seconds"]
).reset_index(drop=True)

if df["vibration_amplitude"].isna().any():
    raise ValueError("Missing vibration values. Clean data first.")

if not np.isfinite(df["vibration_amplitude"]).all():
    raise ValueError("Non-finite vibration values detected.")

# Feature engineering separately for each sensor
def create_features(group):
    group = group.copy()
    signal = group["vibration_amplitude"]

    group["absolute_amplitude"] = signal.abs()
    group["amplitude_change"] = signal.diff().fillna(0)

    group["rolling_mean"] = signal.rolling(
        WINDOW, min_periods=20
    ).mean()

    group["rolling_std"] = signal.rolling(
        WINDOW, min_periods=20
    ).std()

    group["rolling_rms"] = np.sqrt(
        signal.pow(2).rolling(
            WINDOW, min_periods=20
        ).mean()
    )

    group["rolling_range"] = (
        signal.rolling(WINDOW, min_periods=20).max()
        - signal.rolling(WINDOW, min_periods=20).min()
    )

    return group

df = pd.concat(
    [
        create_features(group)
        for _, group in df.groupby("sensor_id", sort=False)
    ],
    ignore_index=True
)
FEATURES = [
    "vibration_amplitude",
    "vibration_amplitude_filtered",
    "vibration_amplitude_normalized",
    "absolute_amplitude",
    "amplitude_change",
    "rolling_mean",
    "rolling_std",
    "rolling_rms",
    "rolling_range"
]


# Train an independent model for each sensor
df["anomaly_score"] = np.nan
df["is_anomaly"] = False

for sensor_id in df["sensor_id"].unique():

    mask = df["sensor_id"] == sensor_id
    sensor_features = df.loc[mask, FEATURES]

    valid = sensor_features.notna().all(axis=1)
    X = sensor_features.loc[valid]

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    predictions = model.fit_predict(X)

    scores = -model.decision_function(X)

    df.loc[X.index, "anomaly_score"] = scores
    df.loc[X.index, "is_anomaly"] = predictions == -1

    print(f"\nSensor: {sensor_id}")
    print(f"Valid samples: {len(X)}")
    print(f"Detected anomalies: {(predictions == -1).sum()}")

# Save results
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

# Plot anomaly detection results
plt.figure(figsize=(15, 6))

for sensor_id in df["sensor_id"].unique():

    sensor = df[df["sensor_id"] == sensor_id]

    plt.plot(
        sensor["timestamp_seconds"],
        sensor["vibration_amplitude"],
        linewidth=0.7,
        label=f"{sensor_id} signal"
    )

    anomalies = sensor[sensor["is_anomaly"]]

    plt.scatter(
        anomalies["timestamp_seconds"],
        anomalies["vibration_amplitude"],
        s=12,
        label=f"{sensor_id} anomalies"
    )

plt.title("Isolation Forest - Sensor Anomaly Detection")
plt.xlabel("Time (seconds)")
plt.ylabel("Vibration Amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOT, dpi=150)
plt.close()

print("\n========== DETECTION SUMMARY ==========")
print("Total readings:", len(df))
print("Valid model predictions:", df["anomaly_score"].notna().sum())
print("Total anomalies:", int(df["is_anomaly"].sum()))
print("Results saved:", OUTPUT)
print("Plot saved:", PLOT)
