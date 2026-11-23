
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "outputs" / "frequency_features.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_FILE = OUTPUT_DIR / "autoencoder_results.csv"
PLOT_FILE = OUTPUT_DIR / "autoencoder_anomalies.png"
REPORT_FILE = OUTPUT_DIR / "autoencoder_report.txt"

FEATURES = [
    "peak_amplitude",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_energy",
    "spectral_entropy",
    "rms_amplitude",
    "crest_factor",
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    if not set(FEATURES).issubset(df.columns):
        raise ValueError("Required features are missing.")

    X = df[FEATURES].copy()

    if X.isnull().any().any():
        raise ValueError("Missing values found in features.")

    # Standardize numerical features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Lightweight reconstruction model.
    model = MLPRegressor(
        hidden_layer_sizes=(4, 2, 4),
        activation="relu",
        solver="lbfgs",
        alpha=0.01,
        max_iter=2000,
        random_state=42
    )

    model.fit(X_scaled, X_scaled)

    # Reconstruct original input features.
    reconstructed = model.predict(X_scaled)

    # Calculate reconstruction error.
    reconstruction_error = np.mean(
        np.square(X_scaled - reconstructed),
        axis=1
    )

    df["reconstruction_error"] = reconstruction_error

    # Exploratory 95th percentile threshold.
    threshold = float(np.percentile(reconstruction_error, 95))

    df["anomaly_threshold"] = threshold

    df["anomaly_status"] = np.where(
        reconstruction_error > threshold,
        "Anomaly",
        "Normal"
    )

    # Save results.
    df.to_csv(OUTPUT_FILE, index=False)

    anomaly_count = int(
        (df["anomaly_status"] == "Anomaly").sum()
    )

    normal_count = len(df) - anomaly_count

    sensor_summary = (
        df.groupby("sensor_id")["anomaly_status"]
        .value_counts()
        .unstack(fill_value=0)
    )

    # Generate report.
    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        file.write("AUTOENCODER ANOMALY DETECTION REPORT\n")
        file.write("=" * 45 + "\n")

        file.write(f"Total windows: {len(df)}\n")
        file.write(f"Features used: {len(FEATURES)}\n")
        file.write(f"Anomaly threshold: {threshold:.6f}\n")
        file.write(f"Normal windows: {normal_count}\n")
        file.write(f"Anomaly windows: {anomaly_count}\n")

        file.write("\nFeatures used:\n")
        file.write("\n".join(FEATURES))

        file.write("\n\nSensor-wise results:\n")
        file.write(sensor_summary.to_string())

        file.write(
            "\n\nNote: This is an exploratory "
            "reconstruction-based anomaly detector. "
            "Detections are not confirmed physical faults."
        )

    # Plot reconstruction errors.
    plt.figure(figsize=(12, 6))

    for sensor_id, group in df.groupby("sensor_id"):

        plt.scatter(
            group["window_id"],
            group["reconstruction_error"],
            label=sensor_id,
            alpha=0.75
        )

    plt.axhline(
        threshold,
        linestyle="--",
        label="95th percentile threshold"
    )

    plt.xlabel("Window ID")
    plt.ylabel("Reconstruction Error")

    plt.title("Autoencoder Sensor Anomaly Detection")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()

    print("\nAUTOENCODER DETECTION COMPLETED")
    print(f"Total windows: {len(df)}")
    print(f"Normal windows: {normal_count}")
    print(f"Anomaly windows: {anomaly_count}")
    print(f"Threshold: {threshold:.6f}")

    print("\nSensor-wise results:")
    print(sensor_summary)

    print(f"\nCSV saved: {OUTPUT_FILE}")
    print(f"Plot saved: {PLOT_FILE}")
    print(f"Report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
