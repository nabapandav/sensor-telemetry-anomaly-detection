import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "outputs" / "frequency_features.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_FILE = OUTPUT_DIR / "frequency_feature_anomalies.csv"
PLOT_FILE = OUTPUT_DIR / "frequency_feature_anomalies.png"
REPORT_FILE = OUTPUT_DIR / "frequency_feature_anomalies_report.txt"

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
        raise ValueError("Required frequency features are missing.")

    X = df[FEATURES].copy()

    if X.isnull().any().any():
        raise ValueError("Missing values found in model features.")

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42
    )

    predictions = model.fit_predict(X)

    df["anomaly_prediction"] = predictions
    df["anomaly_status"] = df["anomaly_prediction"].map({
        1: "Normal",
        -1: "Anomaly"
    })

    # Higher scores indicate more unusual observations.
    df["anomaly_score"] = -model.decision_function(X)

    df.to_csv(OUTPUT_FILE, index=False)

    anomaly_count = int((predictions == -1).sum())
    normal_count = int((predictions == 1).sum())

    sensor_summary = (
        df.groupby("sensor_id")["anomaly_status"]
        .value_counts()
        .unstack(fill_value=0)
    )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("FREQUENCY FEATURE ISOLATION FOREST REPORT\n")
        file.write("=" * 50 + "\n")
        file.write(f"Total windows: {len(df)}\n")
        file.write(f"Features used: {len(FEATURES)}\n")
        file.write(f"Normal windows: {normal_count}\n")
        file.write(f"Anomaly windows: {anomaly_count}\n\n")
        file.write("Features used:\n")
        file.write("\n".join(FEATURES))
        file.write("\n\nAnomaly summary by sensor:\n")
        file.write(sensor_summary.to_string())

    plt.figure(figsize=(11, 6))

    for sensor_id, group in df.groupby("sensor_id"):
        plt.scatter(
            group["window_id"],
            group["anomaly_score"],
            label=sensor_id,
            alpha=0.75
        )

    plt.xlabel("Window ID")
    plt.ylabel("Anomaly Score")
    plt.title("Isolation Forest on Frequency Features")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=150)
    plt.close()

    print("\nFREQUENCY FEATURE ANOMALY DETECTION COMPLETED")
    print(f"Total windows: {len(df)}")
    print(f"Normal windows: {normal_count}")
    print(f"Anomaly windows: {anomaly_count}")
    print("\nAnomaly summary by sensor:")
    print(sensor_summary)
    print(f"\nCSV saved: {OUTPUT_FILE}")
    print(f"Plot saved: {PLOT_FILE}")
    print(f"Report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()