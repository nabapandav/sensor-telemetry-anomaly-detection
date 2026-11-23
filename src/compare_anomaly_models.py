
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

IF_FILE = OUTPUT_DIR / "frequency_feature_anomalies.csv"
AE_FILE = OUTPUT_DIR / "autoencoder_results.csv"

COMPARISON_FILE = OUTPUT_DIR / "model_comparison.csv"
REPORT_FILE = OUTPUT_DIR / "model_comparison_report.txt"


def main():

    isolation_forest = pd.read_csv(IF_FILE)
    autoencoder = pd.read_csv(AE_FILE)

    columns = ["sensor_id", "window_id", "anomaly_status"]

    merged = isolation_forest[columns].merge(
        autoencoder[columns],
        on=["sensor_id", "window_id"],
        suffixes=("_IF", "_AE"),
        validate="one_to_one"
    )

    merged["agreement"] = (
        merged["anomaly_status_IF"]
        == merged["anomaly_status_AE"]
    )

    merged["combined_status"] = "Normal"

    merged.loc[
        (merged["anomaly_status_IF"] == "Anomaly")
        | (merged["anomaly_status_AE"] == "Anomaly"),
        "combined_status"
    ] = "Review"

    merged.to_csv(COMPARISON_FILE, index=False)

    agreement_table = pd.crosstab(
        merged["anomaly_status_IF"],
        merged["anomaly_status_AE"]
    )

    both_detected = merged[
        (merged["anomaly_status_IF"] == "Anomaly")
        & (merged["anomaly_status_AE"] == "Anomaly")
    ]

    sensor_summary = merged.groupby("sensor_id").agg(
        total_windows=("window_id", "count"),
        IF_anomalies=(
            "anomaly_status_IF",
            lambda x: (x == "Anomaly").sum()
        ),
        AE_anomalies=(
            "anomaly_status_AE",
            lambda x: (x == "Anomaly").sum()
        ),
        agreement_count=("agreement", "sum"),
        review_windows=(
            "combined_status",
            lambda x: (x == "Review").sum()
        )
    )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        file.write("ANOMALY MODEL COMPARISON REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Total windows compared: {len(merged)}\n")

        file.write(
            f"Isolation Forest anomalies: "
            f"{(merged['anomaly_status_IF'] == 'Anomaly').sum()}\n"
        )

        file.write(
            f"Autoencoder anomalies: "
            f"{(merged['anomaly_status_AE'] == 'Anomaly').sum()}\n"
        )

        file.write(
            f"Both models detected: {len(both_detected)}\n"
        )

        file.write(
            f"Model agreement: {merged['agreement'].mean() * 100:.2f}%\n\n"
        )

        file.write("MODEL COMPARISON TABLE\n")
        file.write(agreement_table.to_string())

        file.write("\n\nSENSOR-WISE SUMMARY\n")
        file.write(sensor_summary.to_string())

        file.write("\n\nCOMMON ANOMALIES\n")

        if both_detected.empty:
            file.write("No common anomalies detected.\n")
        else:
            file.write(
                both_detected[
                    ["sensor_id", "window_id"]
                ].to_string(index=False)
            )

        file.write(
            "\n\nNote: Review windows are flagged by at least "
            "one model. They are candidates for investigation, "
            "not confirmed physical faults.\n"
        )

    print("\nMODEL COMPARISON COMPLETED")
    print(f"Total windows: {len(merged)}")
    print(f"Model agreement: {merged['agreement'].mean() * 100:.2f}%")

    print("\nComparison table:")
    print(agreement_table)

    print("\nSensor-wise summary:")
    print(sensor_summary)

    print(f"\nCSV saved: {COMPARISON_FILE}")
    print(f"Report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
