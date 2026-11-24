
import pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, jaccard_score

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

    if merged.empty:
        raise ValueError("No matching windows found.")

    if merged[["anomaly_status_IF", "anomaly_status_AE"]].isna().any().any():
        raise ValueError("Missing anomaly labels detected.")

    merged["agreement"] = (
        merged["anomaly_status_IF"]
        == merged["anomaly_status_AE"]
    )

    merged["IF_flag"] = (
        merged["anomaly_status_IF"] == "Anomaly"
    )

    merged["AE_flag"] = (
        merged["anomaly_status_AE"] == "Anomaly"
    )

    merged["combined_status"] = "Normal"

    merged.loc[
        merged["IF_flag"] | merged["AE_flag"],
        "combined_status"
    ] = "Review"

    merged["disagreement"] = merged["IF_flag"] != merged["AE_flag"]

    merged.to_csv(COMPARISON_FILE, index=False)

    agreement_table = pd.crosstab(
        merged["anomaly_status_IF"],
        merged["anomaly_status_AE"]
    )

    total = len(merged)

    if_rate = merged["IF_flag"].mean() * 100
    ae_rate = merged["AE_flag"].mean() * 100

    agreement_rate = merged["agreement"].mean() * 100

    kappa = cohen_kappa_score(
        merged["anomaly_status_IF"],
        merged["anomaly_status_AE"]
    )

    jaccard = jaccard_score(
        merged["IF_flag"],
        merged["AE_flag"],
        zero_division=0
    )

    both_detected = merged[
        merged["IF_flag"] & merged["AE_flag"]
    ]

    if_only = merged[
        merged["IF_flag"] & ~merged["AE_flag"]
    ]

    ae_only = merged[
        ~merged["IF_flag"] & merged["AE_flag"]
    ]

    sensor_summary = merged.groupby("sensor_id").agg(
        total_windows=("window_id", "count"),
        IF_anomalies=("IF_flag", "sum"),
        AE_anomalies=("AE_flag", "sum"),
        agreement_count=("agreement", "sum"),
        review_windows=("combined_status",
                        lambda x: (x == "Review").sum())
    )

    sensor_summary["agreement_percent"] = (
        sensor_summary["agreement_count"]
        / sensor_summary["total_windows"] * 100
    )

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        file.write("ADVANCED ANOMALY MODEL COMPARISON REPORT\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Total windows compared: {total}\n")
        file.write(f"Isolation Forest anomalies: {merged['IF_flag'].sum()}\n")
        file.write(f"Autoencoder anomalies: {merged['AE_flag'].sum()}\n")
        file.write(f"Both models detected: {len(both_detected)}\n")

        file.write(f"Isolation Forest detection rate: {if_rate:.2f}%\n")
        file.write(f"Autoencoder detection rate: {ae_rate:.2f}%\n")
        file.write(f"Overall agreement: {agreement_rate:.2f}%\n")
        file.write(f"Cohen's Kappa: {kappa:.4f}\n")
        file.write(f"Jaccard similarity: {jaccard:.4f}\n\n")

        file.write("MODEL COMPARISON TABLE\n")
        file.write(agreement_table.to_string())

        file.write("\n\nSENSOR-WISE SUMMARY\n")
        file.write(sensor_summary.to_string())

        file.write("\n\nCOMMON ANOMALIES\n")
        file.write(both_detected[["sensor_id", "window_id"]].to_string(index=False)
                   if not both_detected.empty else "None")

        file.write("\n\nISOLATION FOREST ONLY\n")
        file.write(if_only[["sensor_id", "window_id"]].to_string(index=False)
                   if not if_only.empty else "None")

        file.write("\n\nAUTOENCODER ONLY\n")
        file.write(ae_only[["sensor_id", "window_id"]].to_string(index=False)
                   if not ae_only.empty else "None")

        file.write(
            "\n\nIMPORTANT:\n"
            "Agreement metrics measure consistency between models, "
            "not actual anomaly detection accuracy. "
            "Ground-truth labels are required for supervised "
            "precision, recall, and F1 evaluation.\n"
        )

    print("\nADVANCED MODEL COMPARISON COMPLETED")
    print(f"Total windows: {total}")
    print(f"Agreement: {agreement_rate:.2f}%")
    print(f"Cohen's Kappa: {kappa:.4f}")
    print(f"Jaccard similarity: {jaccard:.4f}")

    print(f"\nCSV saved: {COMPARISON_FILE}")
    print(f"Report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
