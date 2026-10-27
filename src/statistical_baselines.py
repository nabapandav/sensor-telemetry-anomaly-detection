
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sensor_readings.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

required = {
    "timestamp_seconds",
    "sensor_id",
    "vibration_amplitude",
}

if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

df["vibration_amplitude"] = pd.to_numeric(
    df["vibration_amplitude"], errors="coerce"
)

summaries = []
flagged_frames = []

for sensor_id, group in df.groupby("sensor_id"):
    x = group["vibration_amplitude"].dropna()

    if len(x) < 2:
        print(f"Skipping {sensor_id}: insufficient valid readings.")
        continue

    mean = float(x.mean())
    std = float(x.std(ddof=1))
    median = float(x.median())
    mad = float(np.median(np.abs(x.to_numpy() - median)))

    lower_3sigma = mean - 3 * std
    upper_3sigma = mean + 3 * std

    # MAD-based robust reference limits.
    robust_sigma = 1.4826 * mad
    lower_robust = median - 3 * robust_sigma
    upper_robust = median + 3 * robust_sigma

    result = group.copy()
    result["baseline_mean"] = mean
    result["baseline_std"] = std
    result["lower_3sigma"] = lower_3sigma
    result["upper_3sigma"] = upper_3sigma
    result["baseline_median"] = median
    result["baseline_mad"] = mad

    result["outside_3sigma"] = (
        (result["vibration_amplitude"] < lower_3sigma)
        | (result["vibration_amplitude"] > upper_3sigma)
    )

    result["robust_anomaly"] = (
        (result["vibration_amplitude"] < lower_robust)
        | (result["vibration_amplitude"] > upper_robust)
    )

    result["baseline_status"] = np.where(
        result["vibration_amplitude"].isna(),
        "Missing",
        np.where(
            result["robust_anomaly"],
            "Review",
            "Within reference limits",
        ),
    )

    flagged = result[
        result["outside_3sigma"] | result["robust_anomaly"]
    ].copy()

    if not flagged.empty:
        flagged_frames.append(flagged)

    summaries.append({
        "sensor_id": sensor_id,
        "total_readings": len(group),
        "valid_readings": len(x),
        "missing_readings": int(group["vibration_amplitude"].isna().sum()),
        "mean_amplitude": mean,
        "std_amplitude": std,
        "median_amplitude": median,
        "mad_amplitude": mad,
        "lower_3sigma": lower_3sigma,
        "upper_3sigma": upper_3sigma,
        "robust_lower_limit": lower_robust,
        "robust_upper_limit": upper_robust,
        "outside_3sigma_count": int(result["outside_3sigma"].sum()),
        "robust_review_count": int(result["robust_anomaly"].sum()),
    })

    print(f"\nSensor: {sensor_id}")
    print(f"Valid readings: {len(x)}")
    print(f"Mean: {mean:.5f}")
    print(f"Standard deviation: {std:.5f}")
    print(f"Median: {median:.5f}")
    print(f"MAD: {mad:.5f}")
    print(f"Robust review candidates: {int(result['robust_anomaly'].sum())}")

summary_path = OUT / "statistical_baseline_summary.csv"
pd.DataFrame(summaries).to_csv(summary_path, index=False)

flagged_path = OUT / "statistical_baseline_flagged_readings.csv"

if flagged_frames:
    pd.concat(flagged_frames, ignore_index=True).to_csv(
        flagged_path, index=False
    )
else:
    pd.DataFrame().to_csv(flagged_path, index=False)

print(f"\nSummary saved: {summary_path}")
print(f"Flagged readings saved: {flagged_path}")
print("Statistical baseline analysis finished.")
