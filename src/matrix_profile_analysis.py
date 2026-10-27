
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import stumpy

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sensor_readings.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

WINDOW = 100  # 1 second at 100 Hz
MIN_VALID = 2 * WINDOW

df = pd.read_csv(DATA)

required = {
    "timestamp_seconds",
    "sensor_id",
    "vibration_amplitude",
    "sampling_rate_hz",
}

if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

summaries = []
profile_frames = []

for sensor_id, group in df.groupby("sensor_id"):
    group = group.sort_values("timestamp_seconds").copy()

    time = group["timestamp_seconds"].to_numpy(dtype=float)
    signal = group["vibration_amplitude"].to_numpy(dtype=float)
    fs = float(group["sampling_rate_hz"].median())

    if not np.isfinite(fs) or fs <= 0:
        print(f"Skipping {sensor_id}: invalid sampling rate.")
        continue

    expected_dt = 1.0 / fs
    dt = np.diff(time)

    split_points = np.where(
        (dt <= 0) | (dt > expected_dt * 1.5)
    )[0] + 1

    time_segments = np.split(time, split_points)
    signal_segments = np.split(signal, split_points)

    candidates = [
        (t, x)
        for t, x in zip(time_segments, signal_segments)
        if len(x) >= MIN_VALID and np.isfinite(x).sum() >= MIN_VALID
    ]

    if not candidates:
        print(f"Skipping {sensor_id}: no suitable segment.")
        continue

    t, x = max(candidates, key=lambda pair: len(pair[1]))
    x = x.copy()

    known = np.flatnonzero(np.isfinite(x))
    missing_count = int(np.isnan(x).sum())

    if len(known) < MIN_VALID:
        print(f"Skipping {sensor_id}: too few valid readings.")
        continue

    if missing_count:
        x = np.interp(np.arange(len(x)), known, x[known])

    if not np.allclose(
        np.diff(t), expected_dt,
        rtol=0.02, atol=expected_dt * 0.02
    ):
        print(f"Skipping {sensor_id}: irregular timestamps.")
        continue

    if not np.isfinite(x).all() or np.std(x) == 0:
        print(f"Skipping {sensor_id}: invalid or constant signal.")
        continue

    print(f"\nAnalyzing {sensor_id}: {len(x)} samples")

    # STUMPY returns profile distance, nearest-neighbor index,
    # and additional left/right profile information.
    mp = stumpy.stump(x, m=WINDOW)

    profile = mp[:, 0].astype(float)
    nearest_idx = mp[:, 1].astype(int)

    valid_profile = np.isfinite(profile)
    if not valid_profile.any():
        print(f"Skipping {sensor_id}: no finite profile values.")
        continue

    # Lowest profile values are motif candidates.
    # Highest finite values are discord candidates.
    motif_idx = int(np.nanargmin(profile))
    discord_idx = int(np.nanargmax(
        np.where(valid_profile, profile, np.nan)
    ))

    nearest_motif_idx = int(nearest_idx[motif_idx])

    profile_path = OUT / f"matrix_profile_{sensor_id}.csv"
    profile_df = pd.DataFrame({
        "sensor_id": sensor_id,
        "subsequence_start_index": np.arange(len(profile)),
        "matrix_profile_distance": profile,
        "nearest_neighbor_start_index": nearest_idx,
    })
    profile_df.to_csv(profile_path, index=False)
    profile_frames.append(profile_df)

    # Plot profile distances and mark the discord candidate.
    plot_path = OUT / f"matrix_profile_{sensor_id}.png"

    plt.figure(figsize=(12, 5))
    plt.plot(profile, linewidth=0.8, label="Matrix Profile")
    plt.axvline(
        motif_idx, linestyle="--",
        label=f"Motif candidate: {motif_idx}"
    )
    plt.axvline(
        discord_idx, linestyle=":",
        label=f"Discord candidate: {discord_idx}"
    )
    plt.xlabel("Subsequence start index")
    plt.ylabel("Z-normalized distance")
    plt.title(f"Matrix Profile - {sensor_id}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    summaries.append({
        "sensor_id": sensor_id,
        "samples_analyzed": len(x),
        "window_samples": WINDOW,
        "window_duration_seconds": WINDOW / fs,
        "missing_values_interpolated": missing_count,
        "motif_candidate_start_index": motif_idx,
        "motif_nearest_neighbor_start_index": nearest_motif_idx,
        "motif_profile_distance": float(profile[motif_idx]),
        "discord_candidate_start_index": discord_idx,
        "discord_profile_distance": float(profile[discord_idx]),
        "analysis_status": "Completed",
    })

    print(f"Motif candidate index: {motif_idx}")
    print(f"Nearest motif neighbor index: {nearest_motif_idx}")
    print(f"Discord candidate index: {discord_idx}")
    print(f"Profile CSV saved: {profile_path}")
    print(f"Plot saved: {plot_path}")

summary_path = OUT / "matrix_profile_summary.csv"
pd.DataFrame(summaries).to_csv(summary_path, index=False)

print(f"\nSummary saved: {summary_path}")
print("Matrix Profile analysis finished.")
