
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sensor_readings.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

required = {
    "sensor_id",
    "timestamp_seconds",
    "sampling_rate_hz",
    "vibration_amplitude",
}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

results = []
wavelet = "morl"

for sensor_id, group in df.groupby("sensor_id"):
    group = group.sort_values("timestamp_seconds").copy()

    group = group.dropna(
        subset=["timestamp_seconds", "sampling_rate_hz"]
    )

    time = group["timestamp_seconds"].to_numpy(dtype=float)
    signal = group["vibration_amplitude"].to_numpy(dtype=float)
    fs = float(group["sampling_rate_hz"].median())

    if len(time) < 16 or not np.isfinite(fs) or fs <= 0:
        print(f"Skipping {sensor_id}: insufficient data.")
        continue

    expected_dt = 1.0 / fs
    dt = np.diff(time)

    split_points = np.where(
        (dt <= 0) | (dt > expected_dt * 1.5)
    )[0] + 1

    time_segments = np.split(time, split_points)
    signal_segments = np.split(signal, split_points)

    valid_segments = [
        (t, x)
        for t, x in zip(time_segments, signal_segments)
        if len(x) >= 256 and np.isfinite(x).sum() >= 256
    ]

    if not valid_segments:
        print(f"Skipping {sensor_id}: no suitable segment.")
        continue

    t, x = max(valid_segments, key=lambda pair: len(pair[1]))
    x = x.copy()

    known = np.flatnonzero(np.isfinite(x))
    missing_count = int(np.isnan(x).sum())

    if len(known) < 256:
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

    x = x - np.mean(x)

    # Analyze frequencies from 0.5 Hz to the Nyquist limit.
    max_freq = fs / 2
    min_freq = min(0.5, max_freq / 32)

    target_freqs = np.geomspace(min_freq, max_freq, 64)
    scales = pywt.frequency2scale(
        wavelet, target_freqs / fs
    )

    coefficients, frequencies = pywt.cwt(
        x,
        scales,
        wavelet,
        sampling_period=1.0 / fs,
    )

    power = np.abs(coefficients) ** 2

    # Save a time-frequency power plot.
    plot_path = OUT / f"wavelet_scalogram_{sensor_id}.png"

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(
        t,
        frequencies,
        power,
        shading="auto",
        cmap="viridis",
    )
    plt.yscale("log")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Wavelet Scalogram - {sensor_id}")
    plt.colorbar(label="Wavelet power")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    # Dominant frequency averaged across the analyzed segment.
    mean_power = power.mean(axis=1)
    peak_idx = int(np.argmax(mean_power))

    results.append({
        "sensor_id": sensor_id,
        "samples_analyzed": len(x),
        "missing_values_interpolated": missing_count,
        "sampling_rate_hz": fs,
        "dominant_wavelet_frequency_hz": frequencies[peak_idx],
        "mean_peak_wavelet_power": mean_power[peak_idx],
        "analysis_status": "Completed",
    })

    print(f"\nSensor: {sensor_id}")
    print(f"Samples analyzed: {len(x)}")
    print(f"Dominant wavelet frequency: {frequencies[peak_idx]:.3f} Hz")
    print(f"Plot saved: {plot_path}")

summary_path = OUT / "wavelet_analysis_summary.csv"
pd.DataFrame(results).to_csv(summary_path, index=False)

print(f"\nSummary saved: {summary_path}")
print("Wavelet analysis finished.")
