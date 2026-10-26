
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sensor_readings.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
results = []

for sensor_id, group in df.groupby("sensor_id"):
    group = group.sort_values("timestamp_seconds").copy()

    # Keep timestamps even when vibration readings are missing.
    group = group.dropna(
        subset=["timestamp_seconds", "sampling_rate_hz"]
    )

    time = group["timestamp_seconds"].to_numpy(dtype=float)
    signal = group["vibration_amplitude"].to_numpy(dtype=float)
    fs = float(group["sampling_rate_hz"].median())

    if len(time) < 16 or not np.isfinite(fs) or fs <= 0:
        print(f"Skipping {sensor_id}: insufficient valid data.")
        continue

    expected_dt = 1.0 / fs
    dt = np.diff(time)

    # Split at non-increasing timestamps or genuine time gaps.
    split_points = np.where(
        (dt <= 0) | (dt > expected_dt * 1.5)
    )[0] + 1

    time_segments = np.split(time, split_points)
    signal_segments = np.split(signal, split_points)

    print(
        f"{sensor_id} segment lengths: "
        f"{[len(s) for s in signal_segments]}"
    )

    valid = [
        (t, x)
        for t, x in zip(time_segments, signal_segments)
        if len(x) >= 256 and np.isfinite(x).sum() >= 256
    ]

    if not valid:
        print(f"Skipping {sensor_id}: no suitable segment.")
        continue

    # Analyze the longest continuous segment.
    t, x = max(valid, key=lambda item: len(item[1]))
    x = x.copy()

    # Fill missing readings only inside this continuous segment.
    known = np.flatnonzero(np.isfinite(x))
    if len(known) < 256:
        print(f"Skipping {sensor_id}: too few valid readings.")
        continue

    missing_count = int(np.isnan(x).sum())
    if missing_count:
        x = np.interp(np.arange(len(x)), known, x[known])

    # Verify uniform sampling before applying the FFT.
    segment_dt = np.diff(t)
    if not np.allclose(
        segment_dt, expected_dt, rtol=0.02, atol=expected_dt * 0.02
    ):
        print(f"Skipping {sensor_id}: irregular timestamps remain.")
        continue

    x = x - np.mean(x)
    window = np.hanning(len(x))
    fft_values = np.fft.rfft(x * window)
    frequencies = np.fft.rfftfreq(len(x), d=expected_dt)

    amplitude = np.abs(fft_values) / np.sum(window)
    if len(amplitude) > 2:
        amplitude[1:-1] *= 2

    # Ignore the zero-frequency (DC) component.
    peak_idx = 1 + np.argmax(amplitude[1:])
    peak_frequency = float(frequencies[peak_idx])
    peak_amplitude = float(amplitude[peak_idx])

    plt.figure(figsize=(12, 5))
    plt.plot(frequencies, amplitude, linewidth=0.8)
    plt.axvline(
        peak_frequency,
        linestyle="--",
        label=f"Dominant peak: {peak_frequency:.3f} Hz",
    )
    plt.title(f"Vibration Frequency Spectrum - {sensor_id}")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude (relative units)")
    plt.xlim(0, fs / 2)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plot_path = OUT / f"frequency_spectrum_{sensor_id}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    results.append({
        "sensor_id": sensor_id,
        "total_samples": len(group),
        "continuous_segment_samples": len(x),
        "missing_values_interpolated": missing_count,
        "sampling_rate_hz": fs,
        "nyquist_frequency_hz": fs / 2,
        "dominant_frequency_hz": peak_frequency,
        "peak_amplitude": peak_amplitude,
        "analysis_status": "Completed",
    })

    print(f"\nSensor: {sensor_id}")
    print(f"Continuous samples analyzed: {len(x)}")
    print(f"Missing readings interpolated: {missing_count}")
    print(f"Dominant frequency: {peak_frequency:.3f} Hz")
    print(f"Nyquist limit: {fs / 2:.1f} Hz")
    print(f"Plot saved: {plot_path}")

summary_path = OUT / "frequency_analysis_summary.csv"
pd.DataFrame(results).to_csv(summary_path, index=False)

print(f"\nSummary saved: {summary_path}")
print("Frequency analysis finished.")
