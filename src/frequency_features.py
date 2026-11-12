
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sensor_readings.csv"
OUT = ROOT / "outputs"

OUT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT / "frequency_features.csv"
REPORT_FILE = OUT / "frequency_features_report.txt"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FS = 100
WINDOW_SIZE = 512
STEP_SIZE = 256
MIN_VALID_SAMPLES = 500

# --------------------------------------------------
# FREQUENCY FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(signal, sensor_id, start_time, end_time, window_id):

    signal = np.asarray(signal, dtype=float)

    if not np.isfinite(signal).all():
        return None

    signal = signal - np.mean(signal)

    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))

    if rms <= 1e-12:
        return None

    window = np.hanning(len(signal))

    fft_values = np.fft.rfft(signal * window)
    frequencies = np.fft.rfftfreq(len(signal), d=1 / FS)

    amplitude = np.abs(fft_values) / np.sum(window)

    if len(amplitude) > 2:
        amplitude[1:-1] *= 2

    # Exclude DC component
    frequencies = frequencies[1:]
    amplitude = amplitude[1:]

    power = amplitude ** 2
    total_power = float(np.sum(power))

    if total_power <= 1e-12:
        return None

    dominant_idx = int(np.argmax(amplitude))

    dominant_frequency = float(frequencies[dominant_idx])
    peak_amplitude = float(amplitude[dominant_idx])

    spectral_centroid = float(
        np.sum(frequencies * power) / total_power
    )

    spectral_bandwidth = float(
        np.sqrt(
            np.sum(
                ((frequencies - spectral_centroid) ** 2) * power
            ) / total_power
        )
    )

    probabilities = power / total_power
    probabilities = probabilities[probabilities > 0]

    spectral_entropy = float(
        -np.sum(probabilities * np.log2(probabilities))
    )

    crest_factor = float(peak / rms)

    return {
        "sensor_id": sensor_id,
        "window_id": window_id,
        "start_time_seconds": start_time,
        "end_time_seconds": end_time,
        "dominant_frequency_hz": dominant_frequency,
        "peak_amplitude": peak_amplitude,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_bandwidth_hz": spectral_bandwidth,
        "spectral_energy": total_power,
        "spectral_entropy": spectral_entropy,
        "rms_amplitude": rms,
        "crest_factor": crest_factor,
    }


# --------------------------------------------------
# MAIN PROCESSING
# --------------------------------------------------

def main():

    df = pd.read_csv(DATA)

    required = {
        "timestamp_seconds",
        "sensor_id",
        "vibration_amplitude",
        "sampling_rate_hz",
    }

    if not required.issubset(df.columns):
        raise ValueError("Required dataset columns are missing.")

    if not np.allclose(
        df["sampling_rate_hz"].dropna().unique(), FS
    ):
        raise ValueError("Unexpected sampling rate.")

    results = []
    report = []

    for sensor_id, group in df.groupby("sensor_id"):

        group = group.sort_values("timestamp_seconds").copy()

        time = group["timestamp_seconds"].to_numpy(dtype=float)
        signal = group["vibration_amplitude"].to_numpy(dtype=float)

        # Split at timestamp gaps
        dt = np.diff(time)

        split_points = np.where(
            (dt <= 0) | (dt > 1.5 / FS)
        )[0] + 1

        time_segments = np.split(time, split_points)
        signal_segments = np.split(signal, split_points)

        sensor_windows = 0
        window_id = 0

        for t, x in zip(time_segments, signal_segments):
            if len(x) < WINDOW_SIZE:
                continue

            # Fill missing values only inside each continuous segment
            valid = np.flatnonzero(np.isfinite(x))

            if len(valid) < MIN_VALID_SAMPLES:
                continue

            missing = int(np.isnan(x).sum())

            if missing:
                x = np.interp(np.arange(len(x)), valid, x[valid])

            # Verify sampling continuity
            if not np.allclose(
                np.diff(t), 1 / FS, rtol=0.02, atol=0.0002
            ):
                continue

            
            for start in range(
                0, len(x) - WINDOW_SIZE + 1, STEP_SIZE
            ):

                end = start + WINDOW_SIZE

                features = extract_features(
                    x[start:end],
                    sensor_id,
                    float(t[start]),
                    float(t[end - 1]),
                    window_id,
                )

                if features is not None:
                    results.append(features)
                    sensor_windows += 1
                    window_id += 1

        report.append(
            f"{sensor_id}: {sensor_windows} valid windows"
        )

        print(
            f"{sensor_id}: {sensor_windows} windows processed"
        )

    if not results:
        raise RuntimeError("No valid frequency features generated.")

    features_df = pd.DataFrame(results)

    features_df.to_csv(OUTPUT_FILE, index=False)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        file.write("WEEK 3 FREQUENCY FEATURE EXTRACTION REPORT\n")
        file.write("=" * 50 + "\n")
        file.write(f"Window size: {WINDOW_SIZE}\n")
        file.write(f"Step size: {STEP_SIZE}\n")
        file.write(f"Sampling rate: {FS} Hz\n\n")

        file.write("\n".join(report))
        file.write("\n\n")

        file.write(
            f"Total valid windows: {len(features_df)}\n"
        )

        file.write(
            f"Unique sensors: {features_df['sensor_id'].nunique()}\n"
        )

    print("\nFEATURE EXTRACTION COMPLETED")
    print(f"Total windows: {len(features_df)}")
    print(f"CSV saved: {OUTPUT_FILE}")
    print(f"Report saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
