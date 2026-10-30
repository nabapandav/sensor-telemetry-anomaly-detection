
import numpy as np
import pandas as pd

df = pd.read_csv("data/sensor_readings.csv")

for sensor_id, group in df.groupby("sensor_id"):
    group = group.sort_values("timestamp_seconds")
    time = group["timestamp_seconds"].to_numpy(dtype=float)
    fs = float(group["sampling_rate_hz"].median())
    dt = np.diff(time)
    expected_dt = 1.0 / fs

    split_points = np.where(
        (dt <= 0) | (dt > expected_dt * 1.5)
    )[0] + 1

    segments = np.split(time, split_points)

    print("\nSensor:", sensor_id)
    print("Sampling rate:", fs)
    print("Expected interval:", expected_dt)
    print("Minimum interval:", dt.min())
    print("Maximum interval:", dt.max())
    print("Intervals above threshold:", np.sum(dt > expected_dt * 1.5))
    print("Number of segments:", len(segments))
    print("Longest segment:", max(map(len, segments)))
