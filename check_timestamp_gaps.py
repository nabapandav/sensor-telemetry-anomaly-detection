
import pandas as pd

df = pd.read_csv("data/sensor_readings.csv")

for sensor_id, group in df.groupby("sensor_id"):
    group = group.sort_values("timestamp_seconds")
    intervals = group["timestamp_seconds"].diff().dropna()
    gaps = intervals[intervals > 0.0102]

    print("\nSensor:", sensor_id)
    print("Number of samples:", len(group))
    print("Median interval:", intervals.median())
    print("Gaps over 0.0102 seconds:", len(gaps))
    print("Largest interval:", intervals.max())
    print("Largest gaps:", gaps.nlargest(5).tolist())
