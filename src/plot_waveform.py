
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
csv_path = project_root / "data" / "sensor_readings.csv"

df = pd.read_csv(csv_path)

plt.figure(figsize=(14, 5))
plt.plot(
    df["timestamp_seconds"],
    df["vibration_amplitude"],
    linewidth=0.7,
    label="Sensor vibration"
)

plt.title("High-Frequency Sensor Vibration Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Vibration amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()

output_path = project_root / "outputs" / "sensor_waveform.png"
output_path.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output_path, dpi=150)
plt.show()

print(f"Waveform saved to: {output_path}")
