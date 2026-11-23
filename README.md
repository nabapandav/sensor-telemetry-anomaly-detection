# \# High-Frequency Sensor Telemetry and Anomaly Waveform Analytics

#

# A real-time sensor analytics project that processes high-frequency vibration telemetry, cleans noisy time-series data, analyzes signal frequencies, and identifies unusual sensor behavior using signal processing and statistical techniques.

#

# \## Project Objectives

#

# \- Stream sensor telemetry using Apache Kafka.

# \- Clean and normalize high-frequency time-series readings.

# \- Handle missing values, sensor dropouts, and timestamp gaps.

# \- Analyze operational frequency patterns using Fast Fourier Transform (FFT).

# \- Explore time-frequency behavior using wavelet analysis.

# \- Identify recurring patterns and unusual subsequences using Matrix Profile analysis.

# \- Establish statistical baselines to flag potentially unusual readings.

#

# \## Technology Stack

#

# \- \*\*Language:\*\* Python

# \- \*\*Streaming:\*\* Apache Kafka

# \- \*\*Data Processing:\*\* pandas, NumPy

# \- \*\*Signal Processing:\*\* SciPy, PyWavelets

# \- \*\*Pattern Analysis:\*\* STUMPY

# \- \*\*Visualization:\*\* Matplotlib

# \- \*\*Version Control:\*\* Git and GitHub

#

# \## Project Structure

#

# ```text

# sensor-telemetry-anomaly-detection/

# ├── data/

# │   └── sensor\_readings.csv

# ├── outputs/

# │   ├── cleaned\_sensor\_readings.csv

# │   ├── data\_quality\_report.csv

# │   ├── detected\_anomalies.csv

# │   ├── frequency\_analysis\_summary.csv

# │   ├── matrix\_profile\_summary.csv

# │   ├── statistical\_baseline\_summary.csv

# │   └── wavelet\_analysis\_summary.csv

# ├── src/

# │   ├── sensor\_producer.py

# │   ├── generate\_sensor\_data.py

# │   ├── clean\_sensor\_data.py

# │   ├── data\_quality.py

# │   ├── detect\_anomalies.py

# │   ├── frequency\_analysis.py

# │   ├── wavelet\_analysis.py

# │   ├── matrix\_profile\_analysis.py

# │   ├── statistical\_baselines.py

# │   └── plot\_waveform.py

# ├── .gitignore

# └── README.md

# ```

#

# \## Week 1 — Streaming and Data Preparation

#

# \### 1. Kafka Telemetry Ingestion

# Configured Apache Kafka to ingest simulated vibration sensor readings through the `sensor-telemetry` topic.

#

# \### 2. Data Cleaning and Normalization

# Implemented preprocessing to handle missing vibration readings, timestamp gaps, and normalization for downstream analysis.

#

# \### 3. Exploratory Data Analysis

# Examined sensor waveforms and data quality to understand the characteristics of the generated telemetry.

#

# \## Week 2 — Signal and Anomaly Analytics

#

# \### 1. FFT Frequency Analysis

# Analyzes continuous sensor segments to estimate dominant frequencies and visualize frequency spectra.

#

# \### 2. Wavelet Analysis

# Uses continuous wavelet transforms to explore signal behavior across time and frequency scales.

#

# \### 3. Matrix Profile Analysis

# Uses subsequence similarity to identify candidate recurring patterns (motifs) and unusual subsequences (discords).

#

# \### 4. Statistical Baselines

# Calculates mean, standard deviation, median, median absolute deviation (MAD), and threshold-based review candidates.

#

# \## Outputs

#

# The `outputs/` directory contains generated CSV reports and visualizations, including:

#

# \- Frequency spectrum plots for each sensor.

# \- Wavelet scalograms for each sensor.

# \- Matrix Profile plots and profile data.

# \- Statistical baseline summaries and flagged readings.

# \- Cleaned sensor readings and existing anomaly detection results.

#

# \## Running the Project on Windows

#

# Run commands from the project root in an activated Python virtual environment.

#

# Generate sensor data:

#

# ```cmd

# python src\\generate\_sensor\_data.py

# ```

#

# Clean sensor data:

#

# ```cmd

# python src\\clean\_sensor\_data.py

# ```

#

# Run FFT frequency analysis:

#

# ```cmd

# python src\\frequency\_analysis.py

# ```

#

# Run wavelet analysis:

#

# ```cmd

# python src\\wavelet\_analysis.py

# ```

#

# Run Matrix Profile analysis:

#

# ```cmd

# python src\\matrix\_profile\_analysis.py

# ```

#

# Run statistical baselines:

#

# ```cmd

# python src\\statistical\_baselines.py

# ```

#

# \*\*Note:\*\* Run the Kafka broker before starting Kafka-based ingestion. Install the project's required Python packages before running the scripts. Some scripts regenerate shared data or output files, so review their effects before rerunning the full pipeline.

#

# \## Current Scope and Limitations

#

# \- Sensor readings are simulated for development and demonstration.

# \- Frequency and pattern analysis depend on valid, sufficiently continuous signal segments.

# \- Statistical thresholds are baseline indicators, not proof of equipment failure.

# \- Results should be validated against known signal patterns and labeled real-world data before operational use.

#

# \## Future Improvements

#

# \- Integrate streaming ingestion with automated analytics.

# \- Add configurable anomaly thresholds and alerts.

# \- Build an interactive dashboard for sensor health monitoring.

# \- Add automated tests and reproducible validation reports.

#

# \## Project Status

#

# Week 1 ingestion and preprocessing work, along with Week 2 signal and statistical analytics, has been implemented. Further validation and integration are ongoing.

# Reconstruction-based Autoencoder anomaly detection

# Isolation Forest anomaly detection

# Model comparison methodology

# 75% model agreement

# Sensor-wise findings

# Output files and limitations


---

## Week 3: Advanced Anomaly Detection and Model Comparison

### 1. Reconstruction-Based Autoencoder

Implemented a lightweight neural-network reconstruction model using Scikit-learn's MLPRegressor.

**Features used:**
- Peak amplitude
- Spectral centroid
- Spectral bandwidth
- Spectral energy
- Spectral entropy
- RMS amplitude
- Crest factor

**Results:**
- Total windows: 112
- Normal windows: 106
- Anomaly windows: 6
- Detection threshold: 0.493822 (95th percentile)

Output files:
- `outputs/autoencoder_results.csv`
- `outputs/autoencoder_anomalies.png`
- `outputs/autoencoder_report.txt`

### 2. Isolation Forest Anomaly Detection

Applied Isolation Forest to identify unusual frequency-domain sensor patterns.

**Results:**
- Total windows: 112
- Anomaly windows: 24
- Normal windows: 88

### 3. Model Comparison

Compared Isolation Forest and Autoencoder predictions using sensor IDs and window IDs.

| Metric | Result |
|---|---:|
| Total windows compared | 112 |
| Isolation Forest anomalies | 24 |
| Autoencoder anomalies | 6 |
| Both models detected | 1 |
| Model agreement | 75.00% |
| Unique review candidates | 29 |

### 4. Sensor-wise Comparison

| Sensor | Total Windows | IF Anomalies | AE Anomalies | Review Candidates |
|---|---:|---:|---:|---:|
| SENSOR_001 | 38 | 7 | 3 | 10 |
| SENSOR_002 | 36 | 8 | 2 | 10 |
| SENSOR_003 | 38 | 9 | 1 | 9 |

**Common anomaly identified:**
- Sensor: SENSOR_003
- Window ID: 13

### 5. Model Comparison Outputs

- `outputs/model_comparison.csv`
- `outputs/model_comparison_report.txt`

### 6. Limitations

- Results are exploratory and have not been validated against confirmed fault labels.
- Model agreement does not establish detection accuracy.
- The Autoencoder uses a reconstruction-error threshold based on the 95th percentile of the evaluated dataset.
- Flagged windows require further investigation before being interpreted as physical equipment faults.
