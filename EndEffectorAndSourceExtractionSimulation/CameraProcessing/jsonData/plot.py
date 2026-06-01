import json
import os
import numpy as np
import matplotlib.pyplot as plt

# Load the JSON data
script_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_dir, "data", "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")

with open(json_path, "r") as f:
    data = json.load(f)

# Extract time and Joint 6 position (index 5) where data is available
times = []
joint6_positions = []

for entry in data:
    if entry["JointPositions"]["code"] == 200:
        times.append(entry["TimeSeconds"])
        joint6_positions.append(entry["JointPositions"]["value"][5])

times = np.array(times)
joint6_positions = np.array(joint6_positions)

# Compute velocity via finite differences to detect motion
velocity = np.gradient(joint6_positions, times)
threshold = 0.0001  # rad/s — adjust if needed to tune sensitivity
stationary = np.abs(velocity) <= threshold

# Filter to only stationary segments
times_stationary = times[stationary]
positions_stationary = joint6_positions[stationary]

# Plot
plt.figure(figsize=(12, 5))
plt.plot(times_stationary, positions_stationary, '.', markersize=3)
plt.xlabel("Time [s]")
plt.ylabel("Joint 6 Position [rad]")
plt.title("Joint 6 Position Over Time (Stationary Periods Only)")
plt.grid(True)
plt.tight_layout()
plt.show()