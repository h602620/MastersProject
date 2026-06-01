import json
import os
import matplotlib.pyplot as plt

# Configuration
start_time = 29  # seconds — change this to adjust the start cutoff

# Load the JSON data
script_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_dir, "data", "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")

with open(json_path, "r") as f:
    data = json.load(f)

# Extract time, Joint 6 position, and Task Y position where data is available
times = []
joint6_positions = []
task_y_positions = []

for entry in data:
    if (entry["JointPositions"]["code"] == 200
            and entry["TaskPose"]["code"] == 200
            and entry["TimeSeconds"] >= start_time):
        times.append(entry["TimeSeconds"])
        joint6_positions.append(entry["JointPositions"]["value"][5])
        task_y_positions.append(entry["TaskPose"]["value"]["Position"][0])

# Subtract the initial values so both plots start at 0
initial_time = times[0]
initial_j6 = joint6_positions[0]
initial_y = task_y_positions[0]

times = [t - initial_time for t in times]
joint6_positions = [pos - initial_j6 for pos in joint6_positions]
task_y_positions = [pos - initial_y for pos in task_y_positions]

# Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

ax1.plot(times, joint6_positions, linewidth=1)
ax1.set_ylabel("Joint 6 Position Change [rad]")
ax1.set_title("Joint 6 Position Over Time (relative to start)")
ax1.grid(True)

ax2.plot(times, task_y_positions, linewidth=1, color='tab:orange')
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Task Y Position Change [m]")
ax2.set_title("Task Y Position Over Time (relative to start)")
ax2.grid(True)

fig.tight_layout()
plt.show()