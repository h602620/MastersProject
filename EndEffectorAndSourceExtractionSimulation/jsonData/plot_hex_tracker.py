import json
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))

# ---- Robot data ----
robot_json_path = os.path.join(script_dir, "data", "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")
with open(robot_json_path, "r") as f:
    robot_data = json.load(f)

# ---- Hex tracker CSV ----
csv_path = os.path.join(script_dir, "..", "CameraProcessing","hex_tracking_2026-05-04_22-36-32.csv")
df = pd.read_csv(csv_path)

# ======================================================
#               ROBOT: Joint 6 angle over time
# ======================================================
robot_times      = []
joint6_positions = []

for entry in robot_data:
    if entry["JointPositions"]["code"] == 200:
        robot_times.append(entry["TimeSeconds"])
        joint6_positions.append(entry["JointPositions"]["value"][5])

robot_times      = np.array(robot_times)
joint6_positions = np.array(joint6_positions)
joint6_degrees   = np.degrees(joint6_positions - joint6_positions[0])

# ======================================================
#               ROBOT: Task Y position over time
# ======================================================
robot_pos_times  = []
task_y_positions = []

for entry in robot_data:
    if entry["JointPositions"]["code"] == 200 and entry["TaskPose"]["code"] == 200:
        robot_pos_times.append(entry["TimeSeconds"])
        task_y_positions.append(entry["TaskPose"]["value"]["Position"][0])

robot_pos_times  = np.array(robot_pos_times)
task_y_positions = np.array(task_y_positions)
task_y_positions = (task_y_positions - task_y_positions[0]) * 100

# ======================================================
#               HEX TRACKER: angles
# ======================================================
cam_times  = df["time_s"].to_numpy()
cam_smooth = df["smooth_angle_deg"].to_numpy()
cam_raw    = df["base_angle_deg"].to_numpy()

# Make relative to start
        robot_pos_times.append(entry["TimeSeconds"])
        task_y_positions.append(tp["value"]["Position"][1])

robot_pos_times  = np.array(robot_pos_times)
task_y_positions = np.array(task_y_positions)
task_y_positions = (task_y_positions - task_y_positions[0]) * 100

# ======================================================
#               HEX TRACKER: angles — continuous unwrapped
# ======================================================
cam_times  = df["time_s"].to_numpy()
cam_smooth = df["smooth_angle_deg"].to_numpy()
cam_raw    = df["base_angle_deg"].to_numpy()

# Unwrap continuously
cam_smooth = np.unwrap(np.radians(cam_smooth))
cam_smooth = np.degrees(cam_smooth)
cam_raw    = np.unwrap(np.radians(cam_raw))
cam_raw    = np.degrees(cam_raw)

# Make relative to start
cam_smooth = cam_smooth - cam_smooth[0]
cam_raw    = cam_raw    - cam_raw[0]

# ======================================================
#     INTERPOLATE robot J6 onto camera timestamps
# ======================================================
robot_interp = np.interp(cam_times, robot_times, joint6_degrees)

diff_smooth = cam_smooth - robot_interp
diff_raw    = cam_raw    - robot_interp

# ======================================================
#               PLOT
# ======================================================
fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)
ax1, ax2, ax3, ax4 = axes

# -- Joint 6 ground truth --
ax1.plot(robot_times, joint6_degrees, linewidth=1, color="tab:blue", label="Joint 6 (GT)")
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Joint 6 Angular Displacement [°]")
ax1.set_title("Ground Truth: Joint 6 Angular Displacement (Unwrapped, Relative to Start)")
ax1.legend()
ax1.grid(True)

# -- Tracker vs GT overlaid --
ax2.plot(cam_times, cam_raw,      linewidth=0.5, alpha=0.4, color="tab:orange", label="Tracker raw")
ax2.plot(cam_times, cam_smooth,   linewidth=1.5, color="tab:red",   label="Tracker smoothed")
ax2.plot(cam_times, robot_interp, linewidth=1.5, color="tab:blue",  label="Joint 6 GT (interp)", linestyle="--")
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Angular Displacement [°]")
ax2.set_title("Vision Tracker vs Joint 6 Ground Truth (both unwrapped, relative to start)")
ax2.legend()
ax2.grid(True)

# -- Error --
ax3.plot(cam_times, diff_raw,    linewidth=0.5, alpha=0.4, color="tab:orange", label="Error - Raw")
ax3.plot(cam_times, diff_smooth, linewidth=1.5, color="red",        label="Error - Smoothed")
ax3.axhline(y=0, color="black", linestyle="--", linewidth=0.8)
ax3.set_xlabel("Time [s]")
ax3.set_ylabel("Orientation Error [°]")
ax3.set_title("Orientation Error: Tracker − Joint 6 GT")
ax3.legend()
ax3.grid(True)

# -- Task Y --
ax4.plot(robot_pos_times, task_y_positions, linewidth=1, color="tab:orange")
ax4.set_xlabel("Time [s]")
ax4.set_ylabel("Task Y Displacement [cm]")
ax4.set_title("Task Y Displacement Over Time Relative to Initial Pose")
ax4.grid(True)

# Stats
print(f"\nAngle Difference (smoothed tracker − Joint 6 GT):")
print(f"  Mean:   {np.mean(diff_smooth):.2f}°")
print(f"  Std:    {np.std(diff_smooth):.2f}°")
print(f"  Max abs:{np.max(np.abs(diff_smooth)):.2f}°")

fig.tight_layout()
plt.show()