import json
import os
import numpy as np
import matplotlib.pyplot as plt

# Load the JSON data
script_dir = os.path.dirname(os.path.abspath(__file__))

# ---- Robot data ----
robot_json_path = os.path.join(script_dir, "data", "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")
with open(robot_json_path, "r") as f:
    robot_data = json.load(f)

# ---- Camera rotation data ----
camera_json_path = os.path.join(script_dir, "..", "Camera_Data", "2026-03-25-162945-VisionExperiment_edge_rotation.json")
with open(camera_json_path, "r") as f:
    camera_data = json.load(f)

# ======================================================
#               ROBOT: Joint 6 angle over time
# ======================================================
robot_times = []
joint6_positions = []

for entry in robot_data:
    if entry["JointPositions"]["code"] == 200:
        robot_times.append(entry["TimeSeconds"])
        joint6_positions.append(entry["JointPositions"]["value"][5])

robot_times = np.array(robot_times)
joint6_positions = np.array(joint6_positions)

# Convert to degrees relative to start
joint6_degrees = np.degrees(joint6_positions - joint6_positions[0])

# ======================================================
#               ROBOT: Task Y position over time
# ======================================================
robot_pos_times = []
task_y_positions = []

for entry in robot_data:
    if entry["JointPositions"]["code"] == 200 and entry["TaskPose"]["code"] == 200:
        robot_pos_times.append(entry["TimeSeconds"])
        task_y_positions.append(entry["TaskPose"]["value"]["Position"][0])

robot_pos_times = np.array(robot_pos_times)
task_y_positions = np.array(task_y_positions)

# Make relative to start
task_y_positions = (task_y_positions - task_y_positions[0]) * 100

# ======================================================
#               CAMERA: Screw angle over time
# ======================================================
cam_times = []
cam_smooth_angles = []
cam_raw_angles = []

for frame in camera_data["frames"]:
    if frame["detected"]:
        cam_times.append(frame["timestamp_s"])
        cam_smooth_angles.append(frame["smooth_angle_deg"])
        cam_raw_angles.append(frame["raw_angle_deg"])

cam_times = np.array(cam_times)
cam_smooth_angles = np.array(cam_smooth_angles)
cam_raw_angles = np.array(cam_raw_angles)

# Make relative to start
cam_smooth_angles = cam_smooth_angles - cam_smooth_angles[0]
cam_raw_angles = cam_raw_angles - cam_raw_angles[0]

# Handle wraparound in the relative angles
for i in range(1, len(cam_smooth_angles)):
    while cam_smooth_angles[i] - cam_smooth_angles[i - 1] > 180:
        cam_smooth_angles[i] -= 360
    while cam_smooth_angles[i] - cam_smooth_angles[i - 1] < -180:
        cam_smooth_angles[i] += 360

for i in range(1, len(cam_raw_angles)):
    while cam_raw_angles[i] - cam_raw_angles[i - 1] > 180:
        cam_raw_angles[i] -= 360
    while cam_raw_angles[i] - cam_raw_angles[i - 1] < -180:
        cam_raw_angles[i] += 360

# ======================================================
#     INTERPOLATE robot data onto camera timestamps
# ======================================================
robot_interp = np.interp(cam_times, robot_times, joint6_degrees)

# Difference: camera - robot
diff_smooth = cam_smooth_angles - robot_interp
diff_raw = cam_raw_angles - robot_interp

# ======================================================
#               PLOT
# ======================================================
fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)
ax1, ax2, ax3, ax4 = axes

# Robot joint 6 angle
ax1.plot(robot_times, joint6_degrees, linewidth=1)
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Joint 6 Angular Displacement [°]")
ax1.set_title("Measured Joint 6 Angular Displacement Over Time")
ax1.grid(True)

# Camera screw angle
ax2.plot(cam_times, cam_raw_angles, linewidth=0.5, alpha=0.4, label="Raw angle")
ax2.plot(cam_times, cam_smooth_angles, linewidth=1.5, label="Smoothed angle")
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Estimated Angle [°]")
ax2.set_title("Vision-Based Orientation Estimate of the Source")
ax2.legend()
ax2.grid(True)

# Angle difference
ax3.plot(cam_times, diff_raw, linewidth=0.5, alpha=0.4, label="Error - Raw")
ax3.plot(cam_times, diff_smooth, linewidth=1.5, color='red', label="Error - Smoothed")
ax3.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
ax3.set_xlabel("Time [s]")
ax3.set_ylabel("Orientation Error [°]")
ax3.set_title("Orientation Error Between Vision-Based Estimate and Robot Ground Truth")
ax3.legend()
ax3.grid(True)

# Robot task Y position
ax4.plot(robot_pos_times, task_y_positions, linewidth=1, color='tab:orange')
ax4.set_xlabel("Time [s]")
ax4.set_ylabel("Task Y Displacement [cm]")
ax4.set_title("Task Y Displacement Over Time Relative to Initial Pose")
ax4.grid(True)

# Print stats
print(f"Angle Difference (smoothed - robot):")
print(f"  Mean:   {np.mean(diff_smooth):.2f}°")
print(f"  Std:    {np.std(diff_smooth):.2f}°")
print(f"  Max:    {np.max(np.abs(diff_smooth)):.2f}°")

fig.tight_layout()
plt.show()