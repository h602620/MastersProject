import json
import os
import numpy as np
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))

# ---- Robot data ----
robot_json_path = os.path.join(script_dir, "data",
                               "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")
with open(robot_json_path, "r") as f:
    robot_data = json.load(f)

# ---- Extract full task space position ----
robot_pos_times = []
task_x, task_y, task_z = [], [], []

for entry in robot_data:
    if entry["TaskPose"]["code"] == 200:
        robot_pos_times.append(entry["TimeSeconds"])
        pos = entry["TaskPose"]["value"]["Position"]
        task_x.append(pos[0])
        task_y.append(pos[1])
        task_z.append(pos[2])

robot_pos_times = np.array(robot_pos_times)
task_x = np.array(task_x)
task_y = np.array(task_y)
task_z = np.array(task_z)

# Displacement (relative to start)
disp_x = task_x - task_x[0]
disp_y = task_y - task_y[0]
disp_z = task_z - task_z[0]

# ---- Print at key times ----
print("\n── Task Position at Key Times ───────────────────────")
print(f"  {'Time':>6}  {'X [m]':>10}  {'Y [m]':>10}  {'Z [m]':>10}")
for t_target in [50, 250, 350]:
    idx = np.argmin(np.abs(robot_pos_times - t_target))
    print(f"  t={t_target:3d}s   X={task_x[idx]:+.4f}  Y={task_y[idx]:+.4f}  Z={task_z[idx]:+.4f}")

# ---- Plot ----
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Task Space Position — Full & Displacement", fontsize=13, fontweight="bold")

KEY_TIMES  = [50, 250, 350]
AXIS_DATA  = [("X", task_x, disp_x), ("Y", task_y, disp_y), ("Z", task_z, disp_z)]
COLORS     = ["tab:blue", "tab:orange", "tab:green"]

for col, (label, full, disp) in enumerate(AXIS_DATA):
    color = COLORS[col]

    # ── Full position ──────────────────────────────────
    ax_full = axes[0, col]
    ax_full.plot(robot_pos_times, full, linewidth=1, color=color, label=f"Task {label}")
    for t_target in KEY_TIMES:
        idx = np.argmin(np.abs(robot_pos_times - t_target))
        ax_full.axvline(robot_pos_times[idx], color="grey", linewidth=0.8, linestyle="--")
        ax_full.annotate(f"t={t_target}s\n{full[idx]:.4f} m",
                         xy=(robot_pos_times[idx], full[idx]),
                         xytext=(6, 8), textcoords="offset points",
                         fontsize=7, color="grey")
    ax_full.set_title(f"Task {label} Position")
    ax_full.set_xlabel("Time [s]")
    ax_full.set_ylabel(f"{label} [m]")
    ax_full.legend()
    ax_full.grid(True)

    # ── Displacement ───────────────────────────────────
    ax_disp = axes[1, col]
    ax_disp.plot(robot_pos_times, disp, linewidth=1, color=color, label=f"Δ{label}")
    ax_disp.axhline(0, color="black", linewidth=0.5, linestyle="--")
    for t_target in KEY_TIMES:
        idx = np.argmin(np.abs(robot_pos_times - t_target))
        ax_disp.axvline(robot_pos_times[idx], color="grey", linewidth=0.8, linestyle="--")
        ax_disp.annotate(f"t={t_target}s\n{disp[idx]:.4f} m",
                         xy=(robot_pos_times[idx], disp[idx]),
                         xytext=(6, 8), textcoords="offset points",
                         fontsize=7, color="grey")
    ax_disp.set_title(f"Task {label} Displacement")
    ax_disp.set_xlabel("Time [s]")
    ax_disp.set_ylabel(f"Δ{label} [m]")
    ax_disp.legend()
    ax_disp.grid(True)

fig.tight_layout()
plt.show()