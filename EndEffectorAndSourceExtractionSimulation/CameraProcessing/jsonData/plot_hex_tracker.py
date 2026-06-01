import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

script_dir = os.path.dirname(os.path.abspath(__file__))

# ---- Auto-find latest hex tracking JSON ----
hex_json_dir = os.path.join(script_dir, "data")
hex_files    = sorted(glob.glob(os.path.join(hex_json_dir, "hex_tracking_*.json")))
if not hex_files:
    raise FileNotFoundError(f"No hex_tracking_*.json found in {hex_json_dir}")
hex_json_path = hex_files[-1]
print(f"Using: {os.path.basename(hex_json_path)}")

with open(hex_json_path, "r") as f:
    hex_data = json.load(f)

frames    = hex_data["frames"]
gt_offset = hex_data.get("gt_offset", 0.0)

# ---- Robot data (for task Y position) ----
robot_json_path = os.path.join(script_dir, "data",
                               "FTSensorAndMotionControllerData_2026-03-25_16-29-50-CameraExperiment.json")
with open(robot_json_path, "r") as f:
    robot_data = json.load(f)

# ======================================================
#               ROBOT: Task Y position over time
# ======================================================
robot_pos_times  = []
task_y_positions = []

for entry in robot_data:
    if (entry["JointPositions"]["code"] == 200 and
            entry["TaskPose"]["code"] == 200):
        robot_pos_times.append(entry["TimeSeconds"])
        task_y_positions.append(entry["TaskPose"]["value"]["Position"][0])

robot_pos_times  = np.array(robot_pos_times)
task_y_positions = np.array(task_y_positions)
task_y_positions = task_y_positions - task_y_positions[0]   # metres, relative to start (remove * 100)

# ======================================================
times          = []
tracked_angles = []
base_angles    = []
gt_angles      = []
errors         = []

for fr in frames:
    if fr.get("tracked_angle") is None:
        continue
    times.append(fr["time_sec"])
    tracked_angles.append(fr["tracked_angle"])
    base_angles.append(fr["base_angle"])
    gt_angles.append(fr["gt_angle"])
    errors.append(fr["error"])

times          = np.array(times)
tracked_angles = np.array(tracked_angles)
base_angles    = np.array(base_angles)
gt_angles      = np.array(gt_angles, dtype=object)
errors         = np.array(errors,    dtype=object)

gt_mask  = np.array([v is not None for v in gt_angles])
gt_times = times[gt_mask]
gt_vals  = gt_angles[gt_mask].astype(float)
err_vals = errors[gt_mask].astype(float)

tracked_rel = tracked_angles - tracked_angles[0]
base_rel    = base_angles    - base_angles[0]
gt_rel      = gt_vals - gt_vals[0] + gt_offset if len(gt_vals) > 0 else gt_vals

# ======================================================
#               PHASE DEFINITIONS (seconds)
# ======================================================
PHASES = {
    "P1": (0,   150),
    "P2": (160, 290),
    "P3": (296, 420),
}
PHASE_COLORS = {
    "P1": "tab:blue",
    "P2": "tab:orange",
    "P3": "tab:green",
}

def phase_stats(t_arr, e_arr, t_start, t_end):
    mask = (t_arr >= t_start) & (t_arr <= t_end)
    e    = e_arr[mask]
    if len(e) == 0:
        return None
    return {
        "n":        len(e),
        "mean":     np.mean(np.abs(e)),       # ← absolute mean error
        "variance": np.var(e),
        "rmse":     np.sqrt(np.mean(e**2)),
    }

phase_results = {}
for name, (t0, t1) in PHASES.items():
    phase_results[name] = phase_stats(gt_times, err_vals, t0, t1)

# Print stats
print("\n── Phase Stats ─────────────────────────────────────────")
for name, s in phase_results.items():
    if s:
        print(f"  {name}: MAE={s['mean']:.2f}°  Var={s['variance']:.2f}°²  "
              f"RMSE={s['rmse']:.2f}°  (n={s['n']})")
    else:
        print(f"  {name}: no data")

# ── Print task Y at specific times ────────────────────
print("\n── Task Y Position at Key Times ─────────────────────")
for t_target in [50, 250, 350]:
    idx = np.argmin(np.abs(robot_pos_times - t_target))
    actual_t = robot_pos_times[idx]
    y_val    = task_y_positions[idx]
    print(f"  t={t_target:3d}s  (actual {actual_t:.2f}s):  Y = {y_val:.4f} m")

# ======================================================
#               PLOT
# ======================================================
fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)
ax2, ax3, ax4, ax5 = axes

PLOT_END = 420   # seconds

def add_phase_labels(ax):
    """Add phase name labels at the bottom of a time-series axis."""
    ymin, ymax = ax.get_ylim()
    for name, (t0, t1) in PHASES.items():
        ax.text((t0 + t1) / 2, ymin, name,
                ha="center", va="bottom", fontsize=9,
                color=PHASE_COLORS[name], fontweight="bold")

# ── Tracker angle ─────────────────────────────────────
ax2.plot(times,    tracked_rel, linewidth=1.5, label="Estimated Orientation",  color="tab:red")
ax2.plot(gt_times, gt_rel,      linewidth=1.0, label="Ground Truth",
         linestyle="--", color="tab:green")
for name, (t0, t1) in PHASES.items():
    ax2.axvspan(t0, t1, alpha=0.08, color=PHASE_COLORS[name])
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Estimated Angle [°]")
ax2.set_title("Vision-Based Orientation Estimate of the Hex Source")
ax2.set_xlim(0, PLOT_END)
ax2.legend()
ax2.grid(True)
add_phase_labels(ax2)

# ── Error ─────────────────────────────────────────────
ax3.plot(gt_times, err_vals, linewidth=1.5, color="red", label="Orientation Error")
ax3.axhline(y=0, color="black", linestyle="--", linewidth=0.5)
for name, (t0, t1) in PHASES.items():
    ax3.axvspan(t0, t1, alpha=0.08, color=PHASE_COLORS[name])
ax3.set_xlabel("Time [s]")
ax3.set_ylabel("Orientation Error [°]")
ax3.set_title("Orientation Error Between Vision-Based Estimate and Robot Ground Truth")
ax3.set_xlim(0, PLOT_END)
ax3.legend()
ax3.grid(True)
add_phase_labels(ax3)

# ── Task Y position ───────────────────────────────────
ax4.plot(robot_pos_times, task_y_positions, linewidth=1, color="tab:orange", label="Y Displacement")
for name, (t0, t1) in PHASES.items():
    ax4.axvspan(t0, t1, alpha=0.08, color=PHASE_COLORS[name])
ax4.set_xlim(0, PLOT_END)
ax4.set_xlabel("Time [s]")
ax4.set_ylabel("Task Y Displacement [m]")
ax4.set_title("Task Y Displacement Over Time Relative to Initial Pose")
ax4.legend()
ax4.grid(True)
add_phase_labels(ax4)

# ======================================================
#               PER-PHASE STATS BAR CHARTS
# ======================================================
phase_names  = list(PHASES.keys())
phase_colors = [PHASE_COLORS[n] for n in phase_names]

mean_vals = [phase_results[n]["mean"]     if phase_results[n] else 0 for n in phase_names]
var_vals  = [phase_results[n]["variance"] if phase_results[n] else 0 for n in phase_names]
rmse_vals = [phase_results[n]["rmse"]     if phase_results[n] else 0 for n in phase_names]

x = np.arange(len(phase_names))
w = 0.25

# ── Mean & RMSE bar chart ─────────────────────────────
bars1 = ax5.bar(x - w, mean_vals, w, label="MAE [°]",       color="tab:blue",  alpha=0.8)
bars2 = ax5.bar(x,     rmse_vals, w, label="RMSE [°]",      color="tab:red",   alpha=0.8)
bars3 = ax5.bar(x + w, var_vals,  w, label="Variance [°²]", color="tab:green", alpha=0.8)
ax5.axhline(0, color="black", linewidth=0.5, linestyle="--")
ax5.set_xticks(x)
ax5.set_xticklabels(phase_names)
ax5.set_ylabel("Value")
ax5.set_title("Per-Phase Error Statistics (MAE, RMSE, Variance)")
ax5.legend()
ax5.grid(True, axis="y")

# Annotate bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        h = bar.get_height()
        ax5.annotate(f"{h:.2f}",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8)

fig.tight_layout()
plt.show()