import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
sys.path.append(r"c:\Users\oleau\Documents\CERN\SimulationCode\EndEffectorAndSourceExtractionSimulation")
from Helpers.Plot_Helpers.make_plots import plot_simulation_data

# ── JSON ──────────────────────────────────────────────────────
json_path = r"KinovaJaco2Simulation\Data\FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json"
with open(json_path, "r") as f:
    raw_data = json.load(f)

times, px, py, pz = [], [], [], []
for entry in raw_data:
    tp = entry.get("TaskPose", {})
    if tp.get("code") == 200 and tp.get("value"):
        pos = tp["value"].get("Position", None)
        if pos:
            times.append(entry["TimeSeconds"])
            px.append(pos[0])
            py.append(pos[1])
            pz.append(pos[2])

times = np.array(times)
px    = np.array(px)
py    = np.array(py)
pz    = np.array(pz)

# ── CSV ───────────────────────────────────────────────────────
csv_path = r"Sensor_Data\Alejandros\2025-08-13_15-53-56.csv"
df_csv   = pd.read_csv(csv_path, engine='python', index_col=False)
df_csv.columns = df_csv.columns.str.strip()

# ── Build df_insertion_and_extraction_position_shorter inline ──
T_START, T_END = 1110.1, 1234.9
mask_short = (
    (df_csv['TimeSeconds'] >= T_START) &
    (df_csv['TimeSeconds'] <= T_END)
)
df_short = df_csv[mask_short].copy()
print(f"df_short: {len(df_short)} rows  "
      f"t=[{df_short['TimeSeconds'].min():.1f}, {df_short['TimeSeconds'].max():.1f}]s")

short_px     = df_short['PositionX'].to_numpy(dtype=float)
short_px_min = short_px[np.isfinite(short_px)].min()
print(f"df_short PositionX min: {short_px_min:.6f} m")

# ── Filter & clean CSV for plotting ───────────────────────────
csv_times = df_csv['TimeSeconds'].to_numpy(dtype=float)
csv_px    = df_csv['PositionX'].to_numpy(dtype=float)
csv_py    = df_csv['PositionY'].to_numpy(dtype=float)
csv_pz    = df_csv['PositionZ'].to_numpy(dtype=float)

valid = (
    np.isfinite(csv_px) & np.isfinite(csv_py) &
    np.isfinite(csv_pz) & np.isfinite(csv_times) &
    (np.abs(csv_px) < 100) & (np.abs(csv_py) < 100) & (np.abs(csv_pz) < 100)
)
csv_times = csv_times[valid] - csv_times[valid][0]
csv_px    = csv_px[valid]
csv_py    = csv_py[valid]
csv_pz    = csv_pz[valid]

print(f"JSON: {len(times)} samples  t=[{times[0]:.2f}, {times[-1]:.2f}]s")
print(f"CSV:  {len(csv_times)} samples  t=[{csv_times[0]:.2f}, {csv_times[-1]:.2f}]s")

# ── Align JSON PositionX min → df_short min ───────────────────
json_px_min = px.min()
offset      = short_px_min - json_px_min
px_aligned  = px + offset

print(f"\nAlignment:")
print(f"  Short PositionX min: {short_px_min:.6f} m")
print(f"  JSON  PositionX min: {json_px_min:.6f} m")
print(f"  Offset applied     : {offset:.6f} m")
print(f"  JSON range (original): [{px.min():.6f}, {px.max():.6f}]")
print(f"  JSON range (aligned) : [{px_aligned.min():.6f}, {px_aligned.max():.6f}]")

# ── Plot JSON aligned ─────────────────────────────────────────
fig, ax = plot_simulation_data(
    data_y={
        'PositionX (aligned)': px_aligned,
        'PositionY':           py,
        'PositionZ':           pz,
    },
    data_x=times,
    title='Task Space Position — JSON (PositionX aligned to CSV min)',
    y_label='Position (m)',
    x_label='Time (s)',
    figsize=(14, 6)
)
plt.tight_layout()
plt.show()

# ── Plot CSV ──────────────────────────────────────────────────
fig, ax = plot_simulation_data(
    data_y={
        'PositionX': csv_px,
        'PositionY': csv_py,
        'PositionZ': csv_pz,
    },
    data_x=csv_times,
    title='Task Space Position — CSV',
    y_label='Position (m)',
    x_label='Time (s)',
    figsize=(14, 6)
)
plt.tight_layout()
plt.show()

# ── X only comparison ─────────────────────────────────────────
fig, ax = plot_simulation_data(
    data_y={
        'JSON PositionX (aligned)': px_aligned,
        'CSV  PositionX':           np.interp(times, csv_times, csv_px),
    },
    data_x=times,
    title='PositionX — JSON (aligned) vs CSV  [both minima match]',
    y_label='Position (m)',
    x_label='Time (s)',
    figsize=(14, 6)
)

# print the lowst points for both after alignment

csv_min_idx  = np.argmin(csv_px)
json_min_idx = np.argmin(px_aligned)
print(f"\nAfter alignment:")
print(f"  CSV  PositionX min : {csv_px[csv_min_idx]:.6f} m at t={csv_times[csv_min_idx]:.3f}s")
print(f"  JSON PositionX min : {px_aligned[json_min_idx]:.6f} m at t={times[json_min_idx]:.3f}s")

plt.tight_layout()
plt.show()