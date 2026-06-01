import mujoco
import mujoco.viewer
import numpy as np
import pandas as pd
from Models.Plot import Plot, Series
from Models.Plotters.LivePlotter import LivePlotter
from CERNTrajectoryPlanner import CERNTrajectoryPlanner
from pathlib import Path
from datetime import datetime
import time
import sys
import json

# ── Import Jacobian + FT sensor dataframes ────────────────────
from Constants.Jsonframes import df_jacobian, df_ft_sensor
from Models.Optimization.OptimizationHelpers import get_joint_addresses
from Models.Optimization.TrajectoryBuilder import build_trajectory_df

EXECUTOR_DIR = Path(__file__).parent
sys.path.insert(0, str(EXECUTOR_DIR))

Path(EXECUTOR_DIR / "SimulationData").mkdir(parents=True, exist_ok=True)

# ── 1. Load model ─────────────────────────────────────────────
model = mujoco.MjModel.from_xml_path(str(EXECUTOR_DIR / "custom_scene_visualizer.xml"))
data  = mujoco.MjData(model)

# ── 2. Load JSON trajectory ───────────────────────────────────
json_path = EXECUTOR_DIR / "KinovaJaco2Simulation/Data/FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json"
with open(json_path, "r") as f:
    raw_data = json.load(f)

rows = []
for entry in raw_data:
    jp  = entry.get("JointPositions",    {})
    tp  = entry.get("TaskPose",          {})
    jft = entry.get("JointForceTorques", {})
    tw  = entry.get("TaskWrench",        {})
    row = {"TimeSeconds": entry["TimeSeconds"]}

    if jp.get("code") == 200 and jp.get("value"):
        for i, val in enumerate(jp["value"]): row[f"Joint{i+1}Position"] = val

    if tp.get("code") == 200 and tp.get("value"):
        pos = tp["value"].get("Position", [0, 0, 0])
        row["PositionX"] = pos[0]; row["PositionY"] = pos[1]; row["PositionZ"] = pos[2]

    if jft.get("code") == 200 and jft.get("value"):
        for i, val in enumerate(jft["value"]): row[f"Joint{i+1}Torque"] = val

    if tw.get("code") == 200 and tw.get("value"):
        v = tw["value"]
        row["TaskWrenchFx"] = v[0]; row["TaskWrenchFy"] = v[1]; row["TaskWrenchFz"] = v[2]

    rows.append(row)

df_real       = pd.DataFrame(rows).fillna(0.0)
# Compute PositionX_aligned = -(PositionX - PositionX[0])  (mirrors TrajectoryBuilder)
df_real['PositionX_aligned']     = -(df_real['PositionX'] - df_real['PositionX'].iloc[0])
df_real['PositionX_aligned_neg'] = -df_real['PositionX_aligned']   # = PositionX - PositionX[0]  (sent to actuator, matches SimulationRunner ref_position_z)
df_real_times = df_real["TimeSeconds"].to_numpy()
print(f"Loaded {len(df_real)} rows  ({df_real_times[0]:.2f}s → {df_real_times[-1]:.2f}s)")

# ── 3. Interpolate Jacobian + FT sensor onto trajectory times ─
df_real['JacobianFz_raw'] = np.interp(df_real['TimeSeconds'].values, df_jacobian['time'].values, df_jacobian['fz_raw'].values)
df_real['JacobianFz_gc']  = np.interp(df_real['TimeSeconds'].values, df_jacobian['time'].values, df_jacobian['fz_gc'].values)
df_real['FTSensorFz_raw'] = np.interp(df_real['TimeSeconds'].values, df_ft_sensor['time'].values, df_ft_sensor['fz_raw'].values)
df_real['FTSensorFz_gc']  = np.interp(df_real['TimeSeconds'].values, df_ft_sensor['time'].values, df_ft_sensor['fz_gc'].values)

print(f"Jacobian  Fz GC : [{df_real['JacobianFz_gc'].min():.3f}, {df_real['JacobianFz_gc'].max():.3f}] N")
print(f"FT Sensor Fz GC : [{df_real['FTSensorFz_gc'].min():.3f}, {df_real['FTSensorFz_gc'].max():.3f}] N")

# ── 3b. Load optimizer GT dataset for offline comparison ───────────
df_opt = build_trajectory_df(plot=False)
df_opt['TimeSeconds']         = df_opt['TimeSeconds'] - df_opt['TimeSeconds'].iloc[0]
df_opt['PositionX_aligned_neg'] = -df_opt['PositionX_aligned']
# Zero source rotation at start (same convention as simulation loop)
_src_col = 'Source_RotY_rel_EE' if 'Source_RotY_rel_EE' in df_opt.columns else 'Source_RotY'
df_opt['Source_RotY_zeroed'] = df_opt[_src_col] - df_opt[_src_col].iloc[0]
df_opt_times = df_opt['TimeSeconds'].to_numpy()
print(f'Real dataset: {len(df_opt)} rows  (0.00s → {df_opt_times[-1]:.2f}s)')



# ── 4. Actuator IDs ───────────────────────────────────────────
USE_POSITION_CONTROL = True   # True = position control, False = force/torque control

if USE_POSITION_CONTROL:
    actuator_mapping = {
        'EE_Rotary_Actuator': 'Joint6Position',
        'EE_Linear_Actuator': 'PositionX_aligned_neg',   # mirrors SimulationRunner: ref = -PositionX_aligned
    }
else:
    actuator_mapping = {
        'EE_Rotary_Force_Actuator': 'Joint6Torque',
    }

pos_linear_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Actuator')
pos_rotary_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Actuator')
force_linear_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')
force_rotary_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')

if USE_POSITION_CONTROL:
    # Disable force actuators
    model.actuator_gear[force_linear_id, 0] = 0.0
    model.actuator_gear[force_rotary_id, 0] = 0.0
else:
    # Disable position actuators, enable force actuators
    model.actuator_gainprm[pos_linear_id, 0] = 0
    model.actuator_gainprm[pos_rotary_id, 0] = 0
    model.actuator_biasprm[pos_linear_id, :] = 0
    model.actuator_biasprm[pos_rotary_id, :] = 0
    model.actuator_gear[force_linear_id, 0]  = 1.0
    model.actuator_gear[force_rotary_id, 0]  = 1.0

# ── 5. Executor ───────────────────────────────────────────────
executor = CERNTrajectoryPlanner(
    model=model, data=data,
    trajectory_df=df_real.copy(),
    actuator_column_mapping=actuator_mapping,
    time_scale=1.0, realtime=False
)

# ── 6. Sensor IDs ─────────────────────────────────────────────
sensor_force_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_Force_Sensor')
if sensor_force_id == -1:
    raise RuntimeError("EE_Force_Sensor not found in custom.xml")
f_adr = model.sensor_adr[sensor_force_id]
print(f"✓ Force sensor adr={f_adr}")

source_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Source_group')

# ── 7. Reset ──────────────────────────────────────────────────
rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr = get_joint_addresses(model)

mujoco.mj_resetData(model, data)
data.qpos[rot_qpos_adr] = df_real.iloc[0]['Joint6Position']
data.qpos[lin_qpos_adr] = df_real.iloc[0]['PositionX_aligned']   # = 0.0 (zeroed at start)
data.qvel[rot_dof_adr]  = 0.0
data.qvel[lin_dof_adr]  = 0.0
mujoco.mj_forward(model, data)

WARMUP_SECONDS = 3.0
WARMUP_STEPS = int(WARMUP_SECONDS / model.opt.timestep)
data.ctrl[pos_rotary_id] = float(df_real.iloc[0]['Joint6Position'])
data.ctrl[pos_linear_id] = float(df_real.iloc[0]['PositionX_aligned_neg'])
print(f"Running {WARMUP_STEPS} warmup steps ({WARMUP_SECONDS:.1f} s)…")
for _ in range(WARMUP_STEPS):
    mujoco.mj_step(model, data)
data.time = 0.0  # reset clock so plot x-axis starts at 0
print(f"✓ Warmup done. EE_Rotary_Joint = {np.rad2deg(data.qpos[rot_qpos_adr]):.2f}°  "
      f"EE_Linear_Joint = {data.qpos[lin_qpos_adr]*1000:.2f} mm")

executor.reset()

# ── 8. Plotter ────────────────────────────────────────────────
plotter = LivePlotter(
    plots=[
        Plot(
            label='Joint6 Ground Truth',
            ylabel='Joint6 Position (rad)', color='b', linestyle='-',
            title='Joint6: Ground Truth vs Simulated',
            extra_series=[Series('Joint6 Simulated', color='b', linestyle='--')],
        ),
        Plot(
            label='Position Z Ground Truth',
            ylabel='Position Z (m)', color='r', linestyle='-',
            title='Position Z: Ground Truth vs Simulated',
            extra_series=[Series('Position Z Simulated', color='r', linestyle='--')],
        ),
        Plot(
            label='Jacobian Fz GC (→ actuator)',
            ylabel='Force Z [N]', color='#e74c3c', linestyle='-',
            title='Fz GC: Jacobian vs FT Sensor vs Sim Sensor',
            extra_series=[
                Series('FT Sensor Fz GC (real)', color='#3498db', linestyle='--'),
                Series('Sim Sensor Fz',           color='#2ecc71', linestyle=':'),  # ← add this
            ],
        ),
        Plot(
            label='Jacobian Fz Raw',
            ylabel='Force Z [N]', color='#e74c3c', linestyle='-',
            title='Fz Raw (no GC): Jacobian vs FT Sensor',
            extra_series=[
                Series('FT Sensor Fz Raw', color='#3498db', linestyle='--'),
            ],
        ),
        Plot(
            label='Source Rot Y (unwrapped)',
            ylabel='Rotation (deg)', color='#9b59b6', linestyle='-',
            title='Source Orientation Y (unwrapped, relative to initial)',
        ),
    ],
    cols=2, title='Live Simulation', update_interval=400,
)

# ── Unwrap state ──────────────────────────────────────────────
_prev_rot_raw  = np.array([None, None, None])
_rot_unwrapped = np.zeros(3)
_rot_initial   = None

# ── History for offline plots ─────────────────────────────────
_hist_t       = []
_hist_gt_j6   = []
_hist_sim_j6  = []
_hist_gt_pz   = []
_hist_sim_pz  = []
_hist_src_rot = []

# ── 9. Run ───────────────────────────────────────────────────
paused = False

def key_callback(keycode):
    global paused
    if keycode == ord('P'):
        paused = not paused
        print(f"{'[PAUSED]' if paused else '[RESUMED]'} at sim time {data.time:.3f}s")

_wall_start = time.perf_counter()

print("  [P] to pause/unpause")
with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0, 0, 0.5]
    viewer.cam.distance  = 2.0
    viewer.cam.azimuth   = 90
    viewer.cam.elevation = -20

    while viewer.is_running():
        if paused:
            viewer.sync()
            time.sleep(0.01)
            continue

        still_running = executor.step(realtime=False)
        if not still_running:
            break

        # ── Read joint state BEFORE physics step (matches SimulationRunner convention) ──
        sim_j6 = data.qpos[rot_qpos_adr]
        sim_pz = data.qpos[lin_qpos_adr]

        mujoco.mj_step(model, data)

        current_time = df_real_times[0] + (executor.current_step * model.opt.timestep)
        closest_idx  = np.argmin(np.abs(df_real_times - current_time))
        real_row     = df_real.iloc[closest_idx]

        # ── Send Jacobian GC force → linear actuator ──────────
        f_linear = float(real_row['JacobianFz_gc'])
        if not USE_POSITION_CONTROL:
            data.ctrl[force_linear_id] = f_linear

        # ── Read sensor / GT outputs (after step) ─────────────
        sim_fz       = data.sensordata[f_adr + 2]
        ft_fz_gc     = float(real_row['FTSensorFz_gc'])
        jac_fz_raw   = float(real_row['JacobianFz_raw'])
        ft_fz_raw    = float(real_row['FTSensorFz_raw'])
        gt_j6        = float(real_row['Joint6Position'])
        gt_pz        = float(real_row['PositionX_aligned_neg'])   # matches ref sent to actuator
        pos_error    = gt_pz - sim_pz
        rot_error    = gt_j6 - sim_j6

        if executor.current_step % 500 == 0:
            wall_elapsed = time.perf_counter() - _wall_start
            realtime_factor = data.time / wall_elapsed if wall_elapsed > 0 else 0.0
            print(f"Step {executor.current_step:5d} | "
                  f"sim={data.time:.2f}s  wall={wall_elapsed:.1f}s  RTF={realtime_factor:.2f}x | "
                  f"Jacobian GC: {f_linear:+.4f} N | "
                  f"FT Sensor GC: {ft_fz_gc:+.4f} N | "
                  f"Sim sensor: {sim_fz:+.4f} N")

        if executor.current_step % 100 == 0:
            viewer.sync()

        # ── Plot ──────────────────────────────────────────────
        t = data.time
        plotter.append(0, t, gt_j6)
        plotter.append(0, t, sim_j6,     series_index=1)
        plotter.append(1, t, gt_pz)
        plotter.append(1, t, sim_pz,     series_index=1)
        plotter.append(2, t, f_linear)                    # Jacobian GC → actuator
        plotter.append(2, t, ft_fz_gc,   series_index=1) # Real FT sensor GC
        plotter.append(2, t, sim_fz,     series_index=2) # Sim sensor output
        plotter.append(3, t, f_linear)                  # ← was jac_fz_raw, now GC
        plotter.append(3, t, ft_fz_gc,   series_index=1) # ← was ft_fz_raw, now GC

        # ── Source orientation ────────────────────────────────
        if source_body_id != -1:
            xmat    = data.xmat[source_body_id].reshape(3, 3)
            rot_raw = np.degrees(np.array([
                np.arctan2( xmat[2,1], xmat[2,2]),
                np.arctan2(-xmat[2,0], np.sqrt(xmat[2,1]**2 + xmat[2,2]**2)),
                np.arctan2( xmat[1,0], xmat[0,0]),
            ]))
            for i in range(3):
                if _prev_rot_raw[i] is None:
                    _rot_unwrapped[i] = rot_raw[i]
                else:
                    diff = (rot_raw[i] - _prev_rot_raw[i] + 180) % 360 - 180
                    _rot_unwrapped[i] += diff
            _prev_rot_raw = rot_raw.copy()
            if _rot_initial is None:
                _rot_initial = _rot_unwrapped.copy()
            plotter.append(4, t, -(_rot_unwrapped[1] - _rot_initial[1]))

        # ── Accumulate history ────────────────────────────────
        _hist_t.append(t)
        _hist_gt_j6.append(gt_j6)
        _hist_sim_j6.append(float(sim_j6))
        _hist_gt_pz.append(gt_pz)
        _hist_sim_pz.append(float(sim_pz))
        if _rot_initial is not None:
            _hist_src_rot.append(-(_rot_unwrapped[1] - _rot_initial[1]))
        else:
            _hist_src_rot.append(0.0)

        plotter.render(executor.current_step)

    plotter.finalize()

executor.save_logger_data()

# ── 10. Save comparison figure ────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if len(_hist_t) > 0:
    t_arr      = np.array(_hist_t)
    gt_j6_arr  = np.array(_hist_gt_j6)
    sim_j6_arr = np.array(_hist_sim_j6)
    gt_pz_arr  = np.array(_hist_gt_pz)
    sim_pz_arr = np.array(_hist_sim_pz)
    src_arr    = np.array(_hist_src_rot)

    err_pz  = gt_pz_arr  - sim_pz_arr
    err_j6  = gt_j6_arr  - sim_j6_arr

    # ── Interpolate real dataset onto simulation time axis ─────
    opt_src = np.interp(t_arr, df_opt_times, df_opt['Source_RotY_zeroed'].to_numpy())

    err_src = opt_src - src_arr

    # ── RMSE and max errors ──────────────────────────────────────
    rmse_pz_ref = np.sqrt(np.mean(err_pz**2))  * 1000   # mm
    max_pz_ref  = np.max(np.abs(err_pz))       * 1000

    rmse_j6_ref = np.degrees(np.sqrt(np.mean(err_j6**2)))
    max_j6_ref  = np.degrees(np.max(np.abs(err_j6)))

    rmse_src = np.sqrt(np.mean(err_src**2))
    max_src  = np.max(np.abs(err_src))

    print('\n── Error Metrics ──────────────────────────────────────')
    print(f'Linear  pos  (vs reference) : RMSE={rmse_pz_ref:7.3f} mm   Max={max_pz_ref:7.3f} mm')
    print(f'Joint 6 pos  (vs reference) : RMSE={rmse_j6_ref:7.3f} °    Max={max_j6_ref:7.3f} °')
    print(f'Source rot Y (vs real)      : RMSE={rmse_src:7.3f} °    Max={max_src:7.3f} °')
    print('────────────────────────────────────────────────────────')

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    fig.suptitle('Simulation: Tracked vs Reference', fontsize=14, fontweight='bold')

    # ── Linear position ───────────────────────────────────────
    axes[0, 0].plot(t_arr, gt_pz_arr,  color='black',     lw=1.5, ls='--', label='Reference')
    axes[0, 0].plot(t_arr, sim_pz_arr, color='tab:blue',   lw=1,            label='Simulated')
    axes[0, 0].set_title('Linear Position'); axes[0, 0].set_ylabel('Position [m]')
    axes[0, 0].legend(); axes[0, 0].grid(True)

    axes[0, 1].plot(t_arr, err_pz * 1000, color='black', lw=1, label='vs reference')
    axes[0, 1].axhline(0, color='grey', lw=0.5, ls='--')
    axes[0, 1].set_title('Linear Error'); axes[0, 1].set_ylabel('Error [mm]')
    axes[0, 1].legend(); axes[0, 1].grid(True)
    axes[0, 1].text(0.02, 0.97,
        f'RMSE: {rmse_pz_ref:.2f} mm  Max: {max_pz_ref:.2f} mm',
        transform=axes[0,1].transAxes, va='top', fontsize=8,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

    # ── Rotary position ───────────────────────────────────────
    axes[1, 0].plot(t_arr, np.rad2deg(gt_j6_arr),  color='black',     lw=1.5, ls='--', label='Reference')
    axes[1, 0].plot(t_arr, np.rad2deg(sim_j6_arr), color='tab:blue',   lw=1,            label='Simulated')
    axes[1, 0].set_title('Joint 6 Position'); axes[1, 0].set_ylabel('Angle [°]')
    axes[1, 0].legend(); axes[1, 0].grid(True)

    axes[1, 1].plot(t_arr, np.rad2deg(err_j6), color='black', lw=1, label='vs reference')
    axes[1, 1].axhline(0, color='grey', lw=0.5, ls='--')
    axes[1, 1].set_title('Joint 6 Error'); axes[1, 1].set_ylabel('Error [°]')
    axes[1, 1].legend(); axes[1, 1].grid(True)
    axes[1, 1].text(0.02, 0.97,
        f'RMSE: {rmse_j6_ref:.3f}°  Max: {max_j6_ref:.3f}°',
        transform=axes[1,1].transAxes, va='top', fontsize=8,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

    # ── Source orientation ────────────────────────────────────
    axes[2, 0].plot(t_arr, opt_src, color='black',      lw=1.5, ls='--', label=f'Real ({_src_col})')
    axes[2, 0].plot(t_arr, src_arr, color='tab:purple',  lw=1,            label='Simulated')
    axes[2, 0].set_title('Source Rotation Y (EE-frame, relative to initial)')
    axes[2, 0].set_ylabel('Rotation [°]'); axes[2, 0].set_xlabel('Time [s]')
    axes[2, 0].legend(); axes[2, 0].grid(True)

    axes[2, 1].plot(t_arr, err_src, color='tab:purple', lw=1)
    axes[2, 1].axhline(0, color='grey', lw=0.5, ls='--')
    axes[2, 1].set_title('Source Rotation Error'); axes[2, 1].set_ylabel('Error [°]')
    axes[2, 1].grid(True)
    axes[2, 1].text(0.02, 0.97,
        f'vs real — RMSE: {rmse_src:.3f}°  Max: {max_src:.3f}°',
        transform=axes[2,1].transAxes, va='top', fontsize=8,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.85))

    for ax in axes.flat:
        ax.set_xlabel('Time [s]')

    fig.tight_layout()
    ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    save_path = EXECUTOR_DIR / f'SimulationData/trajectory_comparison_{ts}.svg'
    fig.savefig(save_path, format='svg')
    plt.close(fig)
    print(f'✓ Saved comparison plot → {save_path}')

print('\n✓ Simulation complete')