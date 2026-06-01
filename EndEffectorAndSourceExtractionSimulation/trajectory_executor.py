import mujoco
import mujoco.viewer
import numpy as np
import pandas as pd
from Models.Loggers.CERNFormatLogger import CERNFormatLogger
from Models.Plot import Plot, Series
from Models.Plotters.LivePlotter import LivePlotter
from CERNTrajectoryPlanner import CERNTrajectoryPlanner
from Models.Loggers.CameraLogger import CameraLogger
from Models.Loggers.CollisionLogger import CollisionLogger
from pathlib import Path
from datetime import datetime
from Constants.Dataframes import (
    df_insertion_and_extraction_position,
    df_insertion_and_extraction_force,
    df_insertion_and_extraction_force_shorter,
    df_insertion_and_extraction_force_gc,
    EXACT_INITIAL_SOURCE_CONTACT_TIME,
    EXACT_INSERTION_TIME
)
from Models.Optimization.TrajectoryBuilder import build_trajectory_df
from Models.Optimization.OptimizationHelpers import get_joint_addresses

EXECUTOR_DIR = Path(__file__).parent
USE_FORCE_CONTROL = False  # Set to False for position control
USE_DIRECT_FORCE = False   # *** NEW: If True, apply forces directly without gains ***

simulation_data_dir = str(EXECUTOR_DIR / "SimulationData")

model = mujoco.MjModel.from_xml_path(str(EXECUTOR_DIR / "custom.xml"))



df_real = pd.read_csv(
    EXECUTOR_DIR / "Sensor_Data/Alejandros/2025-08-13_15-53-56.csv",
    skipinitialspace=True
)
df_real_times = df_real['TimeSeconds'].to_numpy()


# ── Trajectory from JSON (same source as optimizer) ─────────
df = build_trajectory_df()
df['TimeSeconds'] = df['TimeSeconds'] - df['TimeSeconds'].iloc[0]   # zero-start, like optimizer
df['PositionX_aligned_neg'] = -df['PositionX_aligned']   # SimulationRunner uses -PositionX_aligned as ref

# ── Keep CSV-based df for force/torque sensor comparisons ────
df_gc = df_insertion_and_extraction_force_gc.copy()
df_gc['ForceZ_g_compensated'] = -df_gc['ForceZ_g_compensated']   # flip gc z
_df_gc_t0 = df_gc['TimeSeconds'].iloc[0]   # absolute time offset for gc lookup

print(f"Initial data from dataframe:")
print(f"  TimeSeconds: {df['TimeSeconds'].iloc[0]:.3f} s")
print(f"  Joint6Position: {df['Joint6Position'].iloc[0]:.6f} rad")
print(f"  PositionX_aligned: {df['PositionX_aligned'].iloc[0]:.6f} m")
print(f"total min max of df times: {df['TimeSeconds'].min()} to {df['TimeSeconds'].max()}")
data = mujoco.MjData(model)
 
# Generate simulation timestamp (shared by all loggers)
SIMULATION_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# Configuration
if USE_FORCE_CONTROL:
    simulation_speed = 1.0  # 1.0 = real-time (1 ms in CSV = 1 ms in sim)
    
    if USE_DIRECT_FORCE:
        print(f"Using DIRECT FORCE control (no gains) at {simulation_speed}x speed")
    else:
        print(f"Using FORCE control mode with PID gains at {simulation_speed}x speed")
    
    actuator_mapping = {
        'EE_Rotary_Force_Actuator': 'Joint6Torque',
        'EE_Linear_Force_Actuator': 'ForceZ_g_compensated'
    }
    
    # *** DISABLE POSITION ACTUATORS ***
    pos_linear_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Actuator')
    pos_rotary_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Actuator')
    model.actuator_gainprm[pos_linear_id, 0] = 0  # Set kp to 0
    model.actuator_gainprm[pos_rotary_id, 0] = 0  # Set kp to 0
    model.actuator_biasprm[pos_linear_id, :] = 0  # Disable bias
    model.actuator_biasprm[pos_rotary_id, :] = 0  # Disable bias
    
    # *** SET FORCE ACTUATORS TO DIRECT MODE (NO GAINS) ***
    if USE_DIRECT_FORCE:
        force_linear_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')
        force_rotary_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
        
        # *** REMOVE THESE LINES - they disable force application ***
        # model.actuator_gainprm[force_linear_id, 0] = 0  # ❌ DON'T DO THIS
        # model.actuator_gainprm[force_rotary_id, 0] = 0  # ❌ DON'T DO THIS
        # model.actuator_biasprm[force_linear_id, :] = 0  
        # model.actuator_biasprm[force_rotary_id, :] = 0
        
        # *** INSTEAD: Set gear=1 for direct force mapping ***
        model.actuator_gear[force_linear_id, 0] = 1.0  # 1:1 force mapping
        model.actuator_gear[force_rotary_id, 0] = 1.0  # 1:1 torque mapping
        
        print(f"Force actuators configured for DIRECT control (gear=1.0)")
        print(f"  Linear: gear={model.actuator_gear[force_linear_id, 0]}")
        print(f"  Rotary: gear={model.actuator_gear[force_rotary_id, 0]}")
else:
    simulation_speed = 1  # 0.1 = 10x slower (10 ms in CSV = 1 ms in sim)
    print(f"Using POSITION control mode at {1/simulation_speed:.1f}x slower than real-time")
    actuator_mapping = {
        'EE_Rotary_Actuator': 'Joint6Position',
        'EE_Linear_Actuator': 'PositionX_aligned_neg'   # negated to match SimulationRunner convention
    }
    # Disable force actuators by setting their gear to 0
    force_linear_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')
    force_rotary_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
    model.actuator_gear[force_linear_id, 0] = 0  # Set gear to 0
    model.actuator_gear[force_rotary_id, 0] = 0  # Set gear to 0

# Convert simulation_speed to time_scale
time_scale = simulation_speed

# 3. Create executor
executor = CERNTrajectoryPlanner(
    model=model,
    data=data,
    trajectory_df=df,
    actuator_column_mapping=actuator_mapping,
    time_scale=time_scale,
    realtime=False
)

# Helper function for angle difference (from pose_plots.py)
def angle_difference(angle1, angle2):
    """
    Compute the shortest signed difference between two angles in radians.
    Result is in range [-π, π].
    """
    diff = angle1 - angle2
    return np.arctan2(np.sin(diff), np.cos(diff))

# Initialize loggers
cern_logger = CERNFormatLogger(
    executor.model, 
    executor.data, 
    interval=0.002,
    folder=simulation_data_dir,
    ee_body_name="EE_group",
    simulation_timestamp=SIMULATION_TIMESTAMP
)

camera_logger = CameraLogger(
    executor.model,
    executor.data,
    camera_names=None,
    interval=0.04,
    folder=simulation_data_dir,
    width=1920,
    height=1080,
    save_format="mp4",
    use_sim_time=False,
    target_fps=None,
    visible_geom_groups=[1] 
)
camera_logger.reset()

# Add loggers to the executor
executor.add_loggers([#cern_logger, 
                      #camera_logger
                      ])

# 4. Reset simulation and set initial conditions (same as SimulationRunner._setup_initial_conditions)
mujoco.mj_resetData(model, data)

initial_joint6   = df.iloc[0]['Joint6Position']
initial_positionz = df.iloc[0]['PositionX_aligned']

rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr = get_joint_addresses(model)

data.qpos[rot_qpos_adr] = initial_joint6
data.qpos[lin_qpos_adr] = initial_positionz
data.qvel[rot_dof_adr]  = 0.0
data.qvel[lin_dof_adr]  = 0.0

mujoco.mj_forward(model, data)

print(f"Initial conditions:")
print(f"  Joint6Position  : {np.rad2deg(initial_joint6):.3f}°  ({initial_joint6:.6f} rad)")
print(f"  PositionX_aligned: {initial_positionz:.6f} m")

# Reset executor after setting initial positions
executor.reset()

# Add this before the viewer loop
last_printed_progress = -1
viewer_sync_interval = 100

# Setup live plotting with ERROR tracking + SENSOR DATA
AXES = ['X', 'Y', 'Z']
FORCE_COLORS = ['#e74c3c', '#2ecc71', '#3498db']  # R, G, B per axis
TORQUE_COLORS = ['#e67e22', '#9b59b6', '#1abc9c']

plotter = LivePlotter(
    plots=[
        Plot(
            label='Joint6 Ground Truth',
            ylabel='Joint6 Position (rad)',
            color='b',
            linestyle='-',
            title='Joint6: Ground Truth vs Simulated',
            hline=None,
            extra_series=[Series('Joint6 Simulated', color='b', linestyle='--')],
        ),
        Plot(
            label='Position Z Ground Truth',
            ylabel='Position Z (m)',
            color='r',
            linestyle='-',
            title='Position Z: Ground Truth vs Simulated',
            hline=None,
            extra_series=[Series('Position Z Simulated', color='r', linestyle='--')],
        ),
        Plot(
            label='Source Rot Y (unwrapped)',
            ylabel='Source Rotation (deg)',
            color='#2ecc71',
            linestyle='-',
            title='Source Orientation — Y Axis (Unwrapped, relative to initial)',
            hline=None,
        ),
        Plot(
            label='Source in Cam X',
            ylabel='Position in Camera Frame (m)',
            color='#e74c3c',
            linestyle='-',
            title='Source Position in EE Camera Frame',
            hline=None,
            extra_series=[
                Series('Source in Cam Y', color='#2ecc71', linestyle='-'),
                Series('Source in Cam Z', color='#3498db', linestyle='-'),
            ],
        ),
        Plot(
            label='Source Rot rel. EE (Y)',
            ylabel='Relative Rotation (deg)',
            color='#e67e22',
            linestyle='-',
            title='Source Rotation relative to EE (as seen by camera tracker)',
            hline=None,
        ),
        Plot(
            label='Joint6 Torque GT',
            ylabel='Torque (Nm)',
            color='#9b59b6',
            linestyle='-',
            title='Joint 6 Torque: Ground Truth vs Simulated',
            hline=None,
            extra_series=[Series('Joint6 Torque Sim', color='#9b59b6', linestyle='--')],
        ),
        Plot(
            label='ForceZ GC Ground Truth',
            ylabel='Force Z [N]',
            color='#3498db',
            linestyle='-',
            title='Force Z (Gravity Compensated): Ground Truth vs Simulated',
            hline=None,
            extra_series=[Series('ForceZ Simulated', color='#3498db', linestyle='--')],
        ),
    ],
    cols=2,
    title='Live Simulation: Errors & Sensor Data',
    update_interval=100,
)

# Get sensor IDs
sensor_force_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_Force_Sensor')
sensor_torque_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_Torque_Sensor')

if sensor_force_id == -1 or sensor_torque_id == -1:
    raise RuntimeError("EE_Force_Sensor or EE_Torque_Sensor not found — check custom.xml sensors block")

print(f"✓ Reading force/torque from site 'EE_Force_Torque_Site' (force_id={sensor_force_id}, torque_id={sensor_torque_id})")
sensors_available = True

# Get source body ID
source_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Source_group')
if source_body_id == -1:
    print("⚠ 'Source_group' body not found — source orientation logging disabled")
else:
    print(f"✓ Found Source_group body (id={source_body_id})")

# Get EE group body ID for relative rotation
ee_group_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'EE_group')
if ee_group_body_id == -1:
    print("⚠ 'EE_group' body not found — relative rotation plot disabled")
else:
    print(f"✓ Found EE_group body (id={ee_group_body_id})")

# Get EE Camera body ID
ee_camera_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'EE_Camera')
if ee_camera_body_id == -1:
    print("⚠ 'EE_Camera' body not found — camera-relative source position disabled")
else:
    print(f"✓ Found EE_Camera body (id={ee_camera_body_id})")

# Storage for source orientation log
source_orientation_log = []  # list of (sim_time, rot_z_deg)

# Running unwrap state
_prev_rot_z_raw = None
_rot_z_unwrapped = 0.0

# Running unwrap state for all 3 axes
_prev_rot_raw = np.array([None, None, None])
_rot_unwrapped = np.zeros(3)
_rot_initial = None

# Unwrap state for EE-relative rotation
_prev_rot_rel_raw = None
_rot_rel_unwrapped = 0.0
_rot_rel_initial = None

# 5. Run simulation with interactive viewer
with mujoco.viewer.launch_passive(model, data) as viewer:
    # Configure visualization options
    model.vis.scale.contactwidth = 0.005
    model.vis.scale.contactheight = 0.01
    model.vis.scale.forcewidth = 0.01
    model.vis.scale.constraint = 0.01
    
    # Set camera pose
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0, 0, 0.5]
    viewer.cam.distance = 2.0
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20
    
    while viewer.is_running():
        # Step trajectory FIRST (sets actuator controls), matching SimulationRunner order
        still_running = executor.step(realtime=False)
        
        # Check if trajectory is complete
        if not still_running:
            print("Trajectory execution complete!")
            break
        
        # Then step physics with those controls applied
        mujoco.mj_step(model, data)
        
        # Sync viewer less frequently for speed
        if executor.current_step % viewer_sync_interval == 0:
            viewer.sync()
        
        # Optional: print progress
        progress = executor.get_progress()
        current_progress_bucket = int(progress * 100)
        
        if current_progress_bucket != last_printed_progress:
            setpoint = executor.get_current_setpoint()
            elapsed_real = executor.get_elapsed_real_time()
            speed_ratio = executor.get_speed_ratio()
            
            if setpoint:
                setpoint_str = " | ".join([f"{name}: {value:.3f}" for name, value in setpoint.items()])
                print(f"Progress: {progress*100:.1f}% | Sim: {data.time:.3f}s | Real: {elapsed_real:.1f}s | Speed: {speed_ratio:.2f}x | {setpoint_str} | step {executor.current_step}/{executor.total_steps}")
                last_printed_progress = current_progress_bucket

        # Get reference (target) values from the current setpoint
        setpoint = executor.get_current_setpoint()
        if setpoint:
            # For force control: compare positions (we command forces but measure position tracking)
            # Get reference positions from the original dataframe
            current_time_csv = df['TimeSeconds'].iloc[0] + (executor.current_step * model.opt.timestep)
            
            # Find closest reference data point
            time_diffs = np.abs(df['TimeSeconds'] - current_time_csv)
            closest_idx = time_diffs.argmin()
            
            # Reference positions from dataframe (negated to match SimulationRunner convention)
            ground_truth_joint6 = df.iloc[closest_idx]['Joint6Position']
            ground_truth_position_z = df.iloc[closest_idx]['PositionX_aligned_neg']
            
            # Simulated values using correct qpos addresses
            simulated_joint6 = data.qpos[rot_qpos_adr]
            simulated_position_z = data.qpos[lin_qpos_adr]
            
            # Compute errors (ground_truth - simulated)
            joint6_error = ground_truth_joint6 - simulated_joint6
            position_z_error = ground_truth_position_z - simulated_position_z

            # Read force/torque from EE_Force_Torque_Site
            f_adr = model.sensor_adr[sensor_force_id]
            t_adr = model.sensor_adr[sensor_torque_id]
            force_xyz  = data.sensordata[f_adr : f_adr + 3].tolist()
            torque_xyz = data.sensordata[t_adr : t_adr + 3].tolist()

            # Look up closest real sensor data row by simulation time (from CSV df_gc)
            gc_abs_time = _df_gc_t0 + data.time
            gc_idx = np.abs(df_gc['TimeSeconds'] - gc_abs_time).argmin()
            gc_row = df_gc.iloc[gc_idx]
            real_force_xyz  = [gc_row['ForceX_g_compensated'], gc_row['ForceY_g_compensated'], gc_row['ForceZ_g_compensated']]
            real_torque_xyz = [gc_row['SensorTorqueX'],        gc_row['SensorTorqueY'],        gc_row['SensorTorqueZ']]

            # Collect data and update live plots
            # series 0 = reference, series 1 = actual
            plotter.append(0, data.time, ground_truth_joint6)
            plotter.append(0, data.time, simulated_joint6, series_index=1)
            plotter.append(1, data.time, ground_truth_position_z)
            plotter.append(1, data.time, simulated_position_z, series_index=1)

            # ── Joint 6 torque ────────────────────────────────
            gt_torque6    = df.iloc[closest_idx]['Joint6Torque']
            rotary_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
            sim_torque6   = data.actuator_force[rotary_act_id]

            plotter.append(5, data.time, gt_torque6)
            plotter.append(5, data.time, sim_torque6, series_index=1)

            # ── Force Z GC ────────────────────────────────────
            gt_ForceZ_g_compensated  = -gc_row['ForceZ_g_compensated']   # undo flip
            sim_ForceZ_g_compensated =  data.sensordata[f_adr + 2]

            plotter.append(6, data.time, gt_ForceZ_g_compensated)
            plotter.append(6, data.time, sim_ForceZ_g_compensated, series_index=1)

            plotter.render(executor.current_step)
        
        if source_body_id != -1:
            xmat_source = data.xmat[source_body_id].reshape(3, 3)

            # ── World-frame Y rotation (unwrapped, relative to initial) ──
            rot_raw = np.degrees(np.array([
                np.arctan2( xmat_source[2, 1], xmat_source[2, 2]),
                np.arctan2(-xmat_source[2, 0], np.sqrt(xmat_source[2, 1]**2 + xmat_source[2, 2]**2)),
                np.arctan2( xmat_source[1, 0], xmat_source[0, 0]),
            ]))
            for i in range(3):
                if _prev_rot_raw[i] is None:
                    _rot_unwrapped[i] = rot_raw[i]
                else:
                    diff = rot_raw[i] - _prev_rot_raw[i]
                    diff = (diff + 180.0) % 360.0 - 180.0
                    _rot_unwrapped[i] += diff
            _prev_rot_raw = rot_raw.copy()

            if _rot_initial is None:
                _rot_initial = _rot_unwrapped.copy()
                print(f"✓ Source initial orientation: X={_rot_initial[0]:.2f}° Y={_rot_initial[1]:.2f}° Z={_rot_initial[2]:.2f}°")

            _rot_relative = _rot_unwrapped - _rot_initial
            source_orientation_log.append((data.time, *_rot_relative))
            plotter.append(2, data.time, _rot_relative[1])   # Y only

            # ── Source rotation relative to EE frame ──────────────────
            # This mirrors what the camera tracker sees: source angle minus EE angle
            if ee_group_body_id != -1:
                xmat_ee = data.xmat[ee_group_body_id].reshape(3, 3)

                # R_rel = R_EE^T @ R_source  →  source orientation in EE local frame
                R_rel = xmat_ee.T @ xmat_source

                # Extract Y-axis rotation (pitch) from relative rotation matrix
                rot_rel_raw = np.degrees(
                    np.arctan2(-R_rel[2, 0], np.sqrt(R_rel[2, 1]**2 + R_rel[2, 2]**2))
                )

                # Incremental unwrap
                if _prev_rot_rel_raw is None:
                    _rot_rel_unwrapped = rot_rel_raw
                else:
                    diff = rot_rel_raw - _prev_rot_rel_raw
                    diff = (diff + 180.0) % 360.0 - 180.0
                    _rot_rel_unwrapped += diff
                _prev_rot_rel_raw = rot_rel_raw

                # Store initial and compute relative
                if _rot_rel_initial is None:
                    _rot_rel_initial = _rot_rel_unwrapped
                    print(f"✓ Source-EE relative initial rotation: {_rot_rel_initial:.2f}°")

                _rot_rel_to_initial = _rot_rel_unwrapped - _rot_rel_initial
                plotter.append(4, data.time, _rot_rel_to_initial)

            # ── Source position in EE Camera frame ───────────────────
            if ee_camera_body_id != -1:
                source_world_pos = data.xpos[source_body_id].copy()
                cam_world_pos    = data.xpos[ee_camera_body_id].copy()
                cam_world_rot    = data.xmat[ee_camera_body_id].reshape(3, 3)
                vec_world = source_world_pos - cam_world_pos
                vec_cam   = cam_world_rot.T @ vec_world
                plotter.append(3, data.time, vec_cam[0])
                plotter.append(3, data.time, vec_cam[1], series_index=1)
                plotter.append(3, data.time, vec_cam[2], series_index=2)

    plotter.finalize()

# Save logger data
executor.save_logger_data()

# After plotter.finalize(), save the source orientation log
import csv
source_log_path = Path(simulation_data_dir) / f"source_orientation_{SIMULATION_TIMESTAMP}.csv"
with open(source_log_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['TimeSeconds', 'SourceRotX_deg', 'SourceRotY_deg', 'SourceRotZ_deg'])
    writer.writerows(source_orientation_log)
print(f"✓ Source orientation log saved to: {source_log_path}")

# Print final statistics
print("\n" + "="*60)
print("SIMULATION COMPLETE - FINAL STATISTICS")
print("="*60)
joint6_ground_truth = plotter._y_data[0][0]
joint6_simulated    = plotter._y_data[0][1]
joint6_errors = [r - a for r, a in zip(joint6_ground_truth, joint6_simulated)]

pos_ground_truth = plotter._y_data[1][0]
pos_simulated    = plotter._y_data[1][1]
position_z_errors = [r - a for r, a in zip(pos_ground_truth, pos_simulated)]

if joint6_errors:
    print(f"Joint6 Error:")
    print(f"  Max: {np.max(np.abs(joint6_errors)):.6f} rad ({np.max(np.abs(joint6_errors))*180/np.pi:.2f}°)")
    print(f"  RMS: {np.sqrt(np.mean(np.array(joint6_errors)**2)):.6f} rad ({np.sqrt(np.mean(np.array(joint6_errors)**2))*180/np.pi:.2f}°)")
    print(f"  Mean: {np.mean(np.abs(joint6_errors)):.6f} rad ({np.mean(np.abs(joint6_errors))*180/np.pi:.2f}°)")

if position_z_errors:
    print(f"\nPosition Y Error:")
    print(f"  Max: {np.max(np.abs(position_z_errors))*1000:.3f} mm")
    print(f"  RMS: {np.sqrt(np.mean(np.array(position_z_errors)**2))*1000:.3f} mm")
    print(f"  Mean: {np.mean(np.abs(position_z_errors))*1000:.3f} mm")
print("="*60)

# ── Final comparison plot (simulated vs reference) ─────────────
import matplotlib.pyplot as plt

t_rot  = np.array(plotter._x_data[0][0])
j6_ref = np.array(plotter._y_data[0][0])
j6_sim = np.array(plotter._y_data[0][1])

t_lin   = np.array(plotter._x_data[1][0])
pos_ref = np.array(plotter._y_data[1][0])
pos_sim = np.array(plotter._y_data[1][1])

t_src   = np.array(plotter._x_data[2][0])
src_rot = np.array(plotter._y_data[2][0])

n_rot = min(len(t_rot), len(j6_ref), len(j6_sim))
n_lin = min(len(t_lin), len(pos_ref), len(pos_sim))

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle("Simulated vs Reference Trajectory", fontsize=14, fontweight="bold")

# ── Rotary (Joint 6) ──────────────────────────────────────────
axes[0, 0].plot(t_rot[:n_rot], np.rad2deg(j6_ref[:n_rot]),  color="black",    lw=1.5, ls="--", label="Reference")
axes[0, 0].plot(t_rot[:n_rot], np.rad2deg(j6_sim[:n_rot]),  color="tab:blue", lw=1,   label="Simulated")
axes[0, 0].set_title("Rotary Position (Joint 6)")
axes[0, 0].set_ylabel("Angle [°]")
axes[0, 0].legend(); axes[0, 0].grid(True)

err_rot = np.rad2deg(j6_ref[:n_rot] - j6_sim[:n_rot])
axes[0, 1].plot(t_rot[:n_rot], err_rot, color="tab:red", lw=1, label="Error")
axes[0, 1].axhline(0, color="black", lw=0.5, ls="--")
axes[0, 1].set_title(f"Rotary Error  (RMSE: {np.sqrt(np.mean(err_rot**2)):.2f}°)")
axes[0, 1].set_ylabel("Error [°]")
axes[0, 1].legend(); axes[0, 1].grid(True)

# ── Linear position ───────────────────────────────────────────
axes[1, 0].plot(t_lin[:n_lin], pos_ref[:n_lin] * 1000,  color="black",      lw=1.5, ls="--", label="Reference")
axes[1, 0].plot(t_lin[:n_lin], pos_sim[:n_lin] * 1000,  color="tab:orange", lw=1,   label="Simulated")
axes[1, 0].set_title("Linear Position")
axes[1, 0].set_ylabel("Position [mm]")
axes[1, 0].legend(); axes[1, 0].grid(True)

err_lin = (pos_ref[:n_lin] - pos_sim[:n_lin]) * 1000
axes[1, 1].plot(t_lin[:n_lin], err_lin, color="tab:red", lw=1, label="Error")
axes[1, 1].axhline(0, color="black", lw=0.5, ls="--")
axes[1, 1].set_title(f"Linear Error  (RMSE: {np.sqrt(np.mean(err_lin**2)):.3f} mm)")
axes[1, 1].set_ylabel("Error [mm]")
axes[1, 1].legend(); axes[1, 1].grid(True)

# ── Source rotation Y ─────────────────────────────────────────
axes[2, 0].plot(t_src, src_rot, color="tab:green", lw=1, label="Source Rot Y (sim)")
axes[2, 0].set_title("Source Rotation Y (relative to initial)")
axes[2, 0].set_ylabel("Rotation [°]")
axes[2, 0].legend(); axes[2, 0].grid(True)
axes[2, 1].set_visible(False)

for ax in axes.flat:
    if ax.get_visible():
        ax.set_xlabel("Time [s]")

fig.tight_layout()
fig.savefig("trajectory_comparison.png", dpi=150)
plt.show()
print("✓ Saved: trajectory_comparison.png")