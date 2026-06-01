import mujoco
import mujoco.viewer
import numpy as np
import json
import time
from pathlib import Path
import math
import sys
import matplotlib.pyplot as plt
# Add parent directory to path for CameraLogger
sys.path.append(str(Path(__file__).parent.parent.parent))
from Models.Loggers.CameraLogger import CameraLogger
from Models.Loggers.CollisionLogger import CollisionLogger
from Models.Optimization.TrajectoryBuilder import build_trajectory_df

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent



cad_offset = math.radians(30)



# Paths
XML_PATH = str(PROJECT_DIR / "TIMArm9DoF" / "scene_empty.xml")
JSON_PATH = str(PROJECT_DIR / "Data" / "FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json")
#FTSensorAndMotionControllerData_2026-03-26_09-37-09-SourceExtraction
# ── Recording config ───────────────────────────────────────
RECORD_VIDEO     = True        # ← set False to disable
LOG_DATA         = False         # ← set False to disable data logging
VIDEO_WIDTH      = 1920
VIDEO_HEIGHT     = 1080
VIDEO_FPS        = 10
VIDEO_INTERVAL   = 1/VIDEO_FPS  # seconds between frames

def load_json_trajectory(json_path: str) -> dict:
    """Load and parse the JSON motion controller data."""
    with open(json_path, 'r') as f:
        raw_data = json.load(f)
    
    times = []
    joint_positions = []
    joint_velocities = []
    joint_torques = []
    ft_sensor = []
    task_poses = []
    task_wrenches = []
    
    for entry in raw_data:
        t = entry['TimeSeconds']
        times.append(t)
        
        # Joint positions (6 DOF)
        jp = entry.get('JointPositions', {})
        if jp.get('code') == 200 and 'value' in jp:
            joint_positions.append(jp['value'])
        else:
            # Use previous value or zeros
            joint_positions.append(joint_positions[-1] if joint_positions else [0.0] * 6)
        
        # Joint velocities
        jv = entry.get('JointVelocities', {})
        if jv.get('code') == 200 and 'value' in jv:
            joint_velocities.append(jv['value'])
        else:
            joint_velocities.append([0.0] * 6)
        
        # Joint torques
        jt = entry.get('JointForceTorques', {})
        if jt.get('code') == 200 and 'value' in jt:
            joint_torques.append(jt['value'])
        else:
            joint_torques.append([0.0] * 6)
        
        # FT sensor [fx, fy, fz, tx, ty, tz]
        fts = entry.get('ForceTorqueSensor', {})
        if fts.get('code') == 200 and 'value' in fts:
            ft_sensor.append(fts['value'])
        else:
            ft_sensor.append([0.0] * 6)
        
        # Task pose
        tp = entry.get('TaskPose', {})
        if tp.get('code') == 200 and 'value' in tp:
            pos = tp['value']['Position']
            q = tp['value']['Orientation']['Quaternion']
            task_poses.append({
                'position': pos,
                'quaternion': [q['W'], q['X'], q['Y'], q['Z']]
            })
        else:
            task_poses.append(None)
        
        # Task wrench
        tw = entry.get('TaskWrench', {})
        if tw.get('code') == 200 and 'value' in tw:
            task_wrenches.append(tw['value'])
        else:
            task_wrenches.append([0.0] * 6)
    
    return {
        'times': np.array(times),
        'joint_positions': np.array(joint_positions),
        'joint_velocities': np.array(joint_velocities),
        'joint_torques': np.array(joint_torques),
        'ft_sensor': np.array(ft_sensor),
        'task_poses': task_poses,
        'task_wrenches': np.array(task_wrenches),
    }


def plot_trajectory_data(traj: dict, joint_names: list):
    """Plot the raw trajectory data before simulation starts."""
    import matplotlib.pyplot as plt
    
    times = traj['times'] - traj['times'][0]  # Offset to start at 0
    
    fig, axes = plt.subplots(4, 3, figsize=(18, 14))
    fig.suptitle('Raw Trajectory Data (from JSON)', fontsize=16, fontweight='bold')
    
    # Row 1-2: Joint positions
    for i in range(6):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        ax.plot(times, np.degrees(traj['joint_positions'][:, i]), 'b-', linewidth=1)
        ax.set_title(f'{joint_names[i]}')
        ax.set_ylabel('Angle (°)')
        ax.grid(True, alpha=0.3)
        
        # Show range
        mn = np.degrees(traj['joint_positions'][:, i].min())
        mx = np.degrees(traj['joint_positions'][:, i].max())
        ax.text(0.02, 0.95, f'Range: {mn:.1f}° → {mx:.1f}°', 
                transform=ax.transAxes, fontsize=8, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Row 3: Forces
    axis_labels = ['X', 'Y', 'Z']
    colors = ['#e74c3c', '#2ecc71', '#3498db']
    for i in range(3):
        ax = axes[2, i]
        ax.plot(times, traj['ft_sensor'][:, i], '-', color=colors[i], linewidth=1)
        ax.set_title(f'FT Sensor Force {axis_labels[i]}')
        ax.set_ylabel('Force (N)')
        ax.grid(True, alpha=0.3)
    
    # Row 4: Torques
    for i in range(3):
        ax = axes[3, i]
        ax.plot(times, traj['ft_sensor'][:, i + 3], '-', color=colors[i], linewidth=1)
        ax.set_title(f'FT Sensor Torque {axis_labels[i]}')
        ax.set_ylabel('Torque (Nm)')
        ax.set_xlabel('Time (s)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = SCRIPT_DIR / "kinova_raw_trajectory.png"
    plt.savefig(str(output_path), dpi=150)
    print(f"✓ Saved raw trajectory plot: {output_path}")
    plt.show()


def draw_ft_overlay(viewer, model, data, sensors, ee_site_id, ee_body_id,
                    force_scale=0.002, torque_scale=0.01):

    if ee_site_id >= 0:
        pos = data.site_xpos[ee_site_id].copy()
        rot = data.site_xmat[ee_site_id].reshape(3, 3)
    else:
        pos = data.xpos[ee_body_id].copy()
        rot = data.xmat[ee_body_id].reshape(3, 3)

    force  = np.zeros(3)
    torque = np.zeros(3)
    if 'force' in sensors:
        s = sensors['force']
        force = np.array([data.sensordata[s['adr'] + k] for k in range(3)])
    if 'torque' in sensors:
        s = sensors['torque']
        torque = np.array([data.sensordata[s['adr'] + k] for k in range(3)])

    # force_world  = rot @ force
    # torque_world = rot @ torque

    # # ── Draw force arrow (red) ────────────────────────────
    # force_end = pos + force_world * force_scale
    # viewer.user_scn.ngeom += 1
    # g = viewer.user_scn.geoms[viewer.user_scn.ngeom - 1]
    # mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW,
    #                     np.zeros(3), np.zeros(3), np.zeros(9),
    #                     np.array([1, 0, 0, 0.8], dtype=np.float32))
    # mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.004,   # ← fixed
    #                      pos, force_end)

    # # ── Draw torque arrow (blue) ──────────────────────────
    # torque_end = pos + torque_world * torque_scale
    # viewer.user_scn.ngeom += 1
    # g = viewer.user_scn.geoms[viewer.user_scn.ngeom - 1]
    # mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW,
    #                     np.zeros(3), np.zeros(3), np.zeros(9),
    #                     np.array([0, 0.3, 1, 0.8], dtype=np.float32))
    # mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.004,   # ← fixed
    #                      pos, torque_end)

def main():
    print("=" * 60)
    print("KINOVA JACO2 TRAJECTORY TRACKER")
    print("=" * 60)
    
    # Load model
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    print(f"✓ Loaded model: {XML_PATH}")
    print(f"  Timestep: {model.opt.timestep} s")
    
    # Load trajectory
    traj = load_json_trajectory(JSON_PATH)
    n_points = len(traj['times'])
    duration = traj['times'][-1] - traj['times'][0]
    print(f"✓ Loaded trajectory: {JSON_PATH}")
    print(f"  Points: {n_points}")
    print(f"  Duration: {duration:.3f} s")
    print(f"  Time range: {traj['times'][0]:.3f} → {traj['times'][-1]:.3f} s")
    
    # Map joint names to actuator IDs
    joint_names    = [f'secondkinovaGen2Joint{i}' for i in range(1, 7)]
    display_names  = [f'Joint{i}' for i in range(1, 7)]   # short names for plots
    
    # Plot raw trajectory data before simulation
    #plot_trajectory_data(traj, display_names)
    
    actuator_names = [f'{name}_ctrl' for name in joint_names]
    
    joint_ids = []
    actuator_ids = []
    
    print("\n=== Joint/Actuator Mapping ===")
    for jname, aname, dname in zip(joint_names, actuator_names, display_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if jid == -1:
            raise RuntimeError(f"Joint '{jname}' not found in model")
        if aid == -1:
            raise RuntimeError(f"Actuator '{aname}' not found in model")
        joint_ids.append(jid)
        actuator_ids.append(aid)
        print(f"  {dname}: {jname} (jnt={jid}) ← {aname} (act={aid})")
    

    
    # Set initial joint positions
    initial_joints = traj['joint_positions'][0]
    print(f"\n=== Initial Joint Positions ===")
    for i, (jid, dname) in enumerate(zip(joint_ids, display_names)):
        qpos_adr = model.jnt_qposadr[jid]
        data.qpos[qpos_adr] = initial_joints[i]
        data.qvel[model.jnt_dofadr[jid]] = 0.0
        print(f"  {dname}: {initial_joints[i]:.6f} rad ({np.degrees(initial_joints[i]):.2f}°)")
    
    mujoco.mj_forward(model, data)

    # ── Move lookups OUTSIDE the loop ─────────────────────
    ee_body_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'EE_group')
    ee_site_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'EE_Site')
    source_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Source_group')
    if source_body_id == -1:
        source_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Source')
    print(f"  Source body id: {source_body_id}")
    next_video_t   = 0.0

    # ── Timestamp — define FIRST so all loggers can use it ─
    from datetime import datetime
    sim_timestamp   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    timestamped_dir = Path(SCRIPT_DIR / "Videos" / sim_timestamp)

    # ── Collision logger ───────────────────────────────────
    COLLISION_BODIES = [
        "Source",
        "EE_Cylinderbased_Gripper",
        "EE_Outer_Spring_Ring",
        "CU_In",
        "CU_Spring_Ring",
        "CU_Source_Holder",
    ]

    collision_logger = CollisionLogger(
        model, data,
        body_map={
            "Source": [
                "EE_Cylinderbased_Gripper",
                "EE_Outer_Spring_Ring",
                "CU_In",
                "CU_Spring_Ring",
                "CU_Source_Holder",
            ],
            "EE_Cylinderbased_Gripper": [
                "EE_Outer_Spring_Ring",
                "CU_In",
                "CU_Spring_Ring",
                "CU_Source_Holder",
            ],
            "EE_Outer_Spring_Ring": [
                "CU_In",
                "CU_Spring_Ring",
                "CU_Source_Holder",
            ],
            "CU_Spring_Ring": [
                "CU_In",
                "CU_Source_Holder",
            ],
        },
        interval=0.2,
        folder=str(SCRIPT_DIR / "SimulationData" / sim_timestamp),
    )
    collision_logger.reset()
    print(f"✓ CollisionLogger ready — monitoring {len(COLLISION_BODIES)} bodies")

    # ── Camera loggers ─────────────────────────────────────
    camera_loggers = []

    if RECORD_VIDEO:
        # ── Logger 1: CU + EE Spring — visual (group 1) ───
        camera_loggers.append((
            CameraLogger(
                model, data,
                camera_names=[
                   "cu_right_cam", "cu_front_cam" #, "cu_back_cam", cu_left_cam", 
                    "EE_Spring_Camera_0_deg_0",
                    # "EE_Spring_Camera_2_deg_144",
                    # "EE_Spring_Camera_4_deg_288",
                ],
                interval=VIDEO_INTERVAL,
                folder=str(timestamped_dir / "CU_Visual"),
                width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
                save_format="mp4", use_sim_time=True,
                target_fps=VIDEO_FPS,
                visible_geom_groups=[1],
                stream_to_disk=True,
            ),
            "CU_Visual"
        ))

        # ── Logger 2: EE + overview — visual + shielding (groups 1 & 3) ──
        camera_loggers.append((
            CameraLogger(
                model, data,
                camera_names=["EE_Camera", "kinova_side_cam", "kinova_top_cam"],
                interval=VIDEO_INTERVAL,
                folder=str(timestamped_dir / "EE_Shielding"),
                width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
                save_format="mp4", use_sim_time=True,
                target_fps=VIDEO_FPS,
                visible_geom_groups=[1, 3],
                stream_to_disk=True,
            ),
            "EE_Shielding"
        ))

        # # ── Logger 3: Collision debug (group 2) ───────────
        # camera_loggers.append((
        #     CameraLogger(
        #         model, data,
        #         camera_names=["kinova_side_cam", "kinova_top_cam", "kinova_ee_cam"],
        #         interval=VIDEO_INTERVAL,
        #         folder=str(timestamped_dir / "Collision"),
        #         width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
        #         save_format="mp4", use_sim_time=True,
        #         target_fps=VIDEO_FPS,
        #         visible_geom_groups=[2],
        #         stream_to_disk=True,
        #     ),
        #     "Collision"
        # ))

        # ── Open writers BEFORE the loop ──────────────────
        for logger, subfolder in camera_loggers:
            logger.reset()                                          # ← reset FIRST
            logger.set_output_folder(str(timestamped_dir / subfolder))  # ← then open writers

        print(f"✓ {len(camera_loggers)} video loggers ready → {timestamped_dir}/")

    # ── Load reference source rotation ────────────────────
    df_opt = build_trajectory_df(plot=False)
    df_opt['TimeSeconds'] = df_opt['TimeSeconds'] - df_opt['TimeSeconds'].iloc[0]
    _src_col = 'Source_RotY_rel_EE' if 'Source_RotY_rel_EE' in df_opt.columns else 'Source_RotY'
    df_opt['Source_RotY_zeroed'] = df_opt[_src_col] - df_opt[_src_col].iloc[0]
    df_opt_times = df_opt['TimeSeconds'].to_numpy()

    # Storage for plotting
    sim_times = []
    sim_joint_pos = []
    ref_joint_pos = []

    sim_task_pos   = []
    real_task_pos  = []
    src_hist       = []
    _prev_rot_raw  = None
    _rot_unwrapped = 0.0
    _rot_initial   = None
    
    # Simulation loop
    print(f"\n=== Starting Simulation ===")
    traj_start = traj['times'][0]
    traj_end = traj['times'][-1]
    total_steps = int(duration / model.opt.timestep)
    step = 0
    last_progress = -1
    paused = False

    def key_callback(keycode):
        nonlocal paused
        if keycode == ord('P'):
            paused = not paused
            print(f"  {'⏸ Paused' if paused else '▶ Resumed'} at t={data.time:.3f}s")

    print("  [P] to pause/unpause")
    
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        # Camera setup
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [-0.3, -0.2, 0.2]
        viewer.cam.distance = 1.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        
        # ── Enable user scene for custom geometry ──────────
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW]    = 0
        max_geoms = viewer.user_scn.maxgeom
        print(f"✓ User scene ready ({max_geoms} max geoms)")

        while viewer.is_running() and data.time <= duration:
            if paused:
                viewer.sync()
                continue

            # Current time in trajectory
            current_traj_time = traj_start + data.time
            
            # Find closest trajectory point (or interpolate)
            idx = np.searchsorted(traj['times'], current_traj_time, side='right') - 1
            idx = np.clip(idx, 0, n_points - 2)
            
            # Linear interpolation between trajectory points
            t0 = traj['times'][idx]
            t1 = traj['times'][idx + 1]
            dt = t1 - t0
            if dt > 0:
                alpha = np.clip((current_traj_time - t0) / dt, 0.0, 1.0)
            else:
                alpha = 0.0
            
            target_joints = (1 - alpha) * traj['joint_positions'][idx] + \
                             alpha      * traj['joint_positions'][idx + 1]

            # ── Velocity feedforward ──────────────────────────
            target_vel = (1 - alpha) * traj['joint_velocities'][idx] + \
                          alpha      * traj['joint_velocities'][idx + 1]

            for i, (aid, jid) in enumerate(zip(actuator_ids, joint_ids)):
                data.ctrl[aid] = target_joints[i]
                # Inject velocity feedforward directly into joint velocity
                dofadr = model.jnt_dofadr[jid]
                data.qvel[dofadr] += target_vel[i] * 0.1   # 0.1 = feedforward gain, tune this

            # Step physics
            mujoco.mj_step(model, data)
            step += 1

            # ── Sample collision data ──────────────────────
            collision_logger.sample(data.time)

            # ── Record video frames ────────────────────────
            if RECORD_VIDEO and data.time >= next_video_t:
                for logger, _ in camera_loggers:
                    logger.sample(data.time, force=True)
                next_video_t += VIDEO_INTERVAL

            # ── Keep only this one ────────────────────────
            if ee_site_id >= 0:
                sim_task_pos.append(data.site_xpos[ee_site_id].copy())
            else:
                sim_task_pos.append(data.xpos[ee_body_id].copy())

            # ── Source orientation (X axis) ───────────────────────
            if source_body_id != -1:
                xmat    = data.xmat[source_body_id].reshape(3, 3)
                rot_raw = np.degrees(np.arctan2(xmat[2, 1], xmat[2, 2]))
                if _prev_rot_raw is None:
                    _rot_unwrapped = rot_raw
                else:
                    diff = (rot_raw - _prev_rot_raw + 180) % 360 - 180
                    _rot_unwrapped += diff
                _prev_rot_raw = rot_raw
                if _rot_initial is None:
                    _rot_initial = _rot_unwrapped
                src_hist.append(_rot_unwrapped - _rot_initial)
            else:
                src_hist.append(0.0)

            # Record data
            sim_times.append(data.time)
            
            current_joint_pos = []
            for jid in joint_ids:
                current_joint_pos.append(data.qpos[model.jnt_qposadr[jid]])
            sim_joint_pos.append(current_joint_pos)
            ref_joint_pos.append(target_joints.tolist())
            
            # Interpolate real task position
            tp0 = traj['task_poses'][idx]
            tp1 = traj['task_poses'][idx + 1]
            if tp0 is not None and tp1 is not None:
                real_p = (1 - alpha) * np.array(tp0['position']) + alpha * np.array(tp1['position'])
                real_task_pos.append(real_p.tolist())
            elif tp0 is not None:
                real_task_pos.append(tp0['position'])
            else:
                real_task_pos.append([0.0, 0.0, 0.0])

            # Sync viewer
            if step % 100 == 0:
                viewer.sync()



            # Progress
            progress_pct = int(data.time / duration * 100)
            if progress_pct != last_progress and progress_pct % 10 == 0:
                last_progress = progress_pct
                joint_errors = [abs(t - a) for t, a in zip(target_joints, current_joint_pos)]
                max_err = max(joint_errors)
                print(f"  {progress_pct:3d}% | t={data.time:.3f}s | "
                      f"traj_idx={idx}/{n_points} | "
                      f"max_joint_err={np.degrees(max_err):.3f}°")
    
    print(f"\n✓ Simulation complete: {step} steps, {data.time:.3f}s")
    
    # Convert to numpy for plotting
    sim_times = np.array(sim_times)
    sim_joint_pos = np.array(sim_joint_pos)
    ref_joint_pos = np.array(ref_joint_pos)
    sim_task_pos  = np.array(sim_task_pos)
    real_task_pos = np.array(real_task_pos)
    src_hist      = np.array(src_hist)
    opt_src       = np.interp(sim_times, df_opt_times, df_opt['Source_RotY_zeroed'].to_numpy())

    # ── Save collision data ────────────────────────────────
    if LOG_DATA:
        sim_data_dir = str(SCRIPT_DIR / "SimulationData" / sim_timestamp)
        print("Saving collision logs...")
        saved = collision_logger.save_all(folder=sim_data_dir)
        for key, path in saved.items():
            print(f"  ✓ {key}: {path}")
    else:
        print("⚠ Data logging disabled (LOG_DATA=False)")

    # ── Save videos ────────────────────────────────────────
    if RECORD_VIDEO:
        for logger, subfolder in camera_loggers:
            print(f"Finalizing {subfolder}...")
            logger.save_all()
            time.sleep(1)
        print(f"✓ All videos saved to: {timestamped_dir}/")

    # Plot results
    plot_results(sim_times, sim_joint_pos, ref_joint_pos, display_names,
                 sim_task_pos, real_task_pos, src_hist=src_hist, opt_src=opt_src)


def plot_results(times, sim_joints, ref_joints, joint_names,
                 sim_task_pos=None, real_task_pos=None,
                 src_hist=None, opt_src=None):



    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    fig.suptitle('Kinova Jaco2 Trajectory Tracking', fontsize=16, fontweight='bold')

    # 6 joint positions in a 3x2 grid
    for i in range(6):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        ax.plot(times, np.degrees(ref_joints[:, i]), 'r--', label='Reference', linewidth=1)
        ax.plot(times, np.degrees(sim_joints[:, i]), 'b-',  label='Simulated', linewidth=1)
        error   = np.abs(np.degrees(ref_joints[:, i] - sim_joints[:, i]))
        rmse_j  = np.sqrt(np.mean(error**2))
        mae_j   = np.mean(error)
        max_j   = np.max(error)
        ax.set_title(f'{joint_names[i]}  RMSE:{rmse_j:.3f}°  MAE:{mae_j:.3f}°  Max:{max_j:.3f}°')
        ax.set_ylabel('Angle (°)')
        ax.set_xlabel('Time (s)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # ── NEW: Task space position plot ──────────────────────
    if sim_task_pos is not None and real_task_pos is not None:
        fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        fig2.suptitle('Task Space Position: Simulated vs Reference', fontsize=14, fontweight='bold')

        axis_labels = ['X', 'Y', 'Z']
        colors_sim  = ['#e74c3c', '#2ecc71', '#3498db']
        colors_real = ['#c0392b', '#27ae60', '#2980b9']

        for i in range(3):
            ax = axes2[i]
            ax.plot(times, real_task_pos[:, i],  '--', color=colors_real[i],
                    label='Reference',      linewidth=1.5, alpha=0.8)
            ax.plot(times, sim_task_pos[:, i],   '-',  color=colors_sim[i],
                    label='Simulated', linewidth=1.5)

            error = sim_task_pos[:, i] - real_task_pos[:, i]
            rmse  = np.sqrt(np.mean(error**2))
            mae   = np.mean(np.abs(error))

            ax.set_ylabel(f'{axis_labels[i]} (m)')
            ax.set_title(f'Position {axis_labels[i]}  |  RMSE: {rmse*1000:.2f} mm  '
                         f'MAE: {mae*1000:.2f} mm  '
                         f'Max err: {np.max(np.abs(error))*1000:.2f} mm')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        axes2[-1].set_xlabel('Time (s)')
        plt.tight_layout()

        output_path = SCRIPT_DIR / "kinova_task_position.png"
        plt.savefig(str(output_path), dpi=150)
        print(f"✓ Saved task position plot: {output_path}")

        # ── 3D trajectory comparison ───────────────────────
        fig3 = plt.figure(figsize=(10, 8))
        ax3d = fig3.add_subplot(111, projection='3d')
        ax3d.plot(real_task_pos[:, 0], real_task_pos[:, 1], real_task_pos[:, 2],
                  'r--', linewidth=1.5, label='Reference', alpha=0.8)
        ax3d.plot(sim_task_pos[:, 0],  sim_task_pos[:, 1],  sim_task_pos[:, 2],
                  'b-',  linewidth=1.5, label='Simulated')
        ax3d.scatter(*real_task_pos[0],  color='green', s=80, zorder=5, label='Start')
        ax3d.scatter(*real_task_pos[-1], color='red',   s=80, zorder=5, label='End')
        ax3d.set_xlabel('X (m)'); ax3d.set_ylabel('Y (m)'); ax3d.set_zlabel('Z (m)')
        ax3d.set_title('3D End-Effector Trajectory')
        ax3d.legend()
        plt.tight_layout()

        output_path_3d = SCRIPT_DIR / "kinova_task_position_3d.png"
        plt.savefig(str(output_path_3d), dpi=150)
        print(f"✓ Saved 3D trajectory plot: {output_path_3d}")

    # ── Source rotation comparison ─────────────────────────
    if src_hist is not None and opt_src is not None:
        src_arr = np.array(src_hist)   # shape (N,): X-axis rotation

        err     = opt_src - src_arr
        rmse    = np.sqrt(np.mean(err**2))
        mae     = np.mean(np.abs(err))
        max_err = np.max(np.abs(err))

        fig4, ax4 = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig4.suptitle('Source Rotation vs Reference',
                      fontsize=13, fontweight='bold')

        ax4[0].plot(times, opt_src,  color='black',      lw=1.5, ls='--', label='Reference', alpha=0.9)
        ax4[0].plot(times, src_arr, color='tab:purple',  lw=1,            label='Simulated')
        ax4[0].set_ylabel('Rotation (°)')
        ax4[0].set_xlabel('Time (s)')
        ax4[0].legend(fontsize=9)
        ax4[0].grid(True, alpha=0.3)

        ax4[1].plot(times, err, color='tab:purple', linewidth=1,
                    label=f'error  RMSE:{rmse:.1f}°  MAE:{mae:.1f}°  Max:{max_err:.1f}°')
        ax4[1].axhline(0, color='grey', lw=0.5, ls='--')
        ax4[1].set_ylabel('Error (°)')
        ax4[1].set_xlabel('Time (s)')
        ax4[1].set_title('Error vs reference')
        ax4[1].legend(fontsize=9)
        ax4[1].grid(True, alpha=0.3)

        fig4.tight_layout()
        output_src = SCRIPT_DIR / "kinova_source_rotation.png"
        plt.savefig(str(output_src), dpi=150)
        print(f"✓ Saved source rotation plot: {output_src}")

    plt.show()


if __name__ == "__main__":
    main()