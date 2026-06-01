import mujoco
import mujoco.viewer
import numpy as np
import json
import time
from pathlib import Path
import math

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent

# ===== HYBRID CONTROL PARAMS =====
KP = 500.0
KD = 80.0
FF_SCALE = 0.01   # disable feedforward until tracking is stable

# Paths
XML_PATH = str(PROJECT_DIR / "TIMArm9DoF" / "kinnova_source_gripper_position_offset_hybrid.xml")
JSON_PATH = str(PROJECT_DIR / "Data" / "FTSensorAndMotionControllerData_2026-03-26_15-43-14-SourceExtraction_best.json")


def load_json_trajectory(json_path: str) -> dict:
    with open(json_path, 'r') as f:
        raw_data = json.load(f)

    times, jp, jv, jt, ft = [], [], [], [], []

    for entry in raw_data:
        times.append(entry['TimeSeconds'])

        jp.append(entry.get('JointPositions', {}).get('value', jp[-1] if jp else [0]*6))
        jv.append(entry.get('JointVelocities', {}).get('value', [0]*6))
        jt.append(entry.get('JointForceTorques', {}).get('value', [0]*6))
        ft.append(entry.get('ForceTorqueSensor', {}).get('value', [0]*6))

    return {
        'times': np.array(times),
        'joint_positions': np.array(jp),
        'joint_velocities': np.array(jv),
        'joint_torques': np.array(jt),
        'ft_sensor': np.array(ft),
    }


def main():
    print("=== HYBRID CONTROL TRACKER ===")

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    traj = load_json_trajectory(JSON_PATH)
    n_points = len(traj['times'])
    duration = traj['times'][-1] - traj['times'][0]

    joint_names = [f'secondkinovaGen2Joint{i}' for i in range(1, 7)]
    actuator_names = [f'{name}_ctrl' for name in joint_names]

    joint_ids, actuator_ids = [], []

    for jname, aname in zip(joint_names, actuator_names):
        joint_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname))
        actuator_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname))

    # Initial state
    for i, jid in enumerate(joint_ids):
        data.qpos[model.jnt_qposadr[jid]] = traj['joint_positions'][0][i]
        data.qvel[model.jnt_dofadr[jid]] = 0.0

    mujoco.mj_forward(model, data)

    # ---- Sensor lookup (outside loop) ----
    force_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'force')
    force_adr = model.sensor_adr[force_sid] if force_sid >= 0 else None
    if force_adr is not None:
        print(f"✓ Force sensor found (id={force_sid}, adr={force_adr})")
    else:
        print("⚠️  Force sensor not found")

    sim_times, sim_forces, real_forces = [], [], []

    traj_start = traj['times'][0]
    data_copy = mujoco.MjData(model)
    last_pct = -1

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and data.time <= duration:

            # ---- Progress print ----
            pct = int(data.time / duration * 100)
            if pct != last_pct and pct % 5 == 0:
                last_pct = pct
                print(f"  {pct:3d}% | t={data.time:.2f}s / {duration:.2f}s")

            # ---- time interpolation ----
            t = traj_start + data.time
            idx = np.searchsorted(traj['times'], t, side='right') - 1
            idx = np.clip(idx, 0, n_points - 2)

            t0, t1 = traj['times'][idx], traj['times'][idx+1]
            alpha = 0 if t1 == t0 else np.clip((t - t0) / (t1 - t0), 0.0, 1.0)

            q_target      = (1 - alpha) * traj['joint_positions'][idx] + alpha * traj['joint_positions'][idx+1]
            tau_ff_interp = (1 - alpha) * traj['joint_torques'][idx]   + alpha * traj['joint_torques'][idx+1]

            # ---- Gravity compensation on COPY, not data ----
            data_copy.qpos[:] = data.qpos
            data_copy.qvel[:] = data.qvel
            data_copy.qacc[:] = 0.0
            mujoco.mj_inverse(model, data_copy)
            tau_gravity = data_copy.qfrc_inverse.copy()

            # ---- PD + gravity + feedforward ----
            for i, (jid, aid) in enumerate(zip(joint_ids, actuator_ids)):
                q   = data.qpos[model.jnt_qposadr[jid]]
                qd  = data.qvel[model.jnt_dofadr[jid]]
                dof = model.jnt_dofadr[jid]

                tau_pd = KP * (q_target[i] - q) - KD * qd
                tau_ff = FF_SCALE * tau_ff_interp[i]
                tau_g  = tau_gravity[dof]

                tau = tau_pd + tau_ff + tau_g
                tau = np.clip(tau, -200, 200)
                data.ctrl[aid] = tau

            mujoco.mj_step(model, data)

            if int(data.time / model.opt.timestep) % 10 == 0:
                viewer.sync()

            # sim force
            if force_adr is not None:
                sim_forces.append(data.sensordata[force_adr:force_adr+3].copy())

            # real force
            real_ft = (1 - alpha) * traj['ft_sensor'][idx] + alpha * traj['ft_sensor'][idx+1]
            real_forces.append(real_ft[:3])

    print("Done.")


if __name__ == "__main__":
    main()