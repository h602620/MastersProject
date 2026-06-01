import json
import numpy as np
import mujoco
import pandas as pd
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
json_path = BASE_DIR / "KinovaJaco2Simulation/Data/FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json"
xml_path  = BASE_DIR / "KinovaJaco2Simulation/TIMArm9DoF/kinnova_source_gripper_position_offset_visual.xml"

# ── Load data ─────────────────────────────────────────────────
with open(json_path, "r") as f:
    raw_data = json.load(f)

km = mujoco.MjModel.from_xml_path(str(xml_path))
kd = mujoco.MjData(km)
mujoco.mj_resetData(km, kd)

joint_names = [f'secondkinovaGen2Joint{i}' for i in range(1, 7)]
jnt_ids     = [mujoco.mj_name2id(km, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
qpos_ids    = [km.jnt_qposadr[j] for j in jnt_ids]
dof_ids     = [km.jnt_dofadr[j]  for j in jnt_ids]
ee_body_id  = mujoco.mj_name2id(km, mujoco.mjtObj.mjOBJ_BODY, 'tcpLink')
ft_site_id  = mujoco.mj_name2id(km, mujoco.mjtObj.mjOBJ_SITE, 'EE_Force_Torque_Site')

nv    = km.nv
J_lin = np.zeros((3, nv))
J_ang = np.zeros((3, nv))

# ── Parse ─────────────────────────────────────────────────────
times_jac, fz_jac = [], []
times_ft,  fz_ft  = [], []

for entry in raw_data:
    ft  = entry.get("ForceTorqueSensor", {})
    jp  = entry.get("JointPositions",    {})
    jft = entry.get("JointForceTorques", {})

    if ft.get("code") == 200 and ft.get("value"):
        times_ft.append(entry["TimeSeconds"])
        fz_ft.append(ft["value"][2])

    if (jp.get("code") == 200 and jp.get("value") and
        jft.get("code") == 200 and jft.get("value")):

        for i, qid in enumerate(qpos_ids):
            kd.qpos[qid] = jp["value"][i]
        mujoco.mj_forward(km, kd)

        J_lin[:] = 0; J_ang[:] = 0
        mujoco.mj_jacBody(km, kd, J_lin, J_ang, ee_body_id)

        J6  = np.vstack([J_lin, J_ang])[:, dof_ids]
        tau = np.array(jft["value"][:6])
        if np.linalg.norm(J6) < 1e-6:
            continue

        F_world = np.linalg.pinv(J6.T) @ tau
        R_site  = kd.site_xmat[ft_site_id].reshape(3, 3)
        F_site  = R_site.T @ F_world[:3]

        times_jac.append(entry["TimeSeconds"])
        fz_jac.append(F_site[2])

times_jac = np.array(times_jac)
fz_jac    = np.array(fz_jac)
times_ft  = np.array(times_ft)
fz_ft     = np.array(fz_ft)

# ── Gravity compensation ──────────────────────────────────────
def _gc(arr, times, t0=1.0, t1=5.0):
    mask = (times >= t0) & (times <= t1)
    return arr - arr[mask].mean() if mask.sum() > 0 else arr

fz_jac_gc = _gc(fz_jac, times_jac)
fz_ft_gc  = _gc(fz_ft,  times_ft)
joint6_vals = np.array([
    entry["JointPositions"]["value"][5]
    for entry in raw_data
    if (
        entry.get("JointPositions", {}).get("code") == 200
        and entry.get("JointPositions", {}).get("value")
    )
])

joint_6_gc = _gc(joint6_vals, times_jac)
# ── DataFrames ────────────────────────────────────────────────
df_jacobian = pd.DataFrame({
    "time":   times_jac,
    "fz_raw": fz_jac,
    "fz_gc":  fz_jac_gc,
    "joint_6_gc": joint_6_gc,
})

df_ft_sensor = pd.DataFrame({
    "time":   times_ft,
    "fz_raw": fz_ft,
    "fz_gc":  fz_ft_gc,
  
})

print(f"Jacobian  DataFrame: {len(df_jacobian)} rows  "
      f"fz_gc [{fz_jac_gc.min():.3f}, {fz_jac_gc.max():.3f}] N")
print(f"FT Sensor DataFrame: {len(df_ft_sensor)} rows  "
      f"fz_gc [{fz_ft_gc.min():.3f}, {fz_ft_gc.max():.3f}] N")

# ── Export ────────────────────────────────────────────────────
__all__ = [
    "df_jacobian",
    "df_ft_sensor",
    "times_jac", "fz_jac", "fz_jac_gc",
    "times_ft",  "fz_ft",  "fz_ft_gc",
    "joint_6_gc",
]