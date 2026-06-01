import json
import numpy as np
import mujoco
import matplotlib.pyplot as plt

json_path = r"KinovaJaco2Simulation\Data\FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json"
xml_path  = r"KinovaJaco2Simulation\TIMArm9DoF\kinnova_source_gripper_position_offset_visual.xml"

with open(json_path, "r") as f:
    raw_data = json.load(f)

km = mujoco.MjModel.from_xml_path(xml_path)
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

# ── Parse Jacobian forces ─────────────────────────────────────
times_jac, fz_jac = [], []

for entry in raw_data:
    jp  = entry.get("JointPositions",    {})
    jft = entry.get("JointForceTorques", {})

    if not (jp.get("code") == 200 and jp.get("value") and
            jft.get("code") == 200 and jft.get("value")):
        continue

    for i, qid in enumerate(qpos_ids):
        kd.qpos[qid] = jp["value"][i]
    mujoco.mj_forward(km, kd)

    J_lin[:] = 0; J_ang[:] = 0
    mujoco.mj_jacBody(km, kd, J_lin, J_ang, ee_body_id)

    # J6: (6×6) — linear+angular rows, one column per joint DoF
    J6  = np.vstack([J_lin, J_ang])[:, dof_ids]
    tau = np.array(jft["value"][:6])

    if np.linalg.norm(J6) < 1e-6:
        continue

    # Virtual work: τ = Jᵀ F  →  F = (Jᵀ)⁺ τ  (world frame)
    F_world = np.linalg.pinv(J6.T) @ tau

    # Rotate world → EE_Force_Torque_Site frame
    R_site  = kd.site_xmat[ft_site_id].reshape(3, 3)
    F_site  = R_site.T @ F_world[:3]

    times_jac.append(entry["TimeSeconds"])
    fz_jac.append(F_site[2])

times_jac = np.array(times_jac)
fz_jac    = np.array(fz_jac)

# ── Parse FT sensor Fz ────────────────────────────────────────
times_ft, fz_ft = [], []

for entry in raw_data:
    ft = entry.get("ForceTorqueSensor", {})
    if ft.get("code") == 200 and ft.get("value"):
        times_ft.append(entry["TimeSeconds"])
        fz_ft.append(ft["value"][2])

times_ft = np.array(times_ft)
fz_ft    = np.array(fz_ft)

# ── Gravity compensation ──────────────────────────────────────
def gc(arr, times, t0=1.0, t1=5.0):
    mask = (times >= t0) & (times <= t1)
    return arr - arr[mask].mean() if mask.sum() > 0 else arr

fz_jac_gc = gc(fz_jac, times_jac)
fz_ft_gc  = gc(fz_ft,  times_ft)

print(f"Jacobian Fz: min={fz_jac_gc.min():.3f} N  max={fz_jac_gc.max():.3f} N")
print(f"FT Sensor Fz: min={fz_ft_gc.min():.3f} N  max={fz_ft_gc.max():.3f} N")

# ── Plot ──────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
fig.suptitle('EE Z-Force: Jacobian (all joints) vs FT Sensor', fontsize=14)

# Raw (no GC)
axes[0].plot(times_ft,  fz_ft,      color='#3498db', alpha=0.7, linewidth=1.2, label='FT Sensor Fz (raw)')
axes[0].plot(times_jac, fz_jac,     color='#e74c3c', linewidth=1.5, linestyle='--', label='Jacobian Fz (raw)')
axes[0].axhline(0, color='k', linewidth=0.5, linestyle=':')
axes[0].set_ylabel('Fz [N]')
axes[0].set_title('Raw (no gravity compensation)')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Gravity compensated
axes[1].plot(times_ft,  fz_ft_gc,   color='#3498db', alpha=0.7, linewidth=1.2, label='FT Sensor Fz (GC)')
axes[1].plot(times_jac, fz_jac_gc,  color='#e74c3c', linewidth=1.5, linestyle='--', label='Jacobian Fz (GC)')
axes[1].axhline(0, color='k', linewidth=0.5, linestyle=':')
axes[1].set_ylabel('Fz [N]')
axes[1].set_title('Gravity Compensated (offset removed using t=1–5s mean)')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

axes[-1].set_xlabel('Time [s]')
plt.tight_layout()
plt.show()