import json
import math
import numpy as np
import pandas as pd
from pathlib import Path


def plot_trajectory_df(df_json: pd.DataFrame) -> None:
    """Plot X trajectory, Jacobian vs sensor forces, and Joint6 torques."""
    import matplotlib
    matplotlib.use('Agg')   # ← force Agg since interactive backend may not be available
    import matplotlib.pyplot as plt
    import os

    t_rel = df_json['TimeSeconds'].values - df_json['TimeSeconds'].iloc[0]

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    fig.suptitle('Trajectory Overview (JSON data)', fontsize=14, fontweight='bold')

    # ── Plot 1: PositionX aligned ─────────────────────────────
    ax = axes[0]
    ax.plot(t_rel, df_json['PositionX_aligned'].values, color='#3498db', label='PositionX (aligned)')
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylabel('Position X (m)')
    ax.set_title('Linear Joint X Trajectory')
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Plot 2: Jacobian ForceZ vs Joint6Torque ───────────────
    ax = axes[1]
    ax.plot(t_rel, df_json['JacobianFz_gc'].values, color='#e74c3c',
            label='Jacobian Fz (gravity compensated)', linewidth=1.5)
    if 'Joint6Torque' in df_json.columns:
        ax.plot(t_rel, df_json['Joint6Torque'].values, color='#2ecc71',
                label='Joint6 Torque (raw sensor)', linewidth=1.0, alpha=0.8)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylabel('Force / Torque')
    ax.set_title('Jacobian Force Z (gc) vs Joint6 Torque (sensor)')
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Plot 3: Joint6 torque ─────────────────────────────────
    ax = axes[2]
    if 'Joint6Torque' in df_json.columns:
        ax.plot(t_rel, df_json['Joint6Torque'].values, color='#9b59b6',
                label='Joint6 Torque', linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylabel('Torque (Nm)')
    ax.set_title('Joint 6 Torque')
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Plot 4: Source vs EE rotation (EE-frame adjusted) ─────
    ax = axes[3]
    if 'Source_RotY' in df_json.columns:
        ax.plot(t_rel, df_json['Source_RotY'].values, color='#e67e22',
                label='Source RotY (world, zeroed)', linewidth=1.0, alpha=0.6, linestyle='--')
    if 'Joint6Position_deg' in df_json.columns:
        ax.plot(t_rel, df_json['Joint6Position_deg'].values, color='#1abc9c',
                label='EE Joint6 (world, zeroed)', linewidth=1.0, alpha=0.6, linestyle='--')
    if 'Source_RotY_rel_EE' in df_json.columns:
        ax.plot(t_rel, df_json['Source_RotY_rel_EE'].values, color='#e74c3c',
                label='Source RotY − EE Joint6 (EE-frame, cost reference)', linewidth=1.5)
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylabel('Rotation (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Source Rotation Adjusted to EE Frame (cost reference for optimisation)')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = 'trajectory_overview.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {save_path}")

    # ── Open the saved file ───────────────────────────────────
    os.startfile(os.path.abspath(save_path))   # Windows: opens in default image viewer


def build_trajectory_df(
    json_path: str  = "KinovaJaco2Simulation/Data/FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json",
    tracking_json_path: str = "KinovaJaco2Simulation/Data/Optimizationdata/hex_tracking_2026-05-07_22-38-02.json",
    align_t_offset: float = 5.0,
    plot: bool = False,
    csv_path: str = None,
) -> pd.DataFrame:
    """
    Load JSON trajectory and align PositionX so that the value at
    `align_t_offset` seconds into the dataset equals 0.

    Parameters
    ----------
    json_path       : path to the JSON data file
    align_t_offset  : seconds into the JSON at which PositionX → 0

    Returns
    -------
    df_json : DataFrame with columns including PositionX_aligned, ForceZ
    """
    from Constants.Jsonframes import df_jacobian   # heavy — only loaded here

    with open(json_path, "r") as f:
        raw_data = json.load(f)

    rows = []
    for entry in raw_data:
        jp  = entry.get("JointPositions",    {})
        tp  = entry.get("TaskPose",          {})
        jft = entry.get("JointForceTorques", {})
        row = {"TimeSeconds": entry["TimeSeconds"]}

        if jp.get("code") == 200 and jp.get("value"):
            for i, val in enumerate(jp["value"]):
                row[f"Joint{i+1}Position"] = val

        if tp.get("code") == 200 and tp.get("value"):
            pos = tp["value"].get("Position", [0, 0, 0])
            row["PositionX"] = pos[0]
            row["PositionY"] = pos[1]
            row["PositionZ"] = pos[2]

        if jft.get("code") == 200 and jft.get("value"):
            for i, val in enumerate(jft["value"]):
                row[f"Joint{i+1}Torque"] = val

        rows.append(row)

    df_json = pd.DataFrame(rows).fillna(0.0)

    # ── Load hex tracking JSON ─────────────────────────────────
    tracking_times  = []
    tracking_angles = []

    if Path(tracking_json_path).exists():
        with open(tracking_json_path, "r") as f:
            tracking_data = json.load(f)

        t0_tracking = df_json['TimeSeconds'].iloc[0]   # align tracking t=0 → trajectory start
        for frame in tracking_data.get('frames', []):
            t   = frame.get('time_sec', None)
            ang = frame.get('tracked_angle', None)
            if t is not None and ang is not None:
                tracking_times.append(t0_tracking + t)
                tracking_angles.append(ang)

        tracking_times  = np.array(tracking_times)
        tracking_angles = np.array(tracking_angles)

        # unwrap and zero at start
        tracking_angles_unwrapped = np.degrees(np.unwrap(np.radians(tracking_angles)))
        tracking_angles_unwrapped -= tracking_angles_unwrapped[0]

        df_json['Source_RotY'] = np.interp(
            df_json['TimeSeconds'].values,
            tracking_times,
            tracking_angles_unwrapped,
        )
        print(f"✓ Loaded {len(tracking_times)} tracking frames from {tracking_json_path}")
        print(f"  Source_RotY range: [{df_json['Source_RotY'].min():.2f}, {df_json['Source_RotY'].max():.2f}]°")
    else:
        print(f"⚠  Tracking JSON not found: {tracking_json_path} — Source_RotY set to 0")
        df_json['Source_RotY'] = 0.0


        # ── Joint6 rotation at t = 8 s into the trajectory ───────
    t0_val   = df_json['TimeSeconds'].iloc[0]
    idx_8s   = (df_json['TimeSeconds'] - (t0_val + .0)).abs().argmin()
    if 'Joint6Position' in df_json.columns:
        j6_at_8s_rad = df_json['Joint6Position'].iloc[idx_8s]
        print(f"Joint6Position (JointPositions[5]) at 8 s: {j6_at_8s_rad:.6f} rad  "
              f"({math.degrees(j6_at_8s_rad):.4f}°)  (t={df_json['TimeSeconds'].iloc[idx_8s]:.3f} s)")

    # ── Align: PositionX = 0 at t = align_t_offset s ────────
    t0       = df_json['TimeSeconds'].iloc[0]
    target_t = t0 + align_t_offset
    idx      = (df_json['TimeSeconds'] - target_t).abs().argmin()
    px_at_t  = df_json['PositionX'].iloc[idx]
    offset   = -px_at_t

    df_json['PositionX_aligned'] = -(df_json['PositionX'] + offset)

    # ── Zero PositionX_aligned at start ──────────────────────
    df_json['PositionX_aligned'] = df_json['PositionX_aligned'] - df_json['PositionX_aligned'].iloc[0]

    print(f"px at 6 secounds in = {px_at_t:.4f} m  → applied offset: {offset:.4f} m")
    # ── Revolute joint offsets ────────────────────────────────
    cad_offset                 = 0
    r_z_post_spring_correction = -2.06529
    total_revolute_offset      = cad_offset + r_z_post_spring_correction

    if 'Joint6Position' in df_json.columns:
        df_json['Joint6Position'] = df_json['Joint6Position'] + total_revolute_offset   # ← unchanged
        j6_deg = np.degrees(df_json['Joint6Position'].values)
        df_json['Joint6Position_deg'] = j6_deg - j6_deg[0]   # zeroed at start
        print(f"✓ Applied revolute offsets to Joint6Position:")
        print(f"    CAD offset            : {math.degrees(cad_offset):.4f}°  ({cad_offset:.6f} rad)")
        print(f"    Spring correction     : {math.degrees(r_z_post_spring_correction):.4f}°  ({r_z_post_spring_correction:.6f} rad)")
        print(f"    Total                 : {math.degrees(total_revolute_offset):.4f}°  ({total_revolute_offset:.6f} rad)")
        print(f"    Start zeroed          : Joint6Position[0] = {df_json['Joint6Position'].iloc[0]:.6f} rad")

    # ── Source rotation relative to EE frame (adjusted for joint 6) ──
    if 'Source_RotY' in df_json.columns and 'Joint6Position_deg' in df_json.columns:
        df_json['Source_RotY_rel_EE'] = df_json['Source_RotY'] - df_json['Joint6Position_deg']
        print(f"  Source_RotY_rel_EE range: [{df_json['Source_RotY_rel_EE'].min():.2f}, {df_json['Source_RotY_rel_EE'].max():.2f}]°")
    else:
        df_json['Source_RotY_rel_EE'] = df_json['Source_RotY'] if 'Source_RotY' in df_json.columns else 0.0

    df_json['JacobianFz_gc'] = np.interp(
        df_json['TimeSeconds'].values,
        df_jacobian['time'].values,
        df_jacobian['fz_gc'].values
    )
    df_json['joint_6_gc'] = np.interp(
    df_json['TimeSeconds'].values,
    df_jacobian['time'].values,
    df_jacobian['joint_6_gc'].values
)

    df_json['ForceZ'] = df_json['JacobianFz_gc']   # ← negated to match flipped position

    print(f"Trajectory rows: {len(df_json)}  "
          f"t=[{df_json['TimeSeconds'].min():.2f}, {df_json['TimeSeconds'].max():.2f}] s")
    print(f"ForceZ range:    [{df_json['ForceZ'].min():.4f}, {df_json['ForceZ'].max():.4f}] N")



    if plot:
        plot_trajectory_df(df_json)

    return df_json