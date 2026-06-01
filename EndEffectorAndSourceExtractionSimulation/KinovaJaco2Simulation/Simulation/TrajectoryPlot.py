import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent

JSON_PATH = str(PROJECT_DIR / "Data" / "FTSensorAndMotionControllerData_2026-03-26_09-37-09-SourceExtraction.json")

def load_json_trajectory(json_path: str) -> dict:
    with open(json_path, 'r') as f:
        raw_data = json.load(f)

    times = []
    joint_positions = []
    joint_torques = []
    ft_sensor = []
    task_poses = []

    for entry in raw_data:
        times.append(entry['TimeSeconds'])

        jp = entry.get('JointPositions', {})
        if jp.get('code') == 200 and 'value' in jp:
            joint_positions.append(jp['value'])
        else:
            joint_positions.append(joint_positions[-1] if joint_positions else [0.0] * 6)

        jt = entry.get('JointForceTorques', {})
        if jt.get('code') == 200 and 'value' in jt:
            joint_torques.append(jt['value'])
        else:
            joint_torques.append([0.0] * 6)

        fts = entry.get('ForceTorqueSensor', {})
        if fts.get('code') == 200 and 'value' in fts:
            ft_sensor.append(fts['value'])
        else:
            ft_sensor.append([0.0] * 6)

        tp = entry.get('TaskPose', {})
        if tp.get('code') == 200 and 'value' in tp:
            pos = tp['value']['Position']
            task_poses.append(pos)
        else:
            task_poses.append(task_poses[-1] if task_poses else [0.0, 0.0, 0.0])

    return {
        'times':            np.array(times),
        'joint_positions':  np.array(joint_positions),
        'joint_torques':    np.array(joint_torques),
        'ft_sensor':        np.array(ft_sensor),
        'task_poses':       np.array(task_poses),
    }


def main():
    traj = load_json_trajectory(JSON_PATH)
    times = traj['times'] - traj['times'][0]

    joint_names = [f'Joint {i}' for i in range(1, 7)]
    axis_labels = ['X', 'Y', 'Z']
    colors = ['#e74c3c', '#2ecc71', '#3498db']

    # ── Figure 1: Joint positions & torques ───────────────
    fig, axes = plt.subplots(4, 3, figsize=(18, 14))
    fig.suptitle('Real Robot Trajectory', fontsize=16, fontweight='bold')

    for i in range(6):
        row, col = i // 3, i % 3
        ax = axes[row, col]
        ax.plot(times, np.degrees(traj['joint_positions'][:, i]), color=colors[col], linewidth=1.2)
        ax.set_title(f'{joint_names[i]}')
        ax.set_ylabel('Angle (°)')
        ax.grid(True, alpha=0.3)

    for i in range(6):
        row, col = 2 + i // 3, i % 3
        ax = axes[row, col]
        ax.plot(times, traj['joint_torques'][:, i], color=colors[col], linewidth=1.2)
        ax.set_title(f'{joint_names[i]} Torque')
        ax.set_ylabel('Torque (Nm)')
        ax.set_xlabel('Time (s)')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out1 = SCRIPT_DIR / "real_joints.png"
    plt.savefig(str(out1), dpi=150)
    print(f"✓ Saved: {out1}")

    # ── Figure 2: Task space X/Y/Z ────────────────────────
    fig2, axes2 = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig2.suptitle('Real Task Space Position', fontsize=14, fontweight='bold')

    for i in range(3):
        ax = axes2[i]
        ax.plot(times, traj['task_poses'][:, i], color=colors[i], linewidth=1.5)
        ax.set_ylabel(f'{axis_labels[i]} (m)')
        ax.set_title(f'Position {axis_labels[i]}')
        ax.grid(True, alpha=0.3)

    axes2[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    out2 = SCRIPT_DIR / "real_task_position.png"
    plt.savefig(str(out2), dpi=150)
    print(f"✓ Saved: {out2}")

    # ── Figure 3: 3D trajectory ───────────────────────────
    fig3 = plt.figure(figsize=(10, 8))
    ax3d = fig3.add_subplot(111, projection='3d')
    tp = traj['task_poses']
    ax3d.plot(tp[:, 0], tp[:, 1], tp[:, 2], 'b-', linewidth=1.5, label='Real')
    ax3d.scatter(*tp[0],  color='green', s=80, zorder=5, label='Start')
    ax3d.scatter(*tp[-1], color='red',   s=80, zorder=5, label='End')
    ax3d.set_xlabel('X (m)'); ax3d.set_ylabel('Y (m)'); ax3d.set_zlabel('Z (m)')
    ax3d.set_title('3D End-Effector Trajectory (Real)')
    ax3d.legend()
    plt.tight_layout()
    out3 = SCRIPT_DIR / "real_task_position_3d.png"
    plt.savefig(str(out3), dpi=150)
    print(f"✓ Saved: {out3}")

    # ── Figure 4: FT sensor ───────────────────────────────
    fig4, axes4 = plt.subplots(2, 3, figsize=(18, 8))
    fig4.suptitle('Real FT Sensor Data', fontsize=14, fontweight='bold')

    for i in range(3):
        ax = axes4[0, i]
        ax.plot(times, traj['ft_sensor'][:, i], color=colors[i], linewidth=1.2)
        ax.set_title(f'Force {axis_labels[i]}')
        ax.set_ylabel('Force (N)')
        ax.grid(True, alpha=0.3)

    for i in range(3):
        ax = axes4[1, i]
        ax.plot(times, traj['ft_sensor'][:, i + 3], color=colors[i], linewidth=1.2)
        ax.set_title(f'Torque {axis_labels[i]}')
        ax.set_ylabel('Torque (Nm)')
        ax.set_xlabel('Time (s)')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out4 = SCRIPT_DIR / "real_ft_sensor.png"
    plt.savefig(str(out4), dpi=150)
    print(f"✓ Saved: {out4}")

    plt.show()


if __name__ == "__main__":
    main()