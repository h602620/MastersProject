import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

EE_LENGTH     = 0.2025 # 0.19850 is to alignment points, 0.2025 is to end of gripper
SOURCE_OFFSET = 0.003
INSERTION_DEPTH = 0.016  # 14 mm from end effector


def find_closest_index(timestamps: list, target: float) -> int:
    return min(range(len(timestamps)), key=lambda i: abs(timestamps[i] - target))


def quat_multiply(q1, q2):
    """Multiply two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def quat_to_zaxis(w, x, y, z):
    """Extract local Z axis from quaternion."""
    return np.array([
        2 * (x*z + w*y),
        2 * (y*z - w*x),
        1 - 2 * (x**2 + y**2)
    ])


def compute_cu_pose(position: np.ndarray, quaternion: dict, offset_dist: float) -> tuple:
    """Compute CU position and orientation from EE pose."""
    qw = quaternion['W']
    qx = quaternion['X']
    qy = quaternion['Y']
    qz = quaternion['Z']

    # ── EE Z axis ──────────────────────────────────────────
    z_axis = quat_to_zaxis(qw, qx, qy, qz)
    z_axis /= np.linalg.norm(z_axis)

    # ── CU position — offset along EE Z axis ───────────────
    cu_position = position + z_axis * offset_dist

    # ── CU orientation: 180° flip around (X+Z)/√2 ─────────
    q_flip = np.array([0.0, 0.7071, 0.0, 0.7071])
    q_ee   = np.array([qw, qx, qy, qz])
    q_cu   = quat_multiply(q_ee, q_flip)
    q_cu  /= np.linalg.norm(q_cu)

    return cu_position, q_cu


def compute_magnitude(json_path: str, t: float):
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    with open(path, 'r') as f:
        data = json.load(f)

    valid = [e for e in data
             if e.get("TaskPose", {}).get("code") == 200
             and "value" in e.get("TaskPose", {})]

    timestamps  = [e["TimeSeconds"]                                     for e in valid]
    positions   = [e["TaskPose"]["value"]["Position"]                   for e in valid]
    quaternions = [e["TaskPose"]["value"]["Orientation"]["Quaternion"]  for e in valid]

    idx = find_closest_index(timestamps, t)
    t_actual = timestamps[idx]
    pos = np.array(positions[idx])
    quat = quaternions[idx]

    # offset = EE_LENGTH + SOURCE_OFFSET - 16mm (into the source)
    offset_dist = EE_LENGTH + SOURCE_OFFSET - INSERTION_DEPTH

    cu_pos, cu_quat = compute_cu_pose(pos, quat, offset_dist)

    print(f"\n{'='*60}")
    print(f"  JSON:      {path.name}")
    print(f"  t:         {t:.3f}s  →  closest: {t_actual:.3f}s  (idx {idx})")
    print(f"{'='*60}")
    print(f"\n── EE Position at t ─────────────────────────────────")
    print(f"  pos: [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}] m")
    print(f"\n── Offset Calculation ───────────────────────────────")
    print(f"  EE_LENGTH ({EE_LENGTH*1000:.1f}mm) + SOURCE_OFFSET ({SOURCE_OFFSET*1000:.1f}mm) - INSERTION_DEPTH ({INSERTION_DEPTH*1000:.1f}mm)")
    print(f"  OFFSET_DIST = {offset_dist*1000:.3f} mm  ({offset_dist:.6f} m)")
    print(f"\n── CU Pose ──────────────────────────────────────────")
    print(f'  pos="{cu_pos[0]:.4f} {cu_pos[1]:.4f} {cu_pos[2]:.4f}" quat="{cu_quat[0]:.4f} {cu_quat[1]:.4f} {cu_quat[2]:.4f} {cu_quat[3]:.4f}"')    # cu_quat is [w, x, y, z] — scipy expects [x, y, z, w]
    euler_zyx = Rotation.from_quat([cu_quat[1], cu_quat[2], cu_quat[3], cu_quat[0]]).as_euler('zyx', degrees=False)
    print(f'  pos="{cu_pos[0]:.4f} {cu_pos[1]:.4f} {cu_pos[2]:.4f}" euler="{euler_zyx[0]:.4f} {euler_zyx[1]:.4f} {euler_zyx[2]:.4f}"')

    return cu_pos, cu_quat


if __name__ == "__main__":

    # ─────────────────────────────────────────────────────────
    # ── Parameters ────────────────────────────────────────────
    JSON_PATH = r"C:\Users\oleau\Documents\CERN\SimulationCode\EndEffectorAndSourceExtractionSimulation\KinovaJaco2Simulation\Data\FTSensorAndMotionControllerData_2026-03-26_09-50-09-Sourceextraction.json"
    T         = 20.0   # timestamp (seconds) at fully inserted position
    compute_magnitude(JSON_PATH, T)



