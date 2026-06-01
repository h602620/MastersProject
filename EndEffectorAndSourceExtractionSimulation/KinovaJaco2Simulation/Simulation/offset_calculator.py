import cv2
import numpy as np

# ── EE pose from JSON ──────────────────────────────────
ee_position = np.array([
    -0.555891659107187,
    -0.24348403404167335,
     0.038439020695390604
])

# JSON quaternion [w, x, y, z]
qw = -0.0754409823503137
qx =  0.6855890513139168
qy = -0.06677276256239119
qz = -0.7209838480023599

OFFSET_DIST = 0.197075        # metres 0.1955 0128 

# pos="-0.7355 -0.2068 0.0478" quat="0.0250 -0.1006 -0.9946 -0.0061"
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


# ── EE Z axis ──────────────────────────────────────────
z_axis = quat_to_zaxis(qw, qx, qy, qz)
z_axis /= np.linalg.norm(z_axis)

# ── CU position ────────────────────────────────────────
cu_position = ee_position + z_axis * OFFSET_DIST

# ── CU orientation ─────────────────────────────────────
# 180° around (X+Z)/√2 axis → [w=0, x=0.7071, y=0, z=0.7071]
q_flip = np.array([0.0, 0.7071, 0.0, 0.7071])
q_ee   = np.array([qw, qx, qy, qz])
q_cu   = quat_multiply(q_ee, q_flip)
q_cu  /= np.linalg.norm(q_cu)   # normalise

# ── Format for MuJoCo XML [w, x, y, z] ────────────────
px, py, pz           = cu_position
qw_c, qx_c, qy_c, qz_c = q_cu

print(f"pos={px:.4f} {py:.4f} {pz:.4f} quat={qw_c:.4f} {qx_c:.4f} {qy_c:.4f} {qz_c:.4f}")

# Output: pos="-0.7501 -0.2038 0.0486" quat="0.0289 -0.1022 -0.9943 0.0000"