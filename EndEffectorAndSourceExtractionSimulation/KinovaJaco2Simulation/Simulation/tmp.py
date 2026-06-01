from scipy.spatial.transform import Rotation
import numpy as np

w, x, y, z = -0.0497, 0.0235, 0.3728, -0.9263
r = Rotation.from_quat([x, y, z, w])          # scipy uses x y z w

# Your compiler uses eulerseq="zyx", so match that:
euler_zyx = r.as_euler('zyx', degrees=False)    # [Z, Y, X]
print(f"ZYX: {euler_zyx}")

# Or intrinsic (capital letters):
euler_xyz = r.as_euler('XYZ', degrees=True)
print(f"XYZ: {euler_xyz}")