import adsk.core
import os
import shutil
import numpy as np

app = adsk.core.Application.get()


def shift_obj_vertices_inplace(obj_path, dx, dy, dz, make_backup=True, scale_factor=1.0):
    """Translate all vertex positions in an OBJ file by (dx, dy, dz) and optionally scale.
    
    Args:
        obj_path: Path to .obj file
        dx, dy, dz: Translation offsets (in meters) - negative COM to center mesh at origin
        make_backup: Whether to create a .bak file
        scale_factor: Scale factor to apply to vertices (1/SCALE converts mm to m)
    """
    if not os.path.isfile(obj_path):
        return False
    bak_path = obj_path + ".bak"
    if make_backup and not os.path.exists(bak_path):
        try:
            shutil.copyfile(obj_path, bak_path)
        except:
            pass
    out_lines = []
    changed = 0
    with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        x, y, z = map(float, parts[1:4])
                        # Scale first (cm to m), then translate to center at origin
                        x = x * scale_factor + dx
                        y = y * scale_factor + dy
                        z = z * scale_factor + dz
                        out_lines.append(f"v {x:.9f} {y:.9f} {z:.9f}\n")
                        changed += 1
                        continue
                    except:
                        pass
            out_lines.append(line)
    with open(obj_path, 'w', encoding='utf-8') as f:
        f.writelines(out_lines)
    return changed > 0

def shift_and_rotate_obj_vertices_inplace(obj_path, translation, rotation_matrix, make_backup=True, scale_factor=1.0):
    """Transform all vertex positions in an OBJ file: scale, rotate to principal axes, then translate to origin.
    
    Args:
        obj_path: Path to .obj file
        translation: Tuple (dx, dy, dz) in meters - negative COM to center mesh at origin
        rotation_matrix: 3x3 numpy array - rotation to align with principal axes
        make_backup: Whether to create a .bak file
        scale_factor: Scale factor to apply to vertices (1/SCALE converts cm to m)
    """
    if not os.path.isfile(obj_path):
        return False
    bak_path = obj_path + ".bak"
    if make_backup and not os.path.exists(bak_path):
        try:
            shutil.copyfile(obj_path, bak_path)
        except:
            pass
    
    out_lines = []
    changed = 0
    dx, dy, dz = translation
    
    with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        x, y, z = map(float, parts[1:4])
                        
                        # Step 1: Scale from cm to meters
                        x *= scale_factor
                        y *= scale_factor
                        z *= scale_factor
                        
                        # Step 2: Apply rotation to align with principal axes
                        # Transpose of rotation matrix (inverse for rotation) to rotate FROM world TO principal axes
                        vertex = np.array([x, y, z])
                        rotated = rotation_matrix.T @ vertex
                        
                        # Step 3: Translate to center at origin
                        x_final = rotated[0] + dx
                        y_final = rotated[1] + dy
                        z_final = rotated[2] + dz
                        
                        out_lines.append(f"v {x_final:.9f} {y_final:.9f} {z_final:.9f}\n")
                        changed += 1
                        continue
                    except Exception as e:
                        app.log(f"Error processing vertex: {e}")
                        pass
            out_lines.append(line)
    
    with open(obj_path, 'w', encoding='utf-8') as f:
        f.writelines(out_lines)
    return changed > 0
