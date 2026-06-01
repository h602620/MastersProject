import adsk.core
import os
import numpy as np

from Constants.Constants import CM_TO_M_SCALE
from Helpers.ObjTransformations import shift_and_rotate_obj_vertices_inplace

app = adsk.core.Application.get()

def calculate_body_position(com_world, class_center, class_name):
    """Calculate body position relative to class center.
    
    Args:
        com_world: Tuple (x, y, z) COM in world coordinates (meters)
        class_center: Class center point object or None
        class_name: Name of the class (for logging)
        
    Returns:
        tuple: (x, y, z) body position in meters
    """
    if class_center:
        body_position = (
            com_world[0] - (class_center.x / CM_TO_M_SCALE),
            com_world[1] - (class_center.y / CM_TO_M_SCALE),
            com_world[2] - (class_center.z / CM_TO_M_SCALE)
        )
        app.log(f"Body positioned at COM relative to class center '{class_name}': ({body_position[0]:.6f}, {body_position[1]:.6f}, {body_position[2]:.6f}) m")
    else:
        body_position = com_world
        app.log(f"No class center found, body positioned at absolute COM: ({body_position[0]:.6f}, {body_position[1]:.6f}, {body_position[2]:.6f}) m")
    
    return body_position

def transform_visual_mesh(obj_path, mass_props_data):
    """Transform visual mesh to be centered at COM with principal axes aligned.
    
    Args:
        obj_path: Path to OBJ file to transform
        mass_props_data: Dictionary containing mass properties (com_world, principal_axes_matrix)
        
    Returns:
        bool: True if transformation succeeded, False otherwise
    """
    import os  # Ensure os is available at runtime
    
    if not os.path.exists(obj_path):
        app.log(f"OBJ file not found: {obj_path}")
        return False
        
    try:
        com_world = mass_props_data['com_world']
        principal_axes_matrix = mass_props_data['principal_axes_matrix']
        
        # Compute COM in principal frame by rotating COM vector
        com_in_principal = principal_axes_matrix.T @ np.array(com_world)
        
        # Translation to center at origin (after rotation)
        translation = (-com_in_principal[0], -com_in_principal[1], -com_in_principal[2])
        
        shift_and_rotate_obj_vertices_inplace(
            obj_path, 
            translation, 
            principal_axes_matrix, 
            make_backup=False, 
            scale_factor=1.0/CM_TO_M_SCALE
        )
        app.log(f"Transformed visual mesh: rotated to principal axes and centered at COM")
        return True
        
    except Exception as e:
        app.log(f"Error transforming mesh: {e}")
        import traceback
        app.log(traceback.format_exc())
        return False