import adsk.core
import os

from Constants.Constants import CM_TO_M_SCALE

app = adsk.core.Application.get()


def parse_site_name(point_name):
    """Parse construction point name into class, name, and type components.
    
    Args:
        point_name: Full name of the construction point (e.g., "EE Camera", "Source Center", "EE Spring Camera")
        
    Returns:
        tuple: (class_name, name, full_name, site_type) or None if should be excluded
        - class_name: First word (e.g., "EE")
        - name: Middle words if any, or same as site_type (e.g., "Spring Camera" or "Camera")
        - full_name: Original point name
        - site_type: Last word (e.g., "Camera", "Center")
    """
    # Exclude points that start with "point" (case insensitive)
    if point_name.lower().startswith("point"):
        return None
    
    # Split by space and take first part as class, rest as name
    parts = point_name.strip().split()
    
    if len(parts) == 1:
        # Single word - use as class, name, and type
        return (parts[0], parts[0], point_name, parts[0])
    elif len(parts) == 2:
        # Two words - first is class, second is both name and type
        class_name = parts[0]
        site_type = parts[1]
        name = site_type
        return (class_name, name, point_name, site_type)
    elif len(parts) >= 3:
        # Multiple words - first is class, last is type, middle words are name
        class_name = parts[0]
        site_type = parts[-1]
        name = " ".join(parts[1:])  # Everything except first word
        return (class_name, name, point_name, site_type)
    else:
        # Empty or invalid name
        return None



def get_visual_naming_and_paths(class_name, component_name, is_class_visual, export_folder):
    """Generate clean names, folder names, and paths for visual exports.
    
    Args:
        class_name: Name of the class (e.g., "EE", "CU")
        component_name: Name of the component (e.g., "Gripper", "Spring Ring") or None for class visuals
        is_class_visual: Boolean indicating if this is a class-wide visual
        export_folder: Root export folder path
        
    Returns:
        tuple: (clean_name, folder_name, visuals_folder, rel_obj_path)
    """
    if is_class_visual:
        clean_name = f"{class_name}_Visual"
        folder_name = class_name
    else:
        clean_name = f"{class_name}_{component_name.replace(' ', '_')}_Visual"
        folder_name = f"{class_name}_{component_name.replace(' ', '_')}"
    
    # Create Visuals folder structure
    visuals_folder = os.path.join(export_folder, "Visuals", folder_name)
    os.makedirs(visuals_folder, exist_ok=True)
    
    # Relative path for database storage
    rel_obj_path = f"Visuals/{folder_name}/{clean_name}.obj"
    
    return clean_name, folder_name, visuals_folder, rel_obj_path




def parse_visual_selection_set(selection_set_name):
    """
    Parse visual selection set names to extract class and component information.
    Returns: (is_visual, class_name, component_name, is_class_visual)
    
    Examples:
    - "CU Spring Ring Visual" -> (True, "CU", "Spring Ring", False)
    - "CU Visual" -> (True, "CU", None, True)
    - "Source Visual" -> (True, "Source", None, True)
    - "EE Gripper Visual" -> (True, "EE", "Gripper", False)
    """
    if not selection_set_name.endswith(" Visual"):
        return False, None, None, False
    
    # Remove " Visual" from the end
    base_name = selection_set_name[:-7].strip()
    
    # Split into parts
    parts = base_name.split()
    
    if len(parts) == 1:
        # Class-only visual (e.g., "CU Visual", "Source Visual")
        return True, parts[0], None, True
    else:
        # Component-specific visual (e.g., "CU Spring Ring Visual")
        class_name = parts[0]
        component_name = " ".join(parts[1:])
        return True, class_name, component_name, False

