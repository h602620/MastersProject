import os
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R

def add_include_if_valid(parent_element, file_path):
    """Add an <include> element only if the file exists and is non-empty."""
    if file_path and os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        include_elem = ET.SubElement(parent_element, 'include')
        # Use forward slashes for the include path
        include_elem.set('file', file_path.replace('\\', '/'))
    else:
        print(f"Warning: Skipping empty or missing file '{file_path}'")

def extract_pose_data(selection_set) -> tuple:
    """Extract position and quaternion from SelectionSet object"""
    # Extract position from SelectionSet translation
    position = selection_set.translation
    
    # Convert rotation matrix to quaternion (w, x, y, z format for MuJoCo)
    rotation_matrix = selection_set.rotation
    rotation = R.from_matrix(rotation_matrix)
    quaternion = rotation.as_quat()  # Returns [x, y, z, w]
    
    # Convert to MuJoCo format [w, x, y, z]
    quaternion_mujoco = [quaternion[3], quaternion[0], quaternion[1], quaternion[2]]
    
    return position, quaternion_mujoco

def write_xml_with_newlines(element: ET.Element, output_path: str):
    """Write XML to file with newlines and indentation between mesh elements"""
    from xml.dom import minidom
    rough_string = ET.tostring(element, 'unicode')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ")
    # Remove empty lines
    pretty_xml = '\n'.join([line for line in pretty_xml.split('\n') if line.strip()])
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)

def return_mujoco_pos(position) -> str:
    """Return position string formatted for MuJoCo XML"""
    if isinstance(position, (list, tuple, np.ndarray)):
        return f"{position[0]:.6f} {position[1]:.6f} {position[2]:.6f}"
    else:
        return f"{position:.6f} {position:.6f} {position:.6f}"

def return_mujoco_quat(quaternion) -> str:
    """Return quaternion string formatted for MuJoCo XML (w, x, y, z)"""
    return f"{quaternion[0]:.6f} {quaternion[1]:.6f} {quaternion[2]:.6f} {quaternion[3]:.6f}"
