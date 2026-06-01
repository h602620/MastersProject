import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
from typing import Any, Optional, Tuple

def add_spring_joint_for_selection_set(
    body: ET.Element, 
    selection_set: Any, 
    principal_quat: Optional[tuple] = None,
    com_world: Optional[np.ndarray] = None,
    joint_pos_world: Optional[Tuple[float, float, float]] = None
) -> int:
    """Add a standardized Y-slide spring joint with axis and position transformed to body's principal frame.
    
    Args:
        body: Body element to add joint to
        selection_set: SelectionSet object
        principal_quat: Quaternion (qw, qx, qy, qz) representing body's principal axis orientation
        com_world: Component's COM in world coordinates (for position transformation)
        joint_pos_world: Joint position in world coordinates (if None, uses body origin)
    
    Returns:
        1 if a joint was added, otherwise 0
    """
    name = getattr(selection_set, "clean_name", None)
    if not name:
        return 0

    # Define world axis that the spring should slide along (Y-axis)
    world_axis = np.array([0, 1, 0])
    
    # Default joint position (at body origin in body frame)
    joint_pos_body = np.array([0.0, 0.0, 0.0])
    
    # Transform axis and position to body frame if principal quaternion is provided
    if principal_quat is not None:
        qw, qx, qy, qz = principal_quat
        rotation = R.from_quat([qx, qy, qz, qw])  # scipy uses [x,y,z,w]
        # Body-to-world rotation, so we need world-to-body (inverse)
        world_to_body = rotation.inv()
        body_axis = world_to_body.apply(world_axis)
        
        # Transform joint position if provided
        if joint_pos_world is not None and com_world is not None:
            # Make position relative to COM
            joint_pos_rel = np.array(joint_pos_world) - com_world
            # Transform to body frame
            joint_pos_body = world_to_body.apply(joint_pos_rel)
    else:
        # Fallback: use world axis (no transformation)
        body_axis = world_axis

    if name == "CU_Spring_Ring":
        slide_joint = ET.SubElement(body, 'joint')
        slide_joint.set('name', f"{name}_Y_Slide")
        slide_joint.set('type', 'slide')
        slide_joint.set("limited", "true")
        slide_joint.set('pos', f"{joint_pos_body[0]:.6f} {joint_pos_body[1]:.6f} {joint_pos_body[2]:.6f}")
        slide_joint.set('axis', f"{body_axis[0]:.6f} {body_axis[1]:.6f} {body_axis[2]:.6f}")
        slide_joint.set('stiffness', '300')
        slide_joint.set('springref', '0.001')
        slide_joint.set('damping', '0.1')
        slide_joint.set('range', '-0.0007 0.00056')
        print(f"  Added Y-axis spring joint to {name}")
        print(f"    Transformed axis: [{body_axis[0]:.3f}, {body_axis[1]:.3f}, {body_axis[2]:.3f}]")
        print(f"    Transformed pos: [{joint_pos_body[0]:.6f}, {joint_pos_body[1]:.6f}, {joint_pos_body[2]:.6f}]")
        return 1

    if name == "EE_Outer_Spring_Ring":
        slide_joint = ET.SubElement(body, 'joint')
        slide_joint.set('name', f"{name}_Y_Slide")
        slide_joint.set('type', 'slide')
        slide_joint.set("limited", "true")
        slide_joint.set('pos', f"{joint_pos_body[0]:.6f} {joint_pos_body[1]:.6f} {joint_pos_body[2]:.6f}")
        slide_joint.set('axis', f"{body_axis[0]:.6f} {body_axis[1]:.6f} {body_axis[2]:.6f}")
        slide_joint.set('stiffness', '500')
        slide_joint.set('springref', '-0.004')
        slide_joint.set('damping', '0.1')
        slide_joint.set('range', '0.042 0.070')
        print(f"  Added Y-axis spring joint to {name}")
        print(f"    Transformed axis: [{body_axis[0]:.3f}, {body_axis[1]:.3f}, {body_axis[2]:.3f}]")
        print(f"    Transformed pos: [{joint_pos_body[0]:.6f}, {joint_pos_body[1]:.6f}, {joint_pos_body[2]:.6f}]")
        return 1

    return 0