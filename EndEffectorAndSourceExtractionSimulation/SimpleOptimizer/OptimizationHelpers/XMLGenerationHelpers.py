import xml.etree.ElementTree as ET
import mujoco
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass
import tempfile
import os


@dataclass
class InertialScales:
    """Container for inertial property scaling parameters"""
    mass: float = 1.0
    ixx: float = 1.0
    iyy: float = 1.0
    izz: float = 1.0
    
    def __post_init__(self):
        """Validate scales are positive"""
        if any(s <= 0 for s in [self.mass, self.ixx, self.iyy, self.izz]):
            raise ValueError("All scales must be positive")
    
    def __repr__(self):
        return (f"InertialScales(mass={self.mass:.3f}×, "
                f"ixx={self.ixx:.3f}×, iyy={self.iyy:.3f}×, izz={self.izz:.3f}×)")


def create_model_with_friction(model_path, friction_value, friction_component='slide'):
    """
    Create a modified XML with updated Source friction and return model.
    
    Args:
        model_path: Path to the original XML file
        friction_value: Friction coefficient to update
        friction_component: Which friction component to update ('slide', 'spin', or 'roll')
                           Defaults to 'slide' (first component)
        
    Returns:
        model: MjModel with modified friction
        temp_path: Path to temporary XML file (needs to be kept until model is used)
    """
    # Map component names to indices
    component_index = {
        'slide': 0,
        'spin': 1,
        'roll': 2
    }
    
    if friction_component not in component_index:
        raise ValueError(f"friction_component must be one of {list(component_index.keys())}")
    
    idx = component_index[friction_component]
    
    # Read the original XML
    tree = ET.parse(model_path)
    root = tree.getroot()
    
    # Find and update EE_Cylinderbased_Gripper_cylinder_class and EE_Cylinderbased_Gripper_collision_class
    for default_elem in root.findall('.//default'):
        class_name = default_elem.get('class')
        
        if class_name in ['EE_Cylinderbased_Gripper_cylinder_class', 'EE_Cylinderbased_Gripper_collision_class']:
            geom_elem = default_elem.find('geom')
            if geom_elem is not None:
                # Update friction triplet (slide, spin, roll)
                old_friction = geom_elem.get('friction', '1.35 0.3 0.05')
                friction_parts = old_friction.split()
                
                # Update the specified component
                friction_parts[idx] = f"{friction_value:.6f}"
                new_friction = ' '.join(friction_parts)
                geom_elem.set('friction', new_friction)

    # Write to temporary file IN THE SAME DIRECTORY as original
    # This ensures relative includes still work
    original_path = Path(model_path)
    temp_path = original_path.parent / f"_temp_friction_{friction_component}_{friction_value:.6f}.xml"
    
    tree.write(temp_path, encoding='utf-8', xml_declaration=True)
    
    # Load model from modified XML
    model = mujoco.MjModel.from_xml_path(str(temp_path))
    
    return model, str(temp_path)


def scale_body_inertial_properties(root: ET.Element, 
                                   body_name: str, 
                                   scales: InertialScales,
                                   verbose: bool = False) -> int:
    """
    Recursively scale mass and inertia for a body and all its sub-bodies.
    Enforces MuJoCo's mjMINVAL minimum (1e-6) for all values.
    
    Args:
        root: XML root element
        body_name: Name of the body to modify (will also modify all children)
        scales: InertialScales object with mass, ixx, iyy, izz multipliers
        verbose: Print modifications
        
    Returns:
        Number of bodies modified
    """
    # MuJoCo's minimum value for mass and inertia
    MJ_MINVAL = 1e-9
    
    def scale_inertial_element(body_elem: ET.Element, body_name: str) -> bool:
        """Scale the inertial properties of a single body element"""
        inertial = body_elem.find('inertial')
        
        if inertial is None:
            if verbose:
                print(f"  ⚠️  Body '{body_name}' has no <inertial> element, skipping")
            return False
        
        # Scale mass
        mass_str = inertial.get('mass')
        if mass_str:
            old_mass = float(mass_str)
            new_mass = max(old_mass * scales.mass, MJ_MINVAL)
            inertial.set('mass', f"{new_mass:.9f}")
            if verbose:
                clamped = " (clamped to mjMINVAL)" if new_mass == MJ_MINVAL else ""
                print(f"  ✓ Body '{body_name}': mass {old_mass:.6f} → {new_mass:.6f} kg ({scales.mass:.3f}×){clamped}")
        
        # Scale diagonal inertia (IXX, IYY, IZZ) - each with its own scale
        diag_str = inertial.get('diaginertia')
        if diag_str:
            parts = diag_str.split()
            if len(parts) == 3:
                ixx, iyy, izz = map(float, parts)
                new_ixx = max(ixx * scales.ixx, MJ_MINVAL)
                new_iyy = max(iyy * scales.iyy, MJ_MINVAL)
                new_izz = max(izz * scales.izz, MJ_MINVAL)
                inertial.set('diaginertia', f"{new_ixx:.9f} {new_iyy:.9f} {new_izz:.9f}")
                if verbose:
                    ixx_clamped = " (clamped)" if new_ixx == MJ_MINVAL else ""
                    iyy_clamped = " (clamped)" if new_iyy == MJ_MINVAL else ""
                    izz_clamped = " (clamped)" if new_izz == MJ_MINVAL else ""
                    print(f"    - IXX: {ixx:.6f} → {new_ixx:.6f} kg⋅m² ({scales.ixx:.3f}×){ixx_clamped}")
                    print(f"    - IYY: {iyy:.6f} → {new_iyy:.6f} kg⋅m² ({scales.iyy:.3f}×){iyy_clamped}")
                    print(f"    - IZZ: {izz:.6f} → {new_izz:.6f} kg⋅m² ({scales.izz:.3f}×){izz_clamped}")
        
        return True
    
    def recursive_scale(body_elem: ET.Element, count: int = 0) -> int:
        """Recursively scale this body and all children"""
        current_name = body_elem.get('name', 'unnamed')
        
        # Scale this body
        if scale_inertial_element(body_elem, current_name):
            count += 1
        
        # Recursively scale all child bodies
        for child_body in body_elem.findall('body'):
            count = recursive_scale(child_body, count)
        
        return count
    
    # Find the target body in the worldbody
    worldbody = root.find('worldbody')
    if worldbody is None:
        raise ValueError("No <worldbody> found in XML")
    
    target_body = None
    for body in worldbody.iter('body'):
        if body.get('name') == body_name:
            target_body = body
            break
    
    if target_body is None:
        raise ValueError(f"Body '{body_name}' not found in XML")
    
    if verbose:
        print(f"\n=== Scaling inertial properties for '{body_name}' and sub-bodies ===")
        print(f"{scales}")
        print(f"Enforcing mjMINVAL = {MJ_MINVAL:.2e} for all values")
    
    # Recursively scale the body and its children
    modified_count = recursive_scale(target_body)
    
    if verbose:
        print(f"✓ Modified {modified_count} bodies\n")
    
    return modified_count


def create_model_with_inertial_params(model_path: str,
                                      body_name: str,
                                      scales: InertialScales,
                                      verbose: bool = False) -> tuple[mujoco.MjModel, str]:
    """
    Create a modified XML with scaled inertial properties and return model.
    Automatically enforces MuJoCo's mjMINVAL (1e-6) for all mass and inertia values.
    
    Args:
        model_path: Path to the original XML file
        body_name: Name of body to modify (including sub-bodies)
        scales: InertialScales object with mass, ixx, iyy, izz multipliers
        verbose: Print modifications
        
    Returns:
        model: MjModel with modified inertial properties
        temp_path: Path to temporary XML file
    """
    # Parse XML
    tree = ET.parse(model_path)
    root = tree.getroot()
    
    # Scale inertial properties (with mjMINVAL enforcement)
    scale_body_inertial_properties(root, body_name, scales, verbose)
    
    # Write to temporary file in same directory
    original_path = Path(model_path)
    temp_path = original_path.parent / (f"_temp_inertial_m{scales.mass:.3f}_"
                                        f"ixx{scales.ixx:.3f}_iyy{scales.iyy:.3f}_izz{scales.izz:.3f}.xml")
    
    tree.write(temp_path, encoding='utf-8', xml_declaration=True)
    
    # Load model
    try:
        model = mujoco.MjModel.from_xml_path(str(temp_path))
    except ValueError as e:
        # If still failing, print helpful error message
        print(f"\n❌ Error loading model even after mjMINVAL enforcement!")
        print(f"Error: {e}")
        print(f"Temp file: {temp_path}")
        print(f"Scales used: {scales}")
        raise
    
    return model, str(temp_path)
