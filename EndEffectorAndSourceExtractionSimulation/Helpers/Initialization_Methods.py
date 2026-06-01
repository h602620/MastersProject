import os
import xml.etree.ElementTree as ET
from Models.DefaultClasses import DefaultClassManager




    
# Remove or refactor this method if you still need it
# If you want to add assets, pass a list of instances as an argument


def create_root_element(model_name) -> ET.Element:
    """Create the root MuJoCo XML element with basic attributes"""
    mujoco_root = ET.Element('mujoco')
    mujoco_root.set('model', model_name)
    return mujoco_root

def add_compiler_settings(mujoco_root ) -> ET.Element:
    """Add compiler configuration to MuJoCo XML"""
    compiler = ET.SubElement(mujoco_root, 'compiler')
    compiler.set('coordinate', 'local')
    compiler.set('angle', 'radian')
    compiler.set('autolimits', 'true')
    return compiler

def add_physics_options(mujoco_root, physics_config) -> ET.Element:
    """Add physics simulation options to MuJoCo XML"""
    option = ET.SubElement(mujoco_root, 'option')
    for key, value in physics_config.items():
        option.set(key, value)
    return option

def add_size_limits(mujoco_root, size_limits) -> ET.Element:
    """Add size limits for collision detection"""
    size = ET.SubElement(mujoco_root, 'size')
    for key, value in size_limits.items():
        size.set(key, value)
    return size

def add_default_materials(used_material_names, asset: ET.Element, default_alpha: float = 1.0) -> None:
    """Add default materials to the asset section using default_alpha for opacity."""
    # RGB bases (alpha appended from default_alpha)
    default_materials = [
        ('visual_material', '0.7 0.7 0.8'),
        ('collision_material', '1.0 0.0 0.0'),
        ('fallback_material', '0.5 0.5 0.5'),
    ]
    
    alpha = max(0.0, min(1.0, float(default_alpha)))
    for mat_name, rgb in default_materials:
        if mat_name not in used_material_names:
            material = ET.SubElement(asset, 'material')
            material.set('name', mat_name)
            material.set('rgba', f"{rgb} {alpha}")
            material.set('shininess', '0.3')
            material.set('specular', '0.5')
            used_material_names.add(mat_name)
            print(f"Added default material: {mat_name} with rgba {rgb} {alpha}")

def create_default_classes(mujoco_root) -> ET.Element:
    """Create default geometry classes using DefaultClassManager"""
    manager = DefaultClassManager()
    return manager.to_xml(mujoco_root)