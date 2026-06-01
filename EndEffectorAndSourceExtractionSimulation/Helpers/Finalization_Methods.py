import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import Set, Optional


def save_xml(mujoco_root, output_path: str) -> None:
    """Save the generated MuJoCo XML to a file"""
    rough_string = ET.tostring(mujoco_root, 'unicode')
    reparsed = minidom.parseString(rough_string)
    pretty_xml = reparsed.toprettyxml(indent="  ")
    pretty_xml = '\n'.join([line for line in pretty_xml.split('\n') if line.strip()])
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write(pretty_xml)

def print_asset_summary(instances) -> None:
    print(f"\n=== Asset Summary ===")
    total_visual = sum(len(getattr(inst, 'visual_meshes', [])) for inst in instances)
    total_collision = sum(len(getattr(inst, 'collision_meshes', [])) for inst in instances)
    total_materials = sum(len(getattr(inst, 'materials', [])) for inst in instances)
    print(f"Total visual meshes: {total_visual}")
    print(f"Total collision meshes: {total_collision}")
    print(f"Total materials: {total_materials}")
    for inst in instances:
        visual_count = len(getattr(inst, 'visual_meshes', []))
        collision_count = len(getattr(inst, 'collision_meshes', []))
        material_count = len(getattr(inst, 'materials', []))
        print(f"  {inst.clean_name}: {visual_count} visual, {collision_count} collision, {material_count} materials")


def generate_scene_xml(model_file: str, 
                       output_path: str = "output/scene.xml",
                       scene_name: str = "CERN_Assembly_Scene",
                       center: str = "0 0 0.3",
                       extent: str = "2.0",
                       sky_rgb1: str = "0.4 0.6 0.8",
                       sky_rgb2: str = "0 0 0",
                       ground_rgb1: str = "0.2 0.3 0.4",
                       ground_rgb2: str = "0.1 0.2 0.3",
                       light_pos: str = "0 0 1.5",
                       light_dir: str = "0 0 -1") -> str:
    """Generate a scene XML file that includes the main model with lighting and environment.
    
    Args:
        model_file: Path to the main model XML file to include
        output_path: Where to save the scene XML
        scene_name: Name for the scene model
        center: Center point for camera statistics
        extent: Extent for camera statistics
        sky_rgb1: Top color of skybox gradient
        sky_rgb2: Bottom color of skybox gradient
        ground_rgb1: First color of ground checker pattern
        ground_rgb2: Second color of ground checker pattern
        light_pos: Position of directional light
        light_dir: Direction of directional light
        
    Returns:
        Path to the generated scene file
    """
    # Create root element
    root = ET.Element('mujoco')
    root.set('model', scene_name)
    
    # Include the main model
    include = ET.SubElement(root, 'include')
    include.set('file', model_file)
    
    # Add visual settings
    visual = ET.SubElement(root, 'visual')
    
    headlight = ET.SubElement(visual, 'headlight')
    headlight.set('diffuse', '0.6 0.6 0.6')
    headlight.set('ambient', '0.3 0.3 0.3')
    headlight.set('specular', '0 0 0')
    
    rgba = ET.SubElement(visual, 'rgba')
    rgba.set('haze', '0.4 0.6 0.8 0.3') 
    
    global_elem = ET.SubElement(visual, 'global')
    global_elem.set('azimuth', '120')
    global_elem.set('elevation', '-20')
    
    # Add statistic for camera
    statistic = ET.SubElement(root, 'statistic')
    statistic.set('center', center)
    statistic.set('extent', extent)
    
    # Add scene assets (skybox and ground)
    asset = ET.SubElement(root, 'asset')
    
    # Skybox texture
    skybox_texture = ET.SubElement(asset, 'texture')
    skybox_texture.set('type', 'skybox')
    skybox_texture.set('builtin', 'gradient')
    skybox_texture.set('rgb1', sky_rgb1)
    skybox_texture.set('rgb2', sky_rgb2)
    skybox_texture.set('width', '512')
    skybox_texture.set('height', '3072')
    
    # Ground plane texture
    ground_texture = ET.SubElement(asset, 'texture')
    ground_texture.set('type', '2d')
    ground_texture.set('name', 'groundplane')
    ground_texture.set('builtin', 'checker')
    ground_texture.set('mark', 'edge')
    ground_texture.set('rgb1', ground_rgb1)
    ground_texture.set('rgb2', ground_rgb2)
    ground_texture.set('markrgb', '0.8 0.8 0.8')
    ground_texture.set('width', '300')
    ground_texture.set('height', '300')
    
    # Ground plane material
    ground_material = ET.SubElement(asset, 'material')
    ground_material.set('name', 'groundplane')
    ground_material.set('texture', 'groundplane')
    ground_material.set('texuniform', 'true')
    ground_material.set('texrepeat', '0.1 0.1') 
    ground_material.set('reflectance', '0.2')
    
    # Add worldbody with light and floor
    worldbody = ET.SubElement(root, 'worldbody')
    
    # Directional light
    light = ET.SubElement(worldbody, 'light')
    light.set('pos', light_pos)
    light.set('dir', light_dir)
    light.set('directional', 'true')
    
    # Ground plane
    floor = ET.SubElement(worldbody, 'geom')
    floor.set('name', 'floor')
    floor.set('size', '0 0 0.05')
    floor.set('type', 'plane')
    floor.set('material', 'groundplane')
    floor.set("pos", "0 0 -9")
    
    # Save the scene XML
    save_xml(root, output_path)
    
    print(f"\n{'='*60}")
    print(f"SCENE GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"Scene file: {output_path}")
    print(f"Includes: {model_file}")
    print(f"Camera center: {center}")
    print(f"Camera extent: {extent}")
    print(f"{'='*60}\n")
    
    return output_path


def generate_scene_xml_minimal(model_file: str, 
                               output_path: str = "output/scene.xml",
                               scene_name: str = "CERN_Assembly_Scene") -> str:
    """Generate a minimal scene XML with default CERN assembly settings.
    
    Args:
        model_file: Path to the main model XML file to include
        output_path: Where to save the scene XML
        scene_name: Name for the scene model
        
    Returns:
        Path to the generated scene file
    """
    return generate_scene_xml(
        model_file=model_file,
        output_path=output_path,
        scene_name=scene_name,
        center="0 0 0.5",  # Center slightly above ground
        extent="3.0",       # Large enough to see full assembly
        sky_rgb1="0.4 0.6 0.8",  # Lighter blue sky
        sky_rgb2="0.1 0.1 0.2",  # Dark blue/black
        ground_rgb1="0.3 0.3 0.35",  # Industrial gray
        ground_rgb2="0.2 0.2 0.25",  # Darker gray
        light_pos="0 0 2.0",  # Light from above
        light_dir="0 0 -1"    # Pointing down
    )
