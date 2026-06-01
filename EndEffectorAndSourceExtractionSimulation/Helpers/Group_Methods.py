import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Optional, Set, List, Union
from Helpers.Formatation_Methods import return_mujoco_pos, write_xml_with_newlines, add_include_if_valid
from Models.SelectionSet import SelectionSet, MeshReference
import numpy as np
from scipy.spatial.transform import Rotation as R
from Models.MuJoCoObjects.MuJoCoMaterial import MuJoCoMaterial

def scan_obj_files_for_component(clean_name: str, obj_folder: Optional[str] = None, visuals_path: str = "") -> Dict[str, Any]:
    """Scan OBJ files for a component and return visual and collision meshes
    
    Visual meshes come from: visuals_path (from database mapping)
    Collision meshes come from: Assemblyfiles/clean_name/clean_name/
    """
    visual_meshes = []
    collision_meshes = []
    
    # Scan for visual meshes using visuals_path from database
    if visuals_path:
        visual_dir = Path(visuals_path)
        print(f"  Scanning for component visuals in: {visual_dir}")
        
        if visual_dir.exists() and visual_dir.is_dir():
            for entry in os.listdir(visual_dir):
                if entry.lower().endswith(".obj"):
                    full_path = visual_dir / entry
                    if full_path.is_file() and 'collision' not in entry.lower():
                        try:
                            relative_path = os.path.relpath(str(full_path), start=os.getcwd())
                        except ValueError:
                            relative_path = str(full_path)
                        relative_path = relative_path.replace("\\", "/")
                        
                        mesh_info = {
                            'name': full_path.stem,
                            'relative_path': relative_path,
                            'file': relative_path
                        }
                        visual_meshes.append(mesh_info)
                        print(f"    ✓ Found component visual: {mesh_info['name']} at {mesh_info['relative_path']}")
        else:
            print(f"    ✗ Directory does not exist: {visual_dir}")
    else:
        print(f"    ⚠ No visuals_path provided for {clean_name}")
    
    # Scan for collision meshes in Assemblyfiles/clean_name/clean_name/
    collision_dir = Path("Assemblyfiles") / clean_name / clean_name
    if collision_dir.exists() and collision_dir.is_dir():
        for entry in os.listdir(collision_dir):
            if entry.lower().endswith(".obj") and 'collision' in entry.lower():
                full_path = collision_dir / entry
                if full_path.is_file():
                    try:
                        relative_path = os.path.relpath(str(full_path), start=os.getcwd())
                    except ValueError:
                        relative_path = str(full_path)
                    relative_path = relative_path.replace("\\", "/")
                    
                    mesh_info = {
                        'name': full_path.stem,
                        'relative_path': relative_path,
                        'file': relative_path
                    }
                    collision_meshes.append(mesh_info)
                    print(f"    ✓ Found collision mesh: {mesh_info['name']} at {mesh_info['relative_path']}")
    
    print(f"  Summary for {clean_name}: {len(visual_meshes)} visual, {len(collision_meshes)} collision")
    
    return {
        'visual_meshes': visual_meshes,
        'collision_meshes': collision_meshes
    }

def discover_and_populate_meshes_for_selection_set(selection_set: SelectionSet) -> None:
    """Discover OBJ files and populate the SelectionSet with mesh references"""
    obj_info = scan_obj_files_for_component(
        selection_set.clean_name, 
        obj_folder=selection_set.obj_folder if selection_set.obj_folder else None,
        visuals_path=selection_set.visuals_path
    )

    material_xml_path = os.path.join("Assemblyfiles", "Visuals", selection_set.clean_name, f"{selection_set.clean_name}.xml")
    mesh_to_material = {}
    if os.path.exists(material_xml_path):
        mesh_to_material = parse_visual_xml_for_materials(material_xml_path)

    for mesh_info in obj_info.get('collision_meshes', []):
        mesh_ref = MeshReference(
            file_path=mesh_info['relative_path'],
            mesh_name=mesh_info['name'],
            mesh_type='collision'
        )
        selection_set.collision_meshes.append(mesh_ref)

def parse_visual_xml_for_materials(xml_path: str) -> Dict[str, str]:
    """Parse a visual XML file to extract mesh-to-material mappings.
    
    Args:
        xml_path: Path to the visual XML file (e.g., CU_Visual.xml)
        
    Returns:
        Dictionary mapping mesh names to material names
    """
    mesh_to_material = {}
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Find all geom elements in worldbody
        for geom in root.findall('.//body[@name]//geom[@mesh][@material]'):
            mesh_name = geom.get('mesh')
            material_name = geom.get('material')
            if mesh_name and material_name:
                mesh_to_material[mesh_name] = material_name
                
    except Exception as e:
        print(f"Warning: Could not parse {xml_path}: {e}")
    
    return mesh_to_material

def extract_materials_from_visual_xml(xml_path: str) -> Dict[str, Dict[str, str]]:
    """Extract material definitions from a visual XML file.
    
    Args:
        xml_path: Path to the visual XML file
        
    Returns:
        Dictionary mapping material names to their attributes (rgba, specular, shininess)
    """
    materials = {}
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Find all material elements in asset section
        for material in root.findall('.//asset/material[@name]'):
            name = material.get('name')
            if name:
                materials[name] = {
                    'rgba': material.get('rgba', '0.8 0.8 0.8 1.0'),
                    'specular': material.get('specular', '0.5'),
                    'shininess': material.get('shininess', '0.5')
                }
                
    except Exception as e:
        print(f"Warning: Could not extract materials from {xml_path}: {e}")
    
    return materials

def discover_class_visual_meshes(class_name: str, obj_folder: str, override_folder: str = None):
    """Discover visual meshes for a class from obj_folder/class_name/{class_name}_Visual/
    
    This function searches in the nested {class_name}_Visual/ subfolder
    
    Searches in: obj_folder/class_name/{class_name}_Visual/
    Example: Assemblyfiles/Visuals/Source/Source_Visual/
    """
    visual_meshes = []
    
    visual_dir = Path(obj_folder) / class_name / f"{class_name}_Visual"
    
    xml_path = None
    mesh_to_material = {}
    material_definitions = {}
    print("Looking at ", visual_dir)
    
    potential_xml = visual_dir / f"{class_name}_Visual.xml"
    if potential_xml.exists():
        xml_path = potential_xml
        print(f"Found material XML: {xml_path}")
        mesh_to_material = parse_visual_xml_for_materials(str(xml_path))
        material_definitions = extract_materials_from_visual_xml(str(xml_path))
    
    print(f"Scanning for class visuals in: {visual_dir}")
    
    if visual_dir.exists() and visual_dir.is_dir():
        found_count = 0
        for entry in os.listdir(visual_dir):
            if entry.lower().endswith(".obj"):
                full_path = visual_dir / entry
                # Skip collision meshes and the XML file
                if full_path.is_file() and 'collision' not in entry.lower():
                    try:
                        relative_path = os.path.relpath(str(full_path), start=os.getcwd())
                    except ValueError:
                        relative_path = str(full_path)
                    relative_path = relative_path.replace("\\", "/")
                    
                    mesh_name = full_path.stem
                    
                    # Get material name from XML mapping
                    material_name = mesh_to_material.get(mesh_name)
                    
                    material_obj = None
                    if material_name:
                        material_obj = MuJoCoMaterial(
                            name=material_name,
                            rgba=tuple(float(v) for v in material_definitions.get('rgba', '0.8 0.8 0.8 1.0').split()),
                            specular=float(material_definitions.get('specular', 0.5)),
                            shininess=float(material_definitions.get('shininess', 0.5)),
                        )

                    mesh_ref = MeshReference(
                        file_path=relative_path,
                        mesh_name=mesh_name,
                        mesh_type='visual',
                        scale=(1.0, 1.0, 1.0),
                        material=material_obj,
                    )
                    visual_meshes.append(mesh_ref)
                    
                    if material_name:
                        print(f"  ✓ Found class visual mesh: {mesh_name} with material '{material_name}'")
                    else:
                        print(f"  ✓ Found class visual mesh: {mesh_name} (no material)")
                    
                    found_count += 1
        
        if found_count == 0:
            print(f"  No .obj files found in {visual_dir}")
    else:
        print(f"  Directory does not exist: {visual_dir}")
        print(f"  WARNING: No visual meshes found for class '{class_name}'")
    
    if visual_meshes:
        print(f"  Total: Found {len(visual_meshes)} visual mesh(es) for class '{class_name}'")
    else:
        print(f"  WARNING: No visual meshes found for class '{class_name}'")
    
    # Return both meshes and material definitions
    return visual_meshes, material_definitions

def generate_xml_visual_meshes_for_selection_set(generated_mesh_files: Set[str], 
                                                selection_set: SelectionSet,
                                                global_scale: float = 1.0) -> Optional[str]:
    """Generate XML file containing visual mesh declarations for a SelectionSet"""
    if not selection_set.visual_meshes:
        return None
    
    output_dir = f"output/Visuals/{selection_set.clean_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{selection_set.clean_name}_visual_meshes.xml")
    
    if output_path not in generated_mesh_files:
        asset_elem = ET.Element('asset')
        
        for mesh_ref in selection_set.visual_meshes:
            mesh_elem = ET.SubElement(asset_elem, 'mesh')
            mesh_elem.set('name', mesh_ref.mesh_name)
            mesh_elem.set('file', mesh_ref.file_path)

            
            # Apply global scale
            scaled = (
                mesh_ref.scale[0] * global_scale,
                mesh_ref.scale[1] * global_scale,
                mesh_ref.scale[2] * global_scale
            )
            mesh_elem.set('scale', f"{scaled[0]} {scaled[1]} {scaled[2]}")
        
        write_xml_with_newlines(asset_elem, output_path)
        generated_mesh_files.add(output_path)
    
    return output_path.replace('\\', '/')

def generate_xml_collision_meshes_for_selection_set(generated_mesh_files: Set[str], 
                                                  selection_set: SelectionSet,
                                                  global_scale: float = 1.0) -> Optional[str]:
    """Generate XML file containing collision mesh declarations for a SelectionSet"""
    if not selection_set.collision_meshes:
        return None
    
    output_dir = f"output/{selection_set.clean_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{selection_set.clean_name}_collision_meshes.xml")
    
    if output_path not in generated_mesh_files:
        asset_elem = ET.Element('asset')
        
        for mesh_ref in selection_set.collision_meshes:
            mesh_elem = ET.SubElement(asset_elem, 'mesh')
            mesh_elem.set('name', mesh_ref.mesh_name)
            mesh_elem.set('file', mesh_ref.file_path)
            
            # Apply global scale
            scaled = (
                mesh_ref.scale[0] * global_scale,
                mesh_ref.scale[1] * global_scale,
                mesh_ref.scale[2] * global_scale
            )
            mesh_elem.set('scale', f"{scaled[0]} {scaled[1]} {scaled[2]}")
        
        write_xml_with_newlines(asset_elem, output_path)
        generated_mesh_files.add(output_path)
    
    return output_path.replace('\\', '/')
def generate_xml_visual_geoms(name: str,
                              visual_meshes: List[MeshReference],
                              generated_geom_files: Set[str],
                              visual_class: Optional[str] = None,
                              class_level: bool = False,
                              class_name: str = "") -> Optional[str]:
    """Generate XML file containing visual geom definitions for a class OR a selection set."""
    if not visual_meshes:
        return None

    output_dir = f"output/Visuals/{name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{name}_visual_geoms.xml")

    if output_path not in generated_geom_files:
        geoms_elem = ET.Element('root')

        for i, mesh_ref in enumerate(visual_meshes):
            geom_elem = ET.SubElement(geoms_elem, 'geom')
            geom_elem.set('name', (f"{name}_{i}_visual" if not class_level else f"{name}_class_visual_{i}"))
            geom_elem.set('type', 'mesh')
            mesh_name = mesh_ref.mesh_name if getattr(mesh_ref, 'mesh_name', None) else "unknown_mesh"
            geom_elem.set('mesh', str(mesh_name))
            geom_elem.set('mass', '0.0')
            geom_elem.set('class', str(class_name))

            if getattr(mesh_ref, 'material', None) is not None:
                geom_elem.set('material', mesh_ref.material.name)
            elif getattr(mesh_ref, 'relative_color', None):
                geom_elem.set('rgba', str(mesh_ref.relative_color))

            # Add position if not at origin
            if getattr(mesh_ref, 'relative_position', None) is not None and not np.allclose(mesh_ref.relative_position, [0, 0, 0]):
                pos = mesh_ref.relative_position
                geom_elem.set('pos', f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}")

            # Add rotation if not identity
            if getattr(mesh_ref, 'relative_rotation', None) is not None and not np.allclose(mesh_ref.relative_rotation, np.eye(3)):
                quat = R.from_matrix(mesh_ref.relative_rotation).as_quat()
                geom_elem.set('quat', f"{quat[3]:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f}")

        if len(list(geoms_elem)) > 0:
            write_xml_with_newlines(geoms_elem, output_path)
            generated_geom_files.add(output_path)
        else:
            print(f"  ⚠ No visual geoms to write for {name}; skipping file creation")
            return None

    return output_path.replace('\\', '/')

def generate_xml_collision_geoms_for_selection_set(generated_geom_files: Set[str], 
                                                  selection_set: SelectionSet, 
                                                  instance_number: int) -> Optional[str]:
    """Generate XML file containing collision geom definitions for a SelectionSet"""
    if not selection_set.collision_meshes:
        return None
    
    output_dir = f"output/{selection_set.clean_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{selection_set.clean_name}_collision_geoms.xml")
    
    if output_path not in generated_geom_files:
        geoms_elem = ET.Element('root')
        
        for i, mesh_ref in enumerate(selection_set.collision_meshes):
            geom_elem = ET.SubElement(geoms_elem, 'geom')
            geom_elem.set('name', f"{selection_set.clean_name}_collision_{i}")
            geom_elem.set('type', 'mesh')
            geom_elem.set('mesh', mesh_ref.mesh_name)
            geom_elem.set('mass', '0.0')
            geom_elem.set('density ', '0.0') 
            geom_elem.set('class', selection_set.collision_class)
        
        write_xml_with_newlines(geoms_elem, output_path)
        generated_geom_files.add(output_path)
    
    return output_path.replace('\\', '/')

def add_selection_set_assets_to_main_asset(asset: ET.Element, 
                                          selection_sets: List[SelectionSet], 
                                          used_material_names: Set[str],
                                          generated_mesh_files: Set[str],
                                          included_mesh_files: Set[str] = None,
                                          global_scale: float = 1.0,
                                          default_alpha: float = 1.0) -> None:
    """Add mesh assets and includes for SelectionSet objects to main asset section
    
    Args:
        asset: The asset XML element
        selection_sets: List of selection sets to process
        used_material_names: Set of already used material names
        generated_mesh_files: Set of already generated mesh files
        included_mesh_files: Set of already included mesh file paths (to avoid duplicates)
    """
    if included_mesh_files is None:
        included_mesh_files = set()
    
    for selection_set in selection_sets:
        visual_mesh_file = generate_xml_visual_meshes_for_selection_set(
            generated_mesh_files, selection_set, global_scale
        )
        
        if visual_mesh_file and visual_mesh_file not in included_mesh_files:
            add_include_if_valid(asset, visual_mesh_file)
            included_mesh_files.add(visual_mesh_file)
        elif visual_mesh_file in included_mesh_files:
            print(f"    ⚠ Skipping duplicate visual mesh include: {visual_mesh_file}")

        collision_mesh_file = generate_xml_collision_meshes_for_selection_set(
            generated_mesh_files, selection_set, global_scale
        )
        
        if collision_mesh_file and collision_mesh_file not in included_mesh_files:
            add_include_if_valid(asset, collision_mesh_file)
            included_mesh_files.add(collision_mesh_file)

        for mesh_ref in selection_set.visual_meshes:
            mat = getattr(mesh_ref, 'material', None)
            if mat and mat.name not in used_material_names:
                material_elem = ET.SubElement(asset, 'material')
                material_elem.set('name', mat.name)
                rgba_str = f"{mat.rgba[0]} {mat.rgba[1]} {mat.rgba[2]} {max(0.0, min(1.0, float(default_alpha)))}"
                material_elem.set('rgba', rgba_str)
                material_elem.set('specular', str(mat.specular))
                material_elem.set('shininess', str(mat.shininess))
                used_material_names.add(mat.name)


def add_component_assets(used_materials_names, generated_mesh_files, asset: ET.Element, instances) -> None:
    """Add meshes and materials for all instances to the asset section."""
    for instance in instances:
        obj_info = scan_obj_files_for_component(
            instance.clean_name, 
            obj_folder=instance.obj_folder if hasattr(instance, 'obj_folder') and instance.obj_folder else None
        )
        instance.visual_meshes = obj_info.get('visual_meshes', [])
        instance.collision_meshes = obj_info.get('collision_meshes', [])
        add_component_materials(used_materials_names, asset, instance)
        visual_file = generate_xml_visual_meshes(generated_mesh_files, instance)
        add_include_if_valid(asset, visual_file)
        collision_file = generate_xml_collision_meshes(instance)
        add_include_if_valid(asset, collision_file)

def add_component_materials(used_materials_names, asset: ET.Element, instance) -> None:
    """Add component-specific materials to the asset section"""
    if hasattr(instance, 'materials'):
        for material in instance.materials:
            unique_name = material['name']
            if unique_name not in used_materials_names:
                mat_elem = ET.SubElement(asset, 'material')
                mat_elem.set('name', unique_name)
                mat_elem.set('rgba', material['rgba'])
                mat_elem.set('specular', material['specular'])
                mat_elem.set('shininess', material['shininess'])
            used_materials_names.add(unique_name)

def generate_xml_visual_meshes(generated_mesh_files: Set[str], instance) -> str:
    """Generate an XML file containing only the visual mesh declarations for an instance"""
    output_dir = os.path.join("output", "Visuals", instance.clean_name)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{instance.clean_name}_visual_meshes.xml")

    if output_path not in generated_mesh_files:
        if hasattr(instance, 'visual_meshes') and instance.visual_meshes:
            asset_elem = ET.Element('asset')
            for mesh_data in instance.visual_meshes:
                stem = mesh_data['name']
                mesh_elem = ET.SubElement(asset_elem, 'mesh')
                mesh_elem.set('name', stem)
                mesh_elem.set('file', mesh_data['file'])

            write_xml_with_newlines(asset_elem, output_path)
            generated_mesh_files.add(output_path)

    return output_path.replace('\\', '/')

def generate_xml_collision_meshes(instance) -> str:
    """Generate an XML file containing only the collision mesh declarations for an instance"""
    collision_asset = ET.Element('asset')
    if hasattr(instance, 'collision_meshes'):
        for mesh in instance.collision_meshes:
            unique_name = mesh['name']
            mesh_elem = ET.SubElement(collision_asset, 'mesh')
            mesh_elem.set('name', unique_name)
            mesh_elem.set('file', mesh['file'])
    
    output_dir = "output/" + instance.clean_name
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{instance.clean_name}_collision_meshes.xml")
    tree = ET.ElementTree(collision_asset)
    tree.write(output_path, encoding='unicode')
    write_xml_with_newlines(collision_asset, output_path)
    return output_path

def generate_xml_class_visual_meshes(class_name: str, 
                                     visual_meshes: List[MeshReference],
                                     generated_mesh_files: Set[str],
                                     global_scale: float = 1.0) -> Optional[str]:
    """Generate XML file containing class-level visual mesh declarations
    
    Args:
        class_name: Name of the class (e.g., 'CU', 'EE', 'Source')
        visual_meshes: List of MeshReference objects for this class
        generated_mesh_files: Set to track already generated files
        
    Returns:
        Relative path to the generated XML file, or None if no meshes
    """
    if not visual_meshes:
        return None
    
    output_dir = f"output/Visuals/{class_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{class_name}_visual_meshes.xml")
    
    if output_path not in generated_mesh_files:
        asset_elem = ET.Element('asset')
        
        for mesh_ref in visual_meshes:
            mesh_elem = ET.SubElement(asset_elem, 'mesh')
            mesh_elem.set('name', mesh_ref.mesh_name)
            mesh_elem.set('file', mesh_ref.file_path)
            
            # Apply global scale
            scaled = (
                mesh_ref.scale[0] * global_scale,
                mesh_ref.scale[1] * global_scale,
                mesh_ref.scale[2] * global_scale
            )
            mesh_elem.set('scale', f"{scaled[0]} {scaled[1]} {scaled[2]}")
        
        write_xml_with_newlines(asset_elem, output_path)
        generated_mesh_files.add(output_path)
    
    return output_path.replace('\\', '/')

def generate_xml_class_visual_geoms(class_name: str,
                                    visual_meshes: List[MeshReference],
                                    generated_geom_files: Set[str]) -> Optional[str]:
    """Generate XML file containing class-level visual geom definitions"""
    if not visual_meshes:
        return None
    
    output_dir = f"output/Visuals/{class_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{class_name}_visual_geoms.xml")
    
    if output_path not in generated_geom_files:
        geoms_elem = ET.Element('root')
        
        for i, mesh_ref in enumerate(visual_meshes):
            geom_elem = ET.SubElement(geoms_elem, 'geom')
            geom_elem.set('name', f"{class_name}_class_visual_{i}")
            geom_elem.set('type', 'mesh')
            geom_elem.set('mesh', mesh_ref.mesh_name)
            geom_elem.set('mass', '0.0')
            geom_elem.set('class', 'visual_class')

            if getattr(mesh_ref, 'material', None) is not None:
                geom_elem.set('material', mesh_ref.material.name)

            # Add rotation if not identity
            if not np.allclose(mesh_ref.relative_rotation, np.eye(3)):
                quat = R.from_matrix(mesh_ref.relative_rotation).as_quat()
                geom_elem.set('quat', f"{quat[3]:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f}")
        
        write_xml_with_newlines(geoms_elem, output_path)
        generated_geom_files.add(output_path)
    
    return output_path.replace('\\', '/')
def generate_selection_set_visual_geom_file(selection_set,
                                            visual_ss_meshes,
                                            generated_geom_files,
                                            default_class: str = "visual_class"):
    """Generate visual geom file for a selection_set using its visual_class if present.
    Returns the path to the generated visual geom file (or None).
    """
    # Prefer explicit visual_class on the selection set
    if getattr(selection_set, "visual_class", None) and str(selection_set.visual_class).strip() != "":
        visual_geom_file = generate_xml_visual_geoms(
            selection_set.clean_name,
            visual_ss_meshes,
            generated_geom_files,
            class_name=selection_set.visual_class,
        )
        print("class name :", selection_set.class_name)
    else:
        visual_geom_file = generate_xml_visual_geoms(
            selection_set.clean_name,
            visual_ss_meshes,
            generated_geom_files,
            visual_class=default_class,
        )
        print("no visual class for class name :", selection_set.class_name)
    return visual_geom_file