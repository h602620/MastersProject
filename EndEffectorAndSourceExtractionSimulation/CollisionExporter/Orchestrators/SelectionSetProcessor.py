import adsk.core
import os
import numpy as np
from scipy.spatial.transform import Rotation
from Helpers.ComponentExporters import export_visual_mesh_to_obj
from Helpers.ComponentCollector import collect_visual_bodies_from_selection_set
from Helpers.TransformationHelpers import calculate_body_position, transform_visual_mesh
from Helpers.FormattingHelpers import parse_site_name, parse_visual_selection_set, get_visual_naming_and_paths
from Services.DatabaseInsertion import (
    get_or_create_class_id,
    insert_visual,
    insert_mass_properties,
    store_visual_data_in_database
)
from Helpers.ComputationHelpers import compute_and_package_mass_properties
from Constants.Constants import CM_TO_M_SCALE
import numpy as np
from scipy.spatial.transform import Rotation
from Methods.Massproperties import MassProperties

app = adsk.core.Application.get()

def process_visual_selection_set(selection_set, export_folder, class_centers, cur):
    """Process a visual selection set and export to Visuals folder - mesh centered at COM with principal axes aligned.
    Returns mass properties data for reuse by collision export."""
    try:
        is_visual, class_name, component_name, is_class_visual = parse_visual_selection_set(selection_set.name)
        
        if not is_visual:
            return None
        
        app.log(f"Processing visual selection set: {selection_set.name}")
        app.log(f"  Class: {class_name}, Component: {component_name}, Class-wide: {is_class_visual}")
        
        # Get class center and class ID
        class_center = class_centers.get(class_name)
        class_id = get_or_create_class_id(cur, class_name)
        
        # Generate naming and paths
        clean_name, folder_name, visuals_folder, rel_obj_path = get_visual_naming_and_paths(
            class_name, component_name, is_class_visual, export_folder
        )
        
        # Collect all visual bodies from selection set
        visual_bodies = collect_visual_bodies_from_selection_set(selection_set)
        
        if not visual_bodies:
            app.log(f"No visual bodies found in selection set: {selection_set.name}")
            return None

        # Compute mass properties
        density = 1000.0  # Default density: water (1000 kg/m³)
        mass_props_data = compute_and_package_mass_properties(
            visual_bodies, density, folder_name, clean_name
        )
        
        # Export mesh to OBJ
        obj_path = export_visual_mesh_to_obj(visual_bodies, visuals_folder, clean_name)
        if not obj_path:
            return None
        
        # Transform mesh to be centered at COM with principal axes aligned
        if not transform_visual_mesh(obj_path, mass_props_data):
            return None
        
        # Calculate body position relative to class center
        body_position = calculate_body_position(
            mass_props_data['com_world'], class_center, class_name
        )
        
        # Store visual data and mass properties in database
        store_visual_data_in_database(
            cur, class_id, component_name, clean_name, rel_obj_path,
            folder_name, is_class_visual, body_position,
            mass_props_data['principal_axes_matrix'], mass_props_data, class_center
        )

        app.log(f"Successfully exported visual: {clean_name} to {visuals_folder}")
        
        # Return mass properties data for collision export to reuse
        return folder_name, MassProperties(
            mass=mass_props_data['mass'],
            density=density,
            com_world=mass_props_data['com_world'],
            moments=mass_props_data['moments'],
            principal_moments=mass_props_data['principal_moments'],
            principal_quat=mass_props_data['principal_quat'],
            principal_axes_matrix=mass_props_data['principal_axes_matrix']
        )
        
    except Exception as e:
        app.log(f"Error processing visual selection set {selection_set.name}: {e}")
        return None