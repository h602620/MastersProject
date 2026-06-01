# ────────────────────────────── External imports ──────────────────────────────
import adsk.core, adsk.fusion, traceback, sqlite3, os, re, sys
import numpy as np
from scipy.spatial.transform import Rotation

script_dir = os.path.dirname(os.path.realpath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

app = adsk.core.Application.get()
ui  = app.userInterface

def reload_modules():
    import importlib
    prefixes = ("Helpers.", "Services.", "Orchestrators.", "Constants.", "Methods.")
    for m in list(sys.modules):
        if m.startswith(prefixes):
            importlib.reload(sys.modules[m])
    app.log("Reloaded modules")
reload_modules()

# ────────────────────────────── Imports ──────────────────────────────
from Constants.Constants import CM_TO_M_SCALE
from Helpers.ComponentCollector import get_all_construction_points, process_occurrence
from Helpers.ComponentExporters import collect_cylinder_data, export_cylinder_batch, export_collision_mesh_to_obj, process_construction_points_for_sites
from Helpers.ComputationHelpers import compute_mass_properties_from_bodies
from Helpers.ObjTransformations import shift_and_rotate_obj_vertices_inplace
from Helpers.FormattingHelpers import parse_site_name, parse_visual_selection_set
from Orchestrators.SelectionSetProcessor import process_visual_selection_set
from Orchestrators.CreateTables import initialize_database
from Services.DatabaseInsertion import (
    insert_default_decomposition_settings, get_or_create_class_id,
    insert_group, insert_pose)
from Methods.Massproperties import MassProperties
from Methods.SelectionSetComponents import SelectionSetComponent

def get_or_create_class_id_for_class_center(cur, class_name, class_centers):
    class_position = class_centers.get(class_name)
    if class_position:
        world_position = (class_position.x, class_position.y, class_position.z)
        return get_or_create_class_id(cur, class_name, world_position)
    return get_or_create_class_id(cur, class_name)

def build_selection_set_component(selection_set, cur, class_centers, export_folder):
    """Parse a selection set into a SelectionSetComponent with a CollisionComponent."""
    is_visual, class_name, component_name, is_class_visual = parse_visual_selection_set(selection_set.name)

    # For collision sets, class_name comes from the first word of the set name
    if not class_name:
        parts = selection_set.name.split()
        class_name = parts[0] if parts else "Unknown"
        component_name = " ".join(parts[1:]) if len(parts) > 1 else None

    clean_name = re.sub(r'\(\d+\)', '', selection_set.name.replace(' ', '_'))
    class_id = get_or_create_class_id_for_class_center(cur, class_name, class_centers)
    class_center = class_centers.get(class_name)

    ssc = SelectionSetComponent(
        name=selection_set.name,
        clean_name=clean_name,
        class_name=class_name,
        component_name=component_name,
        class_id=class_id,
        class_center=class_center,
        is_visual=is_visual,
        is_class_visual=is_class_visual
    )

    obj_path = os.path.join(export_folder, clean_name, f"{clean_name}.obj")
    rel_obj_path = f"{clean_name}/{clean_name}.obj"
    ssc.set_collision(obj_path, rel_obj_path)

    for entity in selection_set.entities:
        if isinstance(entity, adsk.fusion.BRepBody):
            cylinders = collect_cylinder_data(entity, class_id, clean_name, class_center)
            if cylinders:
                ssc.collision.cylinder_components.extend(cylinders)
            else:
                ssc.collision.non_cylinder_bodies.append(entity)
        elif isinstance(entity, adsk.fusion.Occurrence):
            occ_cylinders, occ_bodies = process_occurrence(entity, class_id, clean_name, class_center)
            ssc.collision.cylinder_components.extend(occ_cylinders)
            ssc.collision.non_cylinder_bodies.extend(occ_bodies)

    return ssc

# ────────────────────────────── Main Execution ──────────────────────────────

def process_collision_selection_set(selection_set, cur, class_centers, export_folder, selection_set_components, logger):
    """Process a single collision selection set and export its geometry."""
    is_visual, class_name, component_name, is_class_visual = parse_visual_selection_set(selection_set.name)
    if is_visual or selection_set.name == "Visuals":
        return 0

    app.log(f"Processing collision component: {selection_set.name}")

    ssc = build_selection_set_component(selection_set, cur, class_centers, export_folder)
    col = ssc.collision

    set_folder = os.path.join(export_folder, ssc.clean_name)
    os.makedirs(set_folder, exist_ok=True)

    # Batch export cylinders
    if col.cylinder_components:
        export_cylinder_batch(cur, col.cylinder_components, logger)
        app.log(f"Batch exported {len(col.cylinder_components)} cylinders for: {ssc.name}")

    insert_group(cur, ssc.clean_name, col.rel_obj_path, ssc.class_id, -1)

    # Look up matching visual SSC from Pass 1
    matching_ssc = selection_set_components.get(ssc.folder_name)

    if col.non_cylinder_bodies:
        app.log(f"[Mesh] Exporting collision mesh for: {ssc.name}")
        insert_default_decomposition_settings(cur, ssc.clean_name)

        exported_path = export_collision_mesh_to_obj(col.non_cylinder_bodies, export_folder, ssc.clean_name)
        if not exported_path:
            return 1

        app.log(f"✅ Exported collision mesh for: {ssc.name}")

        # Resolve mass properties — prefer visual SSC, fallback to computing
        if matching_ssc and matching_ssc.has_mass_properties():
            app.log(f"✅ Reusing mass properties from visual '{matching_ssc.folder_name}'")
            ssc.mass_properties = matching_ssc.mass_properties
        else:
            app.log(f"⚠️ No visual mass properties for '{ssc.clean_name}', computing from collision bodies")
            ssc.mass_properties = MassProperties.default_from_bodies(
                col.non_cylinder_bodies, compute_mass_properties_from_bodies
            )

        mp = ssc.mass_properties

        # Transform collision mesh
        if os.path.exists(col.obj_path):
            com_in_principal = mp.com_in_principal_frame()
            translation = (-com_in_principal[0], -com_in_principal[1], -com_in_principal[2])
            shift_and_rotate_obj_vertices_inplace(
                col.obj_path,
                translation,
                mp.principal_axes_matrix,
                make_backup=False,
                scale_factor=1.0 / CM_TO_M_SCALE
            )
            app.log(f"Transformed collision mesh for '{ssc.clean_name}'")

        # Insert pose
        body_position = mp.com_relative_to(ssc.class_center, CM_TO_M_SCALE)
        insert_pose(cur, ssc.clean_name, body_position, mp.principal_axes_matrix.tolist())

    else:
        app.log(f"[Cylinder-only] {ssc.name}")
        insert_pose(cur, ssc.clean_name, (0.0, 0.0, 0.0), [[1,0,0],[0,1,0],[0,0,1]])

    return 1


def process_visual_selection_set_entry(selection_set, cur, class_centers, export_folder, selection_set_components, logger):
    """Process a single visual selection set and store its SelectionSetComponent."""
    is_visual, class_name, component_name, is_class_visual = parse_visual_selection_set(selection_set.name)
    if not is_visual:
        return 0

    class_id = get_or_create_class_id_for_class_center(cur, class_name, class_centers)
    clean_name = re.sub(r'\(\d+\)', '', selection_set.name.replace(' ', '_'))
    class_center = class_centers.get(class_name)

    ssc = SelectionSetComponent(
        name=selection_set.name,
        clean_name=clean_name,
        class_name=class_name,
        component_name=component_name,
        class_id=class_id,
        class_center=class_center,
        is_visual=is_visual,
        is_class_visual=is_class_visual
    )

    result = process_visual_selection_set(selection_set, export_folder, class_centers, cur)
    if result:
        folder_name, mass_props = result

        rel_obj_path = f"{folder_name}/{folder_name}.obj"
        obj_path = os.path.join(export_folder, rel_obj_path)

        ssc.set_visual(folder_name, obj_path, rel_obj_path)
        ssc.mass_properties = mass_props
        selection_set_components[folder_name] = ssc

        app.log(f"✅ Stored SelectionSetComponent (visual) for '{folder_name}'")
        return 1

    return 0


def run(context):
    reload_modules()
    ui = None
    try:
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        root = design.rootComponent
        export_mgr = design.exportManager
        logger = app.log

        export_folder = os.path.expanduser("~/FusionSelectionExports")
        os.makedirs(export_folder, exist_ok=True)
        db_path = os.path.join(export_folder, "selection_sets.db")

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        initialize_database(cur)

        exported = 0
        visuals_exported = 0

        selection_sets = design.selectionSets
        if selection_sets.count == 0:
            ui.messageBox("No Selection Sets found in the design.")
            conn.close()
            return

        logger(f"Number of selection sets: {selection_sets.count}")

        construction_points = get_all_construction_points(root)
        app.log(f"Found {len(construction_points)} construction points")

        # Build class center map
        class_centers = {}
        for point in construction_points:
            parsed_name = parse_site_name(point.name)
            if parsed_name is None:
                continue
            class_name, name, full_name, site_type = parsed_name
            if site_type.upper() == "CENTER":
                class_centers[class_name] = point.geometry
                app.log(f"Found class center for '{class_name}'")

        sites_processed = process_construction_points_for_sites(cur, construction_points, class_centers)

        # SelectionSetComponents keyed by folder_name — single source of truth
        selection_set_components: dict[str, SelectionSetComponent] = {}

        # ── Pass 1: process ALL visual selection sets ──────────────────────
        for selection_set in selection_sets:
            try:
                visuals_exported += process_visual_selection_set_entry(
                    selection_set, cur, class_centers, export_folder, selection_set_components, logger
                )
            except Exception as e:
                logger(f"Error processing visual selection set {selection_set.name}: {e}")

        # ── Pass 2: process collision selection sets ───────────────────────
        for selection_set in selection_sets:
            try:
                exported += process_collision_selection_set(
                    selection_set, cur, class_centers, export_folder, selection_set_components, logger
                )
            except Exception as e:
                logger(f"Error processing selection set {selection_set.name}: {e}")

        conn.commit()
        conn.close()
        ui.messageBox(f"Exported {exported} collision sets, {visuals_exported} visual sets, {sites_processed} sites")

    except Exception as e:
        if ui:
            ui.messageBox("Failed:\n" + traceback.format_exc())
        if 'conn' in locals():
            conn.close()


