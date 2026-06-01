from Helpers.ComputationHelpers import compute_cylinder_height
import adsk.core
import os
from Methods.Cylinder import CylinderComponent


from Helpers.FormattingHelpers import parse_site_name
from Services.DatabaseInsertion import insert_site_data, insert_cylinder, insert_cylinder_batch
from Constants.Constants import CM_TO_M_SCALE

app = adsk.core.Application.get()

def export_visual_mesh_to_obj(visual_bodies, visuals_folder, clean_name):
    """Export visual bodies to OBJ file.
    
    Args:
        visual_bodies: List of BRepBody objects to export
        visuals_folder: Folder path where OBJ should be saved
        clean_name: Name for the OBJ file (without extension)
        
    Returns:
        str: Path to exported OBJ file, or None if export failed
    """
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    export_mgr = design.exportManager
    
    try:
        temp_occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        
        # Copy bodies to temporary component
        bodies_copied = 0
        for body in visual_bodies:
            try:
                if body and body.isValid:
                    copied_body = body.copyToComponent(temp_occ)
                    if copied_body:
                        bodies_copied += 1
            except Exception as copy_error:
                error_msg = str(copy_error)
                if "InternalValidationError" in error_msg:
                    app.log(f"Visual body cannot be copied (validation error): {getattr(body, 'name', 'Unknown')}")
                else:
                    app.log(f"Error copying visual body {getattr(body, 'name', 'Unknown')}: {copy_error}")
                continue

        if bodies_copied == 0:
            app.log(f"No visual bodies successfully copied")
            temp_occ.deleteMe()
            return None

        # Export to OBJ
        obj_path = os.path.join(visuals_folder, f"{clean_name}.obj")
        opts = export_mgr.createOBJExportOptions(temp_occ, obj_path)
        opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        export_result = export_mgr.execute(opts)
        
        temp_occ.deleteMe()
        
        if not export_result:
            app.log(f"Visual export failed")
            return None
            
        return obj_path
        
    except Exception as export_error:
        app.log(f"Visual export error: {export_error}")
        if 'temp_occ' in locals() and temp_occ and temp_occ.isValid:
            try:
                temp_occ.deleteMe()
            except:
                pass
        return None


    

def collect_cylinder_data(entity, class_id, clean_name, class_center):
    cylinders = []
    is_cylinder_component = (
        hasattr(entity, "parentComponent")
        and entity.parentComponent
        and "CylinderComponents" in entity.parentComponent.name
    )
    if not is_cylinder_component:
        return cylinders

    for face in entity.faces:
        if face.geometry.objectType == adsk.core.Cylinder.classType():
            h, a, o, r = compute_cylinder_height(entity, face)
            h_m = h / CM_TO_M_SCALE
            r_m = r / CM_TO_M_SCALE
            if class_center:
                adjusted_origin = adsk.core.Point3D.create(
                    (o.x - class_center.x) / CM_TO_M_SCALE,
                    (o.y - class_center.y) / CM_TO_M_SCALE,
                    (o.z - class_center.z) / CM_TO_M_SCALE
                )
                origin = adjusted_origin
            else:
                origin = adsk.core.Point3D.create(
                    o.x / CM_TO_M_SCALE,
                    o.y / CM_TO_M_SCALE,
                    o.z / CM_TO_M_SCALE
                )
            cylinders.append(CylinderComponent(
                class_id, clean_name, clean_name, entity.name, r_m, h_m, a, origin
            ))
    return cylinders



def process_construction_points_for_sites(cursor, construction_points, class_centers):
    """Process all construction points and insert valid ones into sites table with positions relative to class centers (in meters)."""
    app.log(f"Processing {len(construction_points)} construction points for sites table")
    
    processed_count = 0
    excluded_count = 0
    
    for point in construction_points:
        try:
            # Parse the point name
            parsed_name = parse_site_name(point.name)
            
            if parsed_name is None:
                app.log(f"Excluding point: {point.name} (starts with 'point' or invalid name)")
                excluded_count += 1
                continue
            
            class_name, name, full_name, site_type = parsed_name
            
            # Get point geometry (world coordinates in cm)
            point_geometry = point.geometry
            
            # Calculate position relative to class center and convert to meters
            if class_name in class_centers:
                class_center = class_centers[class_name]
                # Position relative to class center, converted to meters
                relative_position = (
                    (point_geometry.x - class_center.x) / CM_TO_M_SCALE,
                    (point_geometry.y - class_center.y) / CM_TO_M_SCALE,
                    (point_geometry.z - class_center.z) / CM_TO_M_SCALE
                )
                app.log(f"Site '{full_name}' world position: ({point_geometry.x / CM_TO_M_SCALE:.6f}, {point_geometry.y / CM_TO_M_SCALE:.6f}, {point_geometry.z / CM_TO_M_SCALE:.6f}) m")
                app.log(f"Site '{full_name}' relative to class center '{class_name}': ({relative_position[0]:.6f}, {relative_position[1]:.6f}, {relative_position[2]:.6f}) m")
            else:
                # No class center found, use absolute position in meters
                relative_position = (point_geometry.x / CM_TO_M_SCALE, point_geometry.y / CM_TO_M_SCALE, point_geometry.z / CM_TO_M_SCALE)
                app.log(f"No class center found for '{class_name}', using world position for '{full_name}': ({relative_position[0]:.6f}, {relative_position[1]:.6f}, {relative_position[2]:.6f}) m")
            
            # Insert into database (sites store relative positions in meters)
            insert_site_data(cursor, class_name, name, full_name, site_type, relative_position)
            processed_count += 1
            
            app.log(f"Processed site: {full_name} -> class: {class_name}, name: {name}, type: {site_type}")
            
        except Exception as e:
            app.log(f"Error processing construction point {point.name}: {str(e)}")
            continue
    
    app.log(f"Sites processing complete: {processed_count} processed, {excluded_count} excluded")
    return processed_count

def export_cylinder_batch(cursor, cylinder_components, logger=None):
    """Insert a batch of CylinderComponent objects into the DB in a single call."""
    try:
        insert_cylinder_batch(cursor, cylinder_components)
        if logger:
            logger(f"Exported {len(cylinder_components)} cylinders (batch).")
    except Exception as e:
        if logger:
            logger(f"Error exporting cylinder batch: {e}")


def export_collision_mesh_to_obj(non_cylinder_bodies, export_folder, clean_name):
    """Copy non-cylinder bodies to a temp component and export as OBJ.
    
    Args:
        non_cylinder_bodies: List of BRepBody objects to export
        export_folder: Root export folder path
        clean_name: Name for the folder and OBJ file
        
    Returns:
        str: Path to exported OBJ file, or None if export failed
    """
    design = adsk.fusion.Design.cast(app.activeProduct)
    root = design.rootComponent
    export_mgr = design.exportManager

    try:
        set_folder = os.path.join(export_folder, clean_name)
        os.makedirs(set_folder, exist_ok=True)
        obj_path = os.path.join(set_folder, f"{clean_name}.obj")

        temp_occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        copied_count = 0
        for body in non_cylinder_bodies:
            try:
                body.copyToComponent(temp_occ)
                copied_count += 1
            except Exception as copy_error:
                app.log(f"⚠️ Failed to copy body '{body.name}': {copy_error}")

        if temp_occ.bRepBodies.count == 0:
            app.log(f"⚠️ No bodies copied for: {clean_name}. Skipping OBJ export.")
            temp_occ.deleteMe()
            return None

        app.log(f"✅ Copied {copied_count}/{len(non_cylinder_bodies)} bodies")

        opts = export_mgr.createOBJExportOptions(temp_occ, obj_path)
        opts.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        export_mgr.execute(opts)
        temp_occ.deleteMe()

        return obj_path

    except Exception as e:
        app.log(f"Collision mesh export error for '{clean_name}': {e}")
        if 'temp_occ' in locals() and temp_occ and temp_occ.isValid:
            try:
                temp_occ.deleteMe()
            except:
                pass
        return None