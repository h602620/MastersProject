import adsk.core
import os
from Helpers.ComponentExporters import collect_cylinder_data

app = adsk.core.Application.get()

def find_point_for_class(points, class_name):
    """Find the appropriate construction point for a given class name."""
    target_name = f"{class_name.upper()} CENTER"
    
    # First try exact match
    for point in points:
        if point.name.upper() == target_name:
            return point
    
    # Try partial match
    for point in points:
        if target_name in point.name.upper():
            return point

    return None

def process_occurrence(occurrence, class_id, clean_name, class_center):
    """Recursively process an occurrence and collect cylinder and non-cylinder bodies.
    
    Returns:
        tuple: (collected_cylinders, non_cylinder_bodies)
    """
    collected_cylinders = []
    non_cylinder_bodies = []

    try:
        for body in occurrence.bRepBodies:
            cylinders = collect_cylinder_data(body, class_id, clean_name, class_center)
            if cylinders:
                collected_cylinders.extend(cylinders)
            else:
                non_cylinder_bodies.append(body)

        # Recursively process child occurrences
        for child_occ in occurrence.childOccurrences:
            child_cylinders, child_bodies = process_occurrence(child_occ, class_id, clean_name, class_center)
            collected_cylinders.extend(child_cylinders)
            non_cylinder_bodies.extend(child_bodies)

    except Exception as e:
        app.log(f"Error processing occurrence {occurrence.name}: {e}")

    return collected_cylinders, non_cylinder_bodies

def process_visual_occurrence(occurrence, visual_bodies):
    """Recursively process an occurrence to extract bodies for visuals."""
    try:
        for body in occurrence.bRepBodies:
            if body and body.isValid:
                has_faces = hasattr(body, 'faces') and body.faces and body.faces.count > 0
                has_volume = hasattr(body, 'volume') and body.volume > 1e-10
                
                if has_faces and has_volume:
                    _ = body.boundingBox
                    visual_bodies.append(body)
                 
        for child_occ in occurrence.childOccurrences:
            process_visual_occurrence(child_occ, visual_bodies)
    except Exception as e:
        app.log(f"Error processing visual occurrence {occurrence.name}: {e}")
        
def get_all_construction_points(root_component):
    """Get all construction points from the root component's Construction folder."""
    points = []
    
    if root_component.constructionPoints:
        for i in range(root_component.constructionPoints.count):
            point = root_component.constructionPoints.item(i)
            points.append(point)
    
    return points

def collect_visual_bodies_from_selection_set(selection_set):
    """Collect all BRepBody objects from a selection set."""
    visual_bodies = []
    
    for entity in selection_set.entities:
        if isinstance(entity, adsk.fusion.BRepBody):
            visual_bodies.append(entity)
        elif isinstance(entity, adsk.fusion.Occurrence):
            process_visual_occurrence(entity, visual_bodies)
    
    return visual_bodies

# ----- As-Built Joint Helpers -----

def get_all_asbuilt_joints(component):
    """Recursively collect all as-built joints from a component and its subcomponents."""
    joints = []
    for i in range(component.asBuiltJoints.count):
        joints.append(component.asBuiltJoints.item(i))
    for occ in component.occurrences:
        joints.extend(get_all_asbuilt_joints(occ.component))
    return joints

def find_joint_for_class(joints, class_name):
    """Find the appropriate joint for a given class name."""
    for joint in joints:
        if joint.name.upper().startswith(class_name.upper()):
            return joint
    return None
