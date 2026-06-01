import adsk.core
import os
import numpy as np
from Constants.Constants import CM_TO_M_SCALE

app = adsk.core.Application.get()

def get_or_create_class_id(cursor, class_name, position=None):
    """Get existing class_id or create new entry with position and return the id.
    
    Args:
        cursor: Database cursor
        class_name: Name of the class
        position: Optional tuple (x, y, z) for class position in world coordinates (millimeters)
    """
    cursor.execute('SELECT id FROM class_names WHERE name = ?', (class_name,))
    result = cursor.fetchone()
    
    # Convert position from mm to meters if provided
    pos_m = None
    if position is not None:
        pos_m = (position[0] / CM_TO_M_SCALE, position[1] / CM_TO_M_SCALE, position[2] / CM_TO_M_SCALE)
    
    if result:
        # Update position if provided and class exists
        if pos_m is not None:
            cursor.execute('''
                UPDATE class_names 
                SET position_x = ?, position_y = ?, position_z = ?
                WHERE id = ?
            ''', (pos_m[0], pos_m[1], pos_m[2], result[0]))
            #app.log(f"Updated class '{class_name}' position to world coords ({pos_m[0]:.6f}, {pos_m[1]:.6f}, {pos_m[2]:.6f}) m")
        return result[0]
    else:
        # Create new class with position
        if pos_m is not None:
            cursor.execute('''
                INSERT INTO class_names (name, position_x, position_y, position_z) 
                VALUES (?, ?, ?, ?)
            ''', (class_name, pos_m[0], pos_m[1], pos_m[2]))
            #app.log(f"Created class '{class_name}' with world position ({pos_m[0]:.6f}, {pos_m[1]:.6f}, {pos_m[2]:.6f}) m")
        else:
            cursor.execute('INSERT INTO class_names (name) VALUES (?)', (class_name,))
            #app.log(f"Created class '{class_name}' with default position (0, 0, 0) m")
        return cursor.lastrowid

def insert_group(cursor, name, rel_path, class_id, jid):
    cursor.execute('''
        INSERT INTO components (clean_name, obj_file, obj_folder, class_id, joint_id)
        VALUES (?, ?, ?, ?, ?)
    ''', (name, rel_path, name, class_id, jid))

def insert_pose(cursor, name, pos, R):
    x, y, z = pos
    cursor.execute('''
        INSERT INTO poses (
            component_clean_name, instance_number,
            position_x, position_y, position_z,
            r00, r01, r02, r10, r11, r12, r20, r21, r22)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        name, 1, x, y, z,
        R[0][0], R[0][1], R[0][2],
        R[1][0], R[1][1], R[1][2],
        R[2][0], R[2][1], R[2][2]
    ))

def insert_visual(cursor, class_id, component_name, clean_name, obj_file, obj_folder, is_class_visual, pos, R):
    """Insert visual component data into visuals table."""
    x, y, z = pos
    
    # Handle None component_name for class-wide visuals
    if component_name is None:
        component_name = ""
    
    cursor.execute('''INSERT INTO visuals (
            class_id, component_name, clean_name, obj_file, obj_folder, is_class_visual,
            position_x, position_y, position_z,
            r00, r01, r02, r10, r11, r12, r20, r21, r22)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (class_id, component_name, clean_name, obj_file, obj_folder, int(bool(is_class_visual)),
         x, y, z,
         R[0][0], R[0][1], R[0][2],
         R[1][0], R[1][1], R[1][2],
         R[2][0], R[2][1], R[2][2]))

def insert_mass_properties(cursor, obj_folder, density, mass, com, com_world, moments, principal_moments, principal_quat):
    """Insert mass properties for a visual mesh.
    
    Args:
        cursor: Database cursor
        obj_folder: Folder name of the visual component
        density: Material density in kg/m³
        mass: Mass in kg
        com: Tuple (x, y, z) center of mass relative to class center in meters
        com_world: Tuple (x, y, z) center of mass in world coordinates in meters
        moments: Tuple (Ixx, Iyy, Izz, Ixy, Iyz, Ixz) moments of inertia at COM in kg·m²
        principal_moments: Tuple (I1, I2, I3) principal moments sorted ascending in kg·m²
        principal_quat: Tuple (w, x, y, z) quaternion for principal axes orientation
    """
    com_x, com_y, com_z = com
    com_world_x, com_world_y, com_world_z = com_world
    ixx, iyy, izz, ixy, iyz, ixz = moments
    p_ixx, p_iyy, p_izz = principal_moments
    qw, qx, qy, qz = principal_quat
    
    cursor.execute('''INSERT OR REPLACE INTO mass_properties (
            obj_folder, density, mass, com_x, com_y, com_z,
            com_world_x, com_world_y, com_world_z,
            ixx, iyy, izz, ixy, ixz, iyz,
            principal_ixx, principal_iyy, principal_izz,
            principal_quat_w, principal_quat_x, principal_quat_y, principal_quat_z)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (obj_folder, density, mass, com_x, com_y, com_z,
         com_world_x, com_world_y, com_world_z,
         ixx, iyy, izz, ixy, ixz, iyz,
         p_ixx, p_iyy, p_izz,
         qw, qx, qy, qz))

def insert_cylinder(cursor, class_id, clean_name, comp, body, r, h, a, o):
    """Insert cylinder data with radius and height in meters."""
    cursor.execute('''
        INSERT INTO cylinder_data (
            class_id, clean_name, component_name, body_name,
            radius, height,
            axis_x, axis_y, axis_z,
            origin_x, origin_y, origin_z)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        class_id, clean_name, comp, body, r, h,
        a.x, a.y, a.z, o.x, o.y, o.z
    ))

def insert_cylinder_batch(cursor, cylinders):
    """Insert a batch of CylinderComponent objects in a single DB call.
    
    Args:
        cursor: Database cursor
        cylinders: List of CylinderComponent objects
    """
    if not cylinders:
        return

    rows = [
        (
            cyl.class_id, cyl.clean_name, cyl.component_name, cyl.body_name,
            cyl.radius, cyl.height,
            cyl.axis.x, cyl.axis.y, cyl.axis.z,
            cyl.origin.x, cyl.origin.y, cyl.origin.z
        )
        for cyl in cylinders
    ]

    cursor.executemany('''
        INSERT INTO cylinder_data (
            class_id, clean_name, component_name, body_name,
            radius, height,
            axis_x, axis_y, axis_z,
            origin_x, origin_y, origin_z)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', rows)

def insert_default_decomposition_settings(cursor, clean_name):
    cursor.execute('''
        INSERT INTO decomposition_settings 
        (component_clean_name, decompose, texture_resize_percent, 
         preprocess_resolution, threshold, mcts_iterations, mcts_max_depth, 
         mcts_nodes, resolution, pca, max_convex_hull, quality_preset)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (clean_name, 1, 1.0, 50, 0.03, 100, 3, 20, 2000, 0, -1, 'default'))



def store_visual_data_in_database(cur, class_id, component_name, clean_name, rel_obj_path, 
                                   folder_name, is_class_visual, body_position, 
                                   principal_axes_matrix, mass_props_data, class_center):
    """Store visual component data and mass properties in database.
    
    Args:
        cur: Database cursor
        class_id: ID of the class
        component_name: Name of the component
        clean_name: Clean name for the visual
        rel_obj_path: Relative path to OBJ file
        folder_name: Folder name
        is_class_visual: Boolean indicating class-wide visual
        body_position: Tuple (x, y, z) body position in meters
        principal_axes_matrix: 3x3 rotation matrix for principal axes
        mass_props_data: Dictionary containing mass properties
        class_center: Class center point object or None
    """
    # Insert visual reference
    insert_visual(cur, class_id, component_name, clean_name, rel_obj_path, 
                  folder_name, is_class_visual, body_position, 
                  principal_axes_matrix.tolist())

    # Store mass properties
    com_relative_to_body = (0.0, 0.0, 0.0)
    if class_center:
        com_relative_to_class = body_position
    else:
        com_relative_to_class = mass_props_data['com_world']
    
    insert_mass_properties(
        cur, folder_name, mass_props_data['density'], mass_props_data['mass'], 
        com_relative_to_body, com_relative_to_class, mass_props_data['moments'], 
        mass_props_data['principal_moments'], mass_props_data['principal_quat']
    )
    app.log(f"Stored mass properties for {folder_name}: mass={mass_props_data['mass']:.6f} kg")



    
def insert_site_data(cursor, class_name, name, full_name, site_type, position_xyz):
    """Insert site data into the sites table.
    
    Args:
        cursor: Database cursor
        class_name: Class name (e.g., "EE")
        name: Site name (e.g., "Camera" or "Spring Camera")
        full_name: Full site name (e.g., "EE Camera")
        site_type: Type of site (last word, e.g., "Camera")
        position_xyz: tuple (x, y, z) - position relative to class center in meters
    """
    x, y, z = position_xyz
    app.log(f"Inserting site for {full_name} (class: {class_name}, name: {name}, type: {site_type}) at relative position ({x:.6f}, {y:.6f}, {z:.6f}) m")
    
    cursor.execute('''
        INSERT INTO sites 
        (class_name, name, full_name, site_type, position_x, position_y, position_z)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (class_name, name, full_name, site_type, x, y, z))
