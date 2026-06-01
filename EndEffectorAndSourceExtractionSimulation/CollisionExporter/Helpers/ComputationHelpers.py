import adsk.core
import math
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation
import os
from Constants.Constants import CM_TO_M_SCALE

app = adsk.core.Application.get()



def compute_cylinder_height(body, cyl_face):
    """Return (height, axis, origin, radius) for a cylindrical face."""
    cyl = adsk.core.Cylinder.cast(cyl_face.geometry)
    axis = cyl.axis.copy()
    axis.normalize()
    origin = cyl.origin
    height = 0.0
    try:
        end_faces = []
        for f in body.faces:
            if f == cyl_face:
                continue
            geom = f.geometry
            if geom.objectType != adsk.core.Plane.classType():
                continue
            n = geom.normal
            ang = n.angleTo(axis)
            if abs(ang) < 1e-2 or abs(ang - math.pi) < 1e-2:
                end_faces.append(f)

        if len(end_faces) >= 2:
            p1 = end_faces[0].pointOnFace
            p2 = end_faces[1].pointOnFace
            vec = adsk.core.Vector3D.create(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z)
            height = abs(vec.dotProduct(axis))
        elif len(end_faces) == 1:
            plane = end_faces[0].geometry
            height = abs(plane.distanceToPoint(origin))
    except:
        pass
    return height, axis, origin, cyl.radius


def compute_and_package_mass_properties(visual_bodies, density, folder_name, clean_name):
    """Compute mass properties from visual bodies and package into dictionary.
    
    Args:
        visual_bodies: List of BRepBody objects
        density: Material density in kg/m³
        folder_name: Folder name for the component
        clean_name: Clean name for the component
        
    Returns:
        dict: Mass properties data including mass, COM, moments, principal axes, etc.
    """
    mass, com_world, moments, principal_moments, principal_quat = compute_mass_properties_from_bodies(
        visual_bodies, density=density
    )
    
    # Convert quaternion to rotation matrix (principal axes)
    qw, qx, qy, qz = principal_quat
    rotation = Rotation.from_quat([qx, qy, qz, qw])  # scipy uses [x, y, z, w]
    principal_axes_matrix = rotation.as_matrix()  # 3x3 rotation matrix
    
    # Package all mass properties data for reuse
    mass_props_data = {
        'mass': mass,
        'com_world': com_world,
        'moments': moments,
        'principal_moments': principal_moments,
        'principal_quat': principal_quat,
        'principal_axes_matrix': principal_axes_matrix,
        'density': density,
        'folder_name': folder_name,
        'clean_name': clean_name
    }
    
    app.log(f"✅ Computed mass properties from VISUAL bodies (will be reused):")
    app.log(f"  Mass: {mass:.6f} kg")
    app.log(f"  COM (world): ({com_world[0]:.6f}, {com_world[1]:.6f}, {com_world[2]:.6f}) m")
    
    return mass_props_data




def compute_mass_properties_from_bodies(visual_bodies, density=1000.0):
    """
    Compute mass, center of mass and inertia tensor using Fusion 360's native PhysicalProperties.
    
    Args:
        visual_bodies: List of BRepBody objects in their original positions
        density: Material density in kg/m³ (default 1000.0 for water)
        
    Returns: 
        mass (kg), 
        (com_x, com_y, com_z) (m), 
        (Ixx, Iyy, Izz, Ixy, Iyz, Ixz) at COM (kg·m²),
        (I1, I2, I3) principal moments sorted ascending (kg·m²),
        (qw, qx, qy, qz) quaternion for principal axes orientation
    """
    if not visual_bodies:
        return 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        
        # Compute properties for each body in its ORIGINAL location and combine
        total_mass = 0.0
        weighted_com_x = 0.0
        weighted_com_y = 0.0
        weighted_com_z = 0.0
        
        # First pass: compute total mass and combined COM in world coordinates
        for body in visual_bodies:
            if not body or not body.isValid:
                continue
                
            # Get physical properties of the body in its ORIGINAL location
            body_props = body.getPhysicalProperties(
                adsk.fusion.CalculationAccuracy.HighCalculationAccuracy
            )
            
            body_mass = body_props.mass
            body_com = body_props.centerOfMass  # In cm, world coordinates
            
            # Accumulate mass-weighted COM (in cm)
            total_mass += body_mass
            weighted_com_x += body_mass * body_com.x
            weighted_com_y += body_mass * body_com.y
            weighted_com_z += body_mass * body_com.z
            
            #app.log(f"  Body '{body.name}': mass={body_mass:.6f} kg, COM=({body_com.x:.3f}, {body_com.y:.3f}, {body_com.z:.3f}) cm")
        
        if total_mass <= 0:
            app.log("Warning: Total mass is zero or negative")
            return 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        
        # Compute combined COM in cm, then convert to meters
        com_cm_x = weighted_com_x / total_mass
        com_cm_y = weighted_com_y / total_mass
        com_cm_z = weighted_com_z / total_mass
        
        #app.log(f"Combined COM (world) from mass-weighted average: ({com_cm_x:.3f}, {com_cm_y:.3f}, {com_cm_z:.3f}) cm")
        
        com_tuple_m = (com_cm_x / CM_TO_M_SCALE, com_cm_y / CM_TO_M_SCALE, com_cm_z / CM_TO_M_SCALE)
        cx, cy, cz = com_tuple_m
        
        # Second pass: compute combined inertia at world origin
        Ixx_w_total = 0.0
        Iyy_w_total = 0.0
        Izz_w_total = 0.0
        Ixy_w_total = 0.0
        Iyz_w_total = 0.0
        Ixz_w_total = 0.0
        
        for body in visual_bodies:
            if not body or not body.isValid:
                continue
                
            body_props = body.getPhysicalProperties(
                adsk.fusion.CalculationAccuracy.HighCalculationAccuracy
            )
            
            result = body_props.getXYZMomentsOfInertia()
            if result and len(result) == 7:
                returnValue, Ixx_cm2, Iyy_cm2, Izz_cm2, Ixy_cm2, Iyz_cm2, Ixz_cm2 = result
                
                if returnValue:
                    # Convert from kg·cm² to kg·m² and accumulate
                    cm2_to_m2 = 1.0 / (CM_TO_M_SCALE * CM_TO_M_SCALE)
                    Ixx_w_total += Ixx_cm2 * cm2_to_m2
                    Iyy_w_total += Iyy_cm2 * cm2_to_m2
                    Izz_w_total += Izz_cm2 * cm2_to_m2
                    Ixy_w_total += Ixy_cm2 * cm2_to_m2
                    Iyz_w_total += Iyz_cm2 * cm2_to_m2
                    Ixz_w_total += Ixz_cm2 * cm2_to_m2
        
        # Apply parallel axis theorem to shift from world origin to combined COM
        Ixx_com = Ixx_w_total - total_mass * (cy * cy + cz * cz)
        Iyy_com = Iyy_w_total - total_mass * (cx * cx + cz * cz)
        Izz_com = Izz_w_total - total_mass * (cx * cx + cy * cy)
        Ixy_com = Ixy_w_total + total_mass * cx * cy
        Iyz_com = Iyz_w_total + total_mass * cy * cz
        Ixz_com = Ixz_w_total + total_mass * cx * cz
        
        moments = (Ixx_com, Iyy_com, Izz_com, Ixy_com, Iyz_com, Ixz_com)
        
        # Construct inertia tensor matrix at COM
        inertia_tensor = np.array([
            [Ixx_com, -Ixy_com, -Ixz_com],
            [-Ixy_com, Iyy_com, -Iyz_com],
            [-Ixz_com, -Iyz_com, Izz_com]
        ])
        
        # Compute eigenvalues (principal moments) and eigenvectors (principal axes)
        # eigh returns eigenvalues in ascending order
        eigenvalues, eigenvectors = eigh(inertia_tensor)
        
        # Principal moments (sorted ascending)
        principal_moments = tuple(eigenvalues)
        
        # Ensure eigenvectors form a right-handed coordinate system
        # Check determinant - should be +1 for a proper rotation
        det = np.linalg.det(eigenvectors)
        
        if det < 0:
            # Flip the sign of the third column to make it right-handed
            eigenvectors[:, 2] = -eigenvectors[:, 2]
            #app.log(f"Fixed left-handed eigenvector matrix (det was {det:.6f})")
        
        # Convert rotation matrix to quaternion using scipy
        rotation = Rotation.from_matrix(eigenvectors)
        quat_scipy = rotation.as_quat()  # Returns [x, y, z, w]
        
        # Convert to (w, x, y, z) format
        quat = (quat_scipy[3], quat_scipy[0], quat_scipy[1], quat_scipy[2])
        
        #app.log(f"Parallel axis theorem applied:")
        #app.log(f"  COM position: ({cx:.6f}, {cy:.6f}, {cz:.6f}) m")
        #app.log(f"  Inertia at world origin: Ixx={Ixx_w_total:.9e}, Iyy={Iyy_w_total:.9e}, Izz={Izz_w_total:.9e} kg·m²")
        #app.log(f"  Inertia at COM: Ixx={Ixx_com:.9e}, Iyy={Iyy_com:.9e}, Izz={Izz_com:.9e} kg·m²")
        #app.log(f"  Off-diagonal at COM: Ixy={Ixy_com:.9e}, Iyz={Iyz_com:.9e}, Ixz={Ixz_com:.9e} kg·m²")
        #app.log(f"  Principal moments: I1={principal_moments[0]:.9e}, I2={principal_moments[1]:.9e}, I3={principal_moments[2]:.9e} kg·m²")
        #app.log(f"  Principal axes quaternion: w={quat[0]:.6f}, x={quat[1]:.6f}, y={quat[2]:.6f}, z={quat[3]:.6f}")
        
        #app.log(f"Physical properties computed: mass={total_mass:.6f} kg, com=({com_tuple_m[0]:.6f}, {com_tuple_m[1]:.6f}, {com_tuple_m[2]:.6f}) m")
        
        return total_mass, com_tuple_m, moments, principal_moments, quat
        
    except Exception as e:
        import traceback
        app.log(f"Error computing mass properties: {traceback.format_exc()}")
        return 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
