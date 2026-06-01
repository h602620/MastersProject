import xml.etree.ElementTree as ET
import numpy as np

def add_camera_to_body(parent_body: ET.Element,
                       camera_site,
                       class_name: str) -> int:
    """Create camera + visual marker under parent_body with camera-specific logic.
    
    Returns number of cameras added.
    
    Camera-specific configurations:
    - Standard Camera: Fixed orientation, red marker, standard FOV
    - EE Spring Camera: Creates 6 split cameras in XY plane around the site position
    """
    cam_x = camera_site.position_x
    cam_y = camera_site.position_y
    cam_z = camera_site.position_z

    # Camera-specific logic based on camera name
    if "Spring" in camera_site.name:
        print(f"  Creating 6 split cameras around EE Spring Camera '{camera_site.full_name}' at position ({cam_x:.3f}, {cam_y:.3f}, {cam_z:.3f})")
        
        cameras_added = add_split_cameras_around_point(
            parent_body=parent_body,
            center_point=(cam_x, cam_y, cam_z),
            class_name=class_name,
            num_cameras=5,
            distance=0.1, 
            camera_name_prefix="Spring_Camera",
            fovy=60.0,
            plane="xz",  
            start_angle_deg=0.0,
            marker_rgba='0.0 1.0 0.0 0.5',
            sphere_size_scale=None
        )
        return cameras_added
    else:
        camera_body = ET.SubElement(parent_body, 'body')
        camera_body.set('name', f"{class_name}_{camera_site.name}")
        camera_body.set('pos', f"{cam_x:.6f} {cam_y:.6f} {cam_z:.6f}")

        camera_elem = ET.SubElement(camera_body, 'camera')
        camera_elem.set('name', f"{class_name}_{camera_site.name}")
        camera_elem.set('mode', "fixed")
        camera_elem.set('fovy', "45")
        camera_elem.set('xyaxes', "-1 0 0 0 0 1")
        marker_rgba = '1.0 0.0 0.0 0.5'
        sphere_size_scale = 0.0005
        print(f"  Added camera '{camera_site.full_name}' at position ({cam_x:.3f}, {cam_y:.3f}, {cam_z:.3f})")

        if sphere_size_scale is not None:
            geom = ET.SubElement(camera_body, 'geom')
            geom.set('type', 'sphere')
            geom.set('size', f"{sphere_size_scale:.6f}")
            geom.set('rgba', marker_rgba)
            geom.set('contype', '0')
            geom.set('conaffinity', '0')

        return 1


def add_split_cameras_around_point(parent_body: ET.Element,
                                   center_point: tuple,
                                   class_name: str,
                                   num_cameras: int = 4,
                                   distance: float = 0.01,
                                   camera_name_prefix: str = "split_cam",
                                   fovy: float = 45.0,
                                   plane: str = "xy",
                                   start_angle_deg: float = 0.0,
                                   marker_rgba: str = '0.0 0.5 1.0 0.5',
                                   sphere_size_scale: float = None) -> int:
    """Create multiple cameras positioned in a circle around a center point.
    
    Parameters:
    -----------
    parent_body : ET.Element
        Parent XML body element to attach cameras to
    center_point : tuple
        (x, y, z) coordinates of the center point to orbit around
    class_name : str
        Class name prefix for camera naming
    num_cameras : int
        Number of cameras to create around the circle (default: 4)
    distance : float
        Distance from center point to each camera (default: 0.01)
    camera_name_prefix : str
        Prefix for camera names (default: "split_cam")
    fovy : float
        Field of view in Y direction in degrees (default: 45.0)
    plane : str
        Plane to distribute cameras in: "xy", "xz", or "yz" (default: "xy")
    start_angle_deg : float
        Starting angle in degrees for first camera (default: 0.0)
    marker_rgba : str
        RGBA color for visual markers (default: blue)
    sphere_size_scale : float or None
        Size of visual marker spheres. If None, no visual markers are created (default: None)
    
    Returns:
    --------
    int
        Number of cameras added
    """
    cx, cy, cz = center_point
    
    angle_step = 360.0 / num_cameras
    cameras_added = 0
    
    for i in range(num_cameras):
        angle_deg = start_angle_deg + (i * angle_step)
        angle_rad = np.radians(angle_deg)
        
        if plane == "xy":
            cam_x = cx + distance * np.cos(angle_rad)
            cam_y = cy + distance * np.sin(angle_rad)
            cam_z = cz
            look_dir = np.array([cx - cam_x, cy - cam_y, 0])
        elif plane == "xz":
            cam_x = cx + distance * np.cos(angle_rad)
            cam_y = cy
            cam_z = cz + distance * np.sin(angle_rad)
            look_dir = np.array([cx - cam_x, 0, cz - cam_z])
        elif plane == "yz":
            cam_x = cx
            cam_y = cy + distance * np.cos(angle_rad)
            cam_z = cz + distance * np.sin(angle_rad)
            look_dir = np.array([0, cy - cam_y, cz - cam_z])
        else:
            raise ValueError(f"Invalid plane '{plane}'. Must be 'xy', 'xz', or 'yz'")
        
        look_dir = look_dir / np.linalg.norm(look_dir)
        
        camera_body = ET.SubElement(parent_body, 'body')
        camera_name = f"{class_name}_{camera_name_prefix}_{i}_deg_{int(angle_deg)}"
        camera_body.set('name', camera_name)
        camera_body.set('pos', f"{cam_x:.6f} {cam_y:.6f} {cam_z:.6f}")
        
        camera_elem = ET.SubElement(camera_body, 'camera')
        camera_elem.set('name', camera_name)
        camera_elem.set('mode', "fixed")
        camera_elem.set('fovy', str(fovy))
        
        if plane == "xy":
            up = np.array([0, 0, 1])
        elif plane == "xz":
            up = np.array([0, 1, 0])
        else:
            up = np.array([1, 0, 0])
        
        cam_z_axis = -look_dir
        cam_x_axis = np.cross(up, cam_z_axis)
        if np.linalg.norm(cam_x_axis) < 1e-6:
            cam_x_axis = np.array([1, 0, 0]) if np.abs(up[0]) < 0.9 else np.array([0, 1, 0])
        cam_x_axis = cam_x_axis / np.linalg.norm(cam_x_axis)
        
        cam_y_axis = np.cross(cam_z_axis, cam_x_axis)
        cam_y_axis = cam_y_axis / np.linalg.norm(cam_y_axis)
        
        xyaxes = f"{cam_x_axis[0]:.6f} {cam_x_axis[1]:.6f} {cam_x_axis[2]:.6f} "
        xyaxes += f"{cam_y_axis[0]:.6f} {cam_y_axis[1]:.6f} {cam_y_axis[2]:.6f}"
        camera_elem.set('xyaxes', xyaxes)
        
        if sphere_size_scale is not None:
            geom = ET.SubElement(camera_body, 'geom')
            geom.set('type', 'sphere')
            geom.set('size', f"{sphere_size_scale:.6f}")
            geom.set('rgba', marker_rgba)
            geom.set('contype', '0')
            geom.set('conaffinity', '0')
        
        cameras_added += 1
        print(f"    Added split camera '{camera_name}' at ({cam_x:.3f}, {cam_y:.3f}, {cam_z:.3f}), "
              f"looking at center")
    
    return cameras_added