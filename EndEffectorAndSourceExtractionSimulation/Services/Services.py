import sqlite3
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from Models.SelectionSet import SelectionSet
from Models.Cylinder import Cylinder
from Models.MassPropertiesInfo import MassPropertiesInfo
@dataclass
class ClassInfo:
    class_id: int
    class_name: str
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 0.0

@dataclass
class ComponentInfo:
    """Represents a component with its metadata."""
    id: int
    clean_name: str
    obj_file: str
    obj_folder: str
    class_id: int
    joint_id: int
    created_at: str
    class_name: Optional[str] = None

@dataclass
class PoseInfo:
    """Represents pose data for a component instance."""
    id: int
    component_clean_name: str
    instance_number: int
    position: Tuple[float, float, float]
    rotation_matrix: np.ndarray
    created_at: str

@dataclass
class CylinderInfo:
    """Represents cylinder geometry data."""
    id: int
    class_id: int
    component_name: str
    body_name: str
    radius: float
    height: float
    axis: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    created_at: str
    class_name: Optional[str] = None

@dataclass
class DecompositionSettings:
    """Represents decomposition settings for convex hull generation."""
    id: int
    component_clean_name: str
    decompose: bool
    texture_resize_percent: float
    preprocess_resolution: int
    threshold: float
    mcts_iterations: int
    mcts_max_depth: int
    mcts_nodes: int
    resolution: int
    pca: bool
    max_convex_hull: int
    quality_preset: str
    created_at: str

@dataclass
class ComponentWithInstances:
    """Combined component with all its instances and metadata."""
    component: ComponentInfo
    poses: List[PoseInfo]
    cylinders: List[CylinderInfo]
    decomposition_settings: Optional[DecompositionSettings]

@dataclass
class SiteInfo:
    """Represents a construction point site."""
    id: int
    class_name: str
    name: str
    full_name: str
    position_x: float
    position_y: float
    position_z: float
    site_type: str  # NEW: Added site_type field
    created_at: str

@dataclass
class VisualInfo:
    """Represents a visual mesh reference from the visuals table."""
    id: int
    clean_name: str
    obj_folder: str
    created_at: str
    visuals_path: str  # Computed path: Assemblyfiles/Visuals/{obj_folder}/{clean_name}

class DatabaseServices:
    """Service class for database operations."""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or "selection_sets.db"
    
    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)
    
    def get_all_classes(self) -> List[ClassInfo]:
        """Get all classes from the class_names table with their positions."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, position_x, position_y, position_z 
            FROM class_names 
            ORDER BY id
        """)
        
        classes = []
        for row in cursor.fetchall():
            classes.append(ClassInfo(
                class_id=row[0],
                class_name=row[1],
                position_x=row[2],
                position_y=row[3],
                position_z=row[4]
            ))
        
        conn.close()
        return classes
    
    def get_class_by_name(self, class_name: str) -> Optional[ClassInfo]:
        """Get a specific class by name with position."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, position_x, position_y, position_z 
            FROM class_names 
            WHERE name = ?
        """, (class_name,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return ClassInfo(
                class_id=row[0], 
                class_name=row[1],
                position_x=row[2],
                position_y=row[3],
                position_z=row[4]
            )
        return None
    
    def get_class_by_id(self, class_id: int) -> Optional[ClassInfo]:
        """Get a specific class by ID with position."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, name, position_x, position_y, position_z 
            FROM class_names 
            WHERE id = ?
        """, (class_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return ClassInfo(
                class_id=row[0], 
                class_name=row[1],
                position_x=row[2],
                position_y=row[3],
                position_z=row[4]
            )
        return None
    
    def get_all_components(self) -> List[ComponentInfo]:
        """Get all components with class names."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.id, c.clean_name, c.obj_file, c.obj_folder, 
                       c.class_id, c.joint_id, c.created_at, cl.name as class_name
                FROM components c
                LEFT JOIN class_names cl ON c.class_id = cl.id
                ORDER BY c.clean_name
            """)
            return [ComponentInfo(*row) for row in cursor.fetchall()]
    
    def get_component_by_name(self, clean_name: str) -> Optional[ComponentInfo]:
        """Get a specific component by clean name."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.id, c.clean_name, c.obj_file, c.obj_folder, 
                       c.class_id, c.joint_id, c.created_at, cl.name as class_name
                FROM components c
                LEFT JOIN class_names cl ON c.class_id = cl.id
                WHERE c.clean_name = ?
            """, (clean_name,))
            row = cursor.fetchone()
            return ComponentInfo(*row) if row else None
    
    def get_poses_for_component(self, clean_name: str) -> List[PoseInfo]:
        """Get all poses for a specific component."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, component_clean_name, instance_number,
                       position_x, position_y, position_z,
                       r00, r01, r02, r10, r11, r12, r20, r21, r22,
                       created_at
                FROM poses
                WHERE component_clean_name = ?
                ORDER BY instance_number
            """, (clean_name,))
            
            poses = []
            for row in cursor.fetchall():
                id_val, comp_name, inst_num, px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22, created = row
                position = (px, py, pz)
                rotation_matrix = np.array([
                    [r00, r01, r02],
                    [r10, r11, r12],
                    [r20, r21, r22]
                ])
                poses.append(PoseInfo(id_val, comp_name, inst_num, position, rotation_matrix, created))
            return poses
    
    
    
   
    
    def get_cylinders_for_component_by_clean_name(self, clean_name: str) -> List[CylinderInfo]:
        """Get all cylinders for a specific component using component clean_name."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT cd.id, cd.class_id, cd.component_name, cd.body_name,
                       cd.radius, cd.height,
                       cd.axis_x, cd.axis_y, cd.axis_z,
                       cd.origin_x, cd.origin_y, cd.origin_z,
                       cd.created_at, cl.name as class_name
                FROM cylinder_data cd
                LEFT JOIN class_names cl ON cd.class_id = cl.id
                WHERE cd.component_name = ?
                ORDER BY cd.body_name
            """, (clean_name,))
            
            cylinders = []
            for row in cursor.fetchall():
                print("row:", row)
                id_val, class_id, comp_name, body_name, radius, height, ax, ay, az, ox, oy, oz, created, class_name = row
                axis = (ax, ay, az)
                origin = (ox, oy, oz)
                cylinders.append(CylinderInfo(id_val, class_id, comp_name, body_name, radius, height, axis, origin, created, class_name))
            return cylinders

    def get_component_with_instances(self, clean_name: str) -> Optional[ComponentWithInstances]:
        """Get a component with all its related data using foreign keys and IDs."""
        component = self.get_component_by_name(clean_name)
        if not component:
            return None
        
        # Use component.clean_name for poses (poses table uses component_clean_name)
        poses = self.get_poses_for_component(clean_name)
        
        # Use component.class_id for cylinders (cylinders are grouped by class)
        cylinders = self.get_cylinders_for_component_by_clean_name(clean_name)
        
        # Remove decomposition settings for now
        return ComponentWithInstances(component, poses, cylinders, None)
    
    def get_all_components_with_instances(self) -> List[ComponentWithInstances]:
        """Get all components with their instances and related data."""
        components = self.get_all_components()
        result = []
        
        for component in components:
            poses = self.get_poses_for_component(component.clean_name)
            # Use class_id to get cylinders instead of component name
            print("poses_:", poses)
            cylinders = self.get_cylinders_for_component_by_clean_name(component.clean_name)
            print("cylinders_:", cylinders)
            result.append(ComponentWithInstances(component, poses, cylinders, None))
        
        return result
    
    def get_components_by_class(self, class_name: str) -> List[ComponentWithInstances]:
        """Get all components belonging to a specific class."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.clean_name
                FROM components c
                JOIN class_names cl ON c.class_id = cl.id
                WHERE cl.name = ?
                ORDER BY c.clean_name
            """, (class_name,))
            
            component_names = [row[0] for row in cursor.fetchall()]
            return [self.get_component_with_instances(name) for name in component_names]
    
    def get_mesh_components(self) -> List[ComponentWithInstances]:
        """Get all components that have mesh data (non-cylinder components)."""
        components = self.get_all_components_with_instances()
        return [comp for comp in components if comp.component.obj_file]
    
    def get_cylinder_components(self) -> List[ComponentWithInstances]:
        """Get all components that have cylinder data."""
        components = self.get_all_components_with_instances()
        return [comp for comp in components if comp.cylinders]
    
    def get_database_summary(self) -> Dict[str, int]:
        """Get summary statistics of the database."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Count classes
            cursor.execute("SELECT COUNT(*) FROM class_names")
            class_count = cursor.fetchone()[0]
            
            # Count components
            cursor.execute("SELECT COUNT(*) FROM components")
            component_count = cursor.fetchone()[0]
            
            # Count poses
            cursor.execute("SELECT COUNT(*) FROM poses")
            pose_count = cursor.fetchone()[0]
            
            # Count cylinders
            cursor.execute("SELECT COUNT(*) FROM cylinder_data")
            cylinder_count = cursor.fetchone()[0]
            
            # Count decomposition settings
            cursor.execute("SELECT COUNT(*) FROM decomposition_settings")
            decomp_count = cursor.fetchone()[0]
            
            return {
                "classes": class_count,
                "components": component_count,
                "poses": pose_count,
                "cylinders": cylinder_count,
                "decomposition_settings": decomp_count
            }
    
    def get_poses_for_component_by_id(self, component_id: int) -> List[PoseInfo]:
        """Get all poses for a specific component using component ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, component_id, instance_number,
                       position_x, position_y, position_z,
                       r00, r01, r02, r10, r11, r12, r20, r21, r22,
                       created_at
                FROM poses
                WHERE component_id = ?
                ORDER BY instance_number
            """, (component_id,))
            
            poses = []
            for row in cursor.fetchall():
                id_val, comp_id, inst_num, px, py, pz, r00, r01, r02, r10, r11, r12, r20, r21, r22, created = row
                position = (px, py, pz)
                rotation_matrix = np.array([
                    [r00, r01, r02],
                    [r10, r11, r12],
                    [r20, r21, r22]
                ])
                poses.append(PoseInfo(id_val, comp_id, inst_num, position, rotation_matrix, created))
            return poses

   

    def get_component_by_id(self, component_id: int) -> Optional[ComponentInfo]:
        """Get a specific component by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT c.id, c.clean_name, c.obj_file, c.obj_folder, 
                       c.class_id, c.joint_id, c.created_at, cl.name as class_name
                FROM components c
                LEFT JOIN class_names cl ON c.class_id = cl.id
                WHERE c.id = ?
            """, (component_id,))
            row = cursor.fetchone()
            return ComponentInfo(*row) if row else None

    def get_all_sites(self) -> List[SiteInfo]:
        """Get all sites from the sites table."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, class_name, name, full_name, 
                   position_x, position_y, position_z, site_type, created_at
            FROM sites 
            ORDER BY class_name, name
        """)
        
        sites = []
        for row in cursor.fetchall():
            sites.append(SiteInfo(
                id=row[0],
                class_name=row[1],
                name=row[2],
                full_name=row[3],
                position_x=row[4],
                position_y=row[5],
                position_z=row[6],
                site_type=row[7],
                created_at=row[8]
            ))
        
        conn.close()
        return sites
    
    def get_camera_sites(self) -> List[SiteInfo]:
        """Get all camera sites (sites where site_type = 'Camera')."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, class_name, name, full_name, 
                   position_x, position_y, position_z, site_type, created_at
            FROM sites 
            WHERE site_type = 'Camera'
            ORDER BY class_name, name
        """)
        
        sites = []
        for row in cursor.fetchall():
            sites.append(SiteInfo(
                id=row[0],
                class_name=row[1],
                name=row[2],
                full_name=row[3],
                position_x=row[4],
                position_y=row[5],
                position_z=row[6],
                site_type=row[7],
                created_at=row[8]
            ))
        
        conn.close()
        return sites
    
    def get_sites_by_class(self, class_name: str) -> List[SiteInfo]:
        """Get all sites for a specific class."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, class_name, name, full_name, 
                   position_x, position_y, position_z, site_type, created_at
            FROM sites 
            WHERE class_name = ?
            ORDER BY name
        """, (class_name,))
        
        sites = []
        for row in cursor.fetchall():
            sites.append(SiteInfo(
                id=row[0],
                class_name=row[1],
                name=row[2],
                full_name=row[3],
                position_x=row[4],
                position_y=row[5],
                position_z=row[6],
                site_type=row[7],
                created_at=row[8]
            ))
        
        conn.close()
        return sites
    
    def get_sites_by_name(self, name: str) -> List[SiteInfo]:
        """Get all sites with a specific name across all classes."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, class_name, name, full_name, 
                   position_x, position_y, position_z, site_type, created_at
            FROM sites 
            WHERE name = ?
            ORDER BY class_name
        """, (name,))
        
        sites = []
        for row in cursor.fetchall():
            sites.append(SiteInfo(
                id=row[0],
                class_name=row[1],
                name=row[2],
                full_name=row[3],
                position_x=row[4],
                position_y=row[5],
                position_z=row[6],
                site_type=row[7],
                created_at=row[8]
            ))
        
        conn.close()
        return sites
    
    def get_visual_by_obj_folder(self, obj_folder: str) -> Optional[VisualInfo]:
        """Get visual information by obj_folder (which matches component clean_name)."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, clean_name, obj_folder, created_at
            FROM visuals
            WHERE obj_folder = ?
        """, (obj_folder,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            id_val, clean_name, obj_folder, created_at = row
            # Construct the visuals_path
            visuals_path = f"Assemblyfiles/Visuals/{obj_folder}/{clean_name}"
            return VisualInfo(id_val, clean_name, obj_folder, created_at, visuals_path)
        return None
    
    def get_component_with_visual_path(self, clean_name: str) -> Optional[ComponentWithInstances]:
        """Get a component with its visual path populated from the visuals table."""
        component = self.get_component_by_name(clean_name)
        if not component:
            return None
        
        poses = self.get_poses_for_component(clean_name)
        cylinders = self.get_cylinders_for_component_by_clean_name(clean_name)
        
        # Look up visual path where visuals.obj_folder = component.clean_name
        visual_info = self.get_visual_by_obj_folder(clean_name)
        
        # Store visual path in component for later use
        if visual_info:
            component.visual_path = visual_info.visuals_path
        else:
            component.visual_path = ""
        
        return ComponentWithInstances(component, poses, cylinders, None)
    
    def get_all_visuals_mapped_to_components(self) -> Dict[str, str]:
        """Get mapping of component clean_name to visual path
        
        Returns:
            Dict mapping component clean_name to constructed visual path
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT v.obj_folder, v.clean_name
            FROM visuals v
            INNER JOIN components c ON v.obj_folder = c.clean_name
        """)
        
        mapping = {}
        for row in cursor.fetchall():
            obj_folder, visual_clean_name = row
            visuals_path = f"Assemblyfiles/Visuals/{obj_folder}/{visual_clean_name}"
            mapping[obj_folder] = visuals_path
        
        conn.close()
        return mapping
    
    def get_mass_properties_by_obj_file(self, obj_file: str) -> Optional[MassPropertiesInfo]:
        """Get mass properties for a specific OBJ file path.
        
        Args:
            obj_file: Relative path to OBJ file (e.g., 'Visuals/EE_Gripper/EE_Gripper_Visual.obj')
            
        Returns:
            MassPropertiesInfo object or None if not found
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, obj_folder, density, mass, 
                   com_x, com_y, com_z,
                   com_world_x, com_world_y, com_world_z,
                   ixx, iyy, izz, ixy, ixz, iyz,
                   principal_ixx, principal_iyy, principal_izz,
                   principal_quat_w, principal_quat_x, principal_quat_y, principal_quat_z,
                   created_at
            FROM mass_properties
            WHERE obj_folder = ?
        """, (obj_file,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return MassPropertiesInfo(*row)
        return None

    def get_mass_properties_by_obj_folder(self, obj_folder: str) -> Optional[MassPropertiesInfo]:
        """Get mass properties for a specific obj_folder (component visual folder).
        
        Args:
            obj_folder: Visual folder name (e.g., 'CU_Spring_Ring', 'EE_Gripper')
            
        Returns:
            MassPropertiesInfo object or None if not found
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, obj_folder, density, mass, 
                   com_x, com_y, com_z,
                   com_world_x, com_world_y, com_world_z,
                   ixx, iyy, izz, ixy, ixz, iyz,
                   principal_ixx, principal_iyy, principal_izz,
                   principal_quat_w, principal_quat_x, principal_quat_y, principal_quat_z,
                   created_at
            FROM mass_properties
            WHERE obj_folder = ?
            LIMIT 1
        """, (obj_folder,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return MassPropertiesInfo(*row)
        return None

    def get_all_mass_properties(self) -> List[MassPropertiesInfo]:
        """Get all mass properties from the database."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, obj_folder, density, mass,
                   com_x, com_y, com_z,
                   com_world_x, com_world_y, com_world_z,
                   ixx, iyy, izz, ixy, ixz, iyz,
                   principal_ixx, principal_iyy, principal_izz,
                   principal_quat_w, principal_quat_x, principal_quat_y, principal_quat_z,
                   created_at
            FROM mass_properties
            ORDER BY obj_folder
        """)
        
        mass_props = []
        for row in cursor.fetchall():
            mass_props.append(MassPropertiesInfo(*row))
        
        conn.close()
        return mass_props
    
    def get_mass_properties_for_component(self, clean_name: str) -> Optional[MassPropertiesInfo]:
        """Get mass properties for a component's visual mesh.
        
        Args:
            clean_name: Component clean name (same as obj_folder)
            
        Returns:
            MassPropertiesInfo object or None if not found
        """
        return self.get_mass_properties_by_obj_folder(clean_name)

# Convenience functions
def get_all_classes(db_path: str = None) -> List[ClassInfo]:
    """Get all classes from the database."""
    db_service = DatabaseServices(db_path)
    return db_service.get_all_classes()

def get_class_by_name(class_name: str, db_path: str = None) -> Optional[ClassInfo]:
    """Get a specific class by name."""
    db_service = DatabaseServices(db_path)
    return db_service.get_class_by_name(class_name)

def get_class_by_id(class_id: int, db_path: str = None) -> Optional[ClassInfo]:
    """Get a specific class by ID."""
    db_service = DatabaseServices(db_path)
    return db_service.get_class_by_id(class_id)

def load_all_components(db_path: str = None) -> List[ComponentWithInstances]:
    """Load all components with their instances."""
    service = DatabaseServices(db_path)
    return service.get_all_components_with_instances()

def load_component(clean_name: str, db_path: str = None) -> Optional[ComponentWithInstances]:
    """Load a specific component with its instances."""
    service = DatabaseServices(db_path)
    return service.get_component_with_instances(clean_name)

def load_mesh_components(db_path: str = None) -> List[ComponentWithInstances]:
    """Load only components with mesh data."""
    service = DatabaseServices(db_path)
    return service.get_mesh_components()

def load_cylinder_components(db_path: str = None) -> List[ComponentWithInstances]:
    """Load only components with cylinder data."""
    service = DatabaseServices(db_path)
    return service.get_cylinder_components()

def get_database_info(db_path: str = None) -> Dict[str, int]:
    """Get database summary information."""
    service = DatabaseServices(db_path)
    return service.get_database_summary()

def get_selection_sets(db_path: str = None) -> List[SelectionSet]:
    """
    Get all components from the database as SelectionSet objects.
    Each component becomes a SelectionSet with its pose information and associated cylinders.
    """
    service = DatabaseServices(db_path)
    components_with_instances = service.get_all_components_with_instances()
    
    # Get all visual path mappings
    visual_path_mapping = service.get_all_visuals_mapped_to_components()
    
    selection_sets = []
    
    for comp_with_inst in components_with_instances:
        component = comp_with_inst.component
        
        # Get visual path for this component
        visuals_path = visual_path_mapping.get(component.clean_name, "")
        
        # Convert CylinderInfo objects to Cylinder objects
        cylinders = []
        for cyl_info in comp_with_inst.cylinders:
            cylinder = Cylinder(
                id=cyl_info.id,
                class_id=cyl_info.class_id,
                component_name=cyl_info.component_name,
                body_name=cyl_info.body_name,
                radius=cyl_info.radius,
                height=cyl_info.height,
                axis=cyl_info.axis,
                origin=cyl_info.origin,
                created_at=cyl_info.created_at,
                class_name=cyl_info.class_name
            )
            cylinders.append(cylinder)
        
        # For each pose instance, create a separate SelectionSet
        for pose in comp_with_inst.poses:
            translation = np.array([pose.position[0], pose.position[1], pose.position[2]])
            rotation = pose.rotation_matrix
            
            selection_set = SelectionSet.from_pose_components(
                selection_set_id=pose.id,
                name=component.clean_name,
                cylinders=cylinders.copy(),
                position_x=pose.position[0],
                position_y=pose.position[1],
                position_z=pose.position[2],
                r00=rotation[0, 0], r01=rotation[0, 1], r02=rotation[0, 2],
                r10=rotation[1, 0], r11=rotation[1, 1], r12=rotation[1, 2],
                r20=rotation[2, 0], r21=rotation[2, 1], r22=rotation[2, 2],
                clean_name=component.clean_name,
                obj_file=component.obj_file,
                obj_folder=component.obj_folder,
                visuals_path=visuals_path,  # Add visual path here
                class_name=component.class_name or "Unknown",
                joint_id=component.joint_id
            )
            selection_sets.append(selection_set)
    
    return selection_sets

def get_selection_sets_by_class(class_name: str, db_path: str = None) -> List[SelectionSet]:
    """Get all selection sets belonging to a specific class."""
   
    
    service = DatabaseServices(db_path)
    components_with_instances = service.get_components_by_class(class_name)
    selection_sets = []
    
    for comp_with_inst in components_with_instances:
        if not comp_with_inst:
            continue
            
        component = comp_with_inst.component
        
        # Convert CylinderInfo objects to Cylinder objects
        cylinders = []
        for cyl_info in comp_with_inst.cylinders:
            cylinder = Cylinder(
                id=cyl_info.id,
                class_id=cyl_info.class_id,
                component_name=cyl_info.component_name,
                body_name=cyl_info.body_name,
                radius=cyl_info.radius,
                height=cyl_info.height,
                axis=cyl_info.axis,
                origin=cyl_info.origin,
                created_at=cyl_info.created_at,
                class_name=cyl_info.class_name
            )
            cylinders.append(cylinder)
        
        # Create selection_sets for each pose instance
        if comp_with_inst.poses:
            for pose in comp_with_inst.poses:
                translation = np.array([pose.position[0], pose.position[1], pose.position[2]])
                rotation = pose.rotation_matrix
                
                selection_set = SelectionSet.from_pose_components(
                    selection_set_id=pose.id,  # Changed from link_id=pose.id
                    name=component.clean_name,
                    cylinders=cylinders.copy(),
                    position_x=pose.position[0],
                    position_y=pose.position[1],
                    position_z=pose.position[2],
                    r00=rotation[0, 0], r01=rotation[0, 1], r02=rotation[0, 2],
                    r10=rotation[1, 0], r11=rotation[1, 1], r12=rotation[1, 2],
                    r20=rotation[2, 0], r21=rotation[2, 1], r22=rotation[2, 2],
                    clean_name=component.clean_name,
                    obj_file=component.obj_file,
                    obj_folder=component.obj_folder,
                    class_name=component.class_name or "Unknown",
                    joint_id=component.joint_id
                )
                selection_sets.append(selection_set)
    
    return selection_sets

# Convenience functions for sites
def get_all_sites(db_path: str = None) -> List[SiteInfo]:
    """Get all sites from the database."""
    db_service = DatabaseServices(db_path)
    return db_service.get_all_sites()

def get_camera_sites(db_path: str = None) -> List[SiteInfo]:
    """Get all camera sites (where site_type = 'camera') from the database."""
    db_service = DatabaseServices(db_path)
    return db_service.get_camera_sites()

def get_sites_by_class(class_name: str, db_path: str = None) -> List[SiteInfo]:
    """Get all sites for a specific class."""
    db_service = DatabaseServices(db_path)
    return db_service.get_sites_by_class(class_name)

def get_sites_by_name(name: str, db_path: str = None) -> List[SiteInfo]:
    """Get all sites with a specific name across all classes."""
    db_service = DatabaseServices(db_path)
    return db_service.get_sites_by_name(name)

# Convenience functions for mass properties
def get_mass_properties_by_obj_folder(obj_folder: str, db_path: str = None) -> Optional[MassPropertiesInfo]:
    """Get mass properties for a specific obj_folder."""
    db_service = DatabaseServices(db_path)
    return db_service.get_mass_properties_by_obj_folder(obj_folder)

def get_all_mass_properties(db_path: str = None) -> List[MassPropertiesInfo]:
    """Get all mass properties from the database."""
    db_service = DatabaseServices(db_path)
    return db_service.get_all_mass_properties()

def get_mass_properties_for_component(clean_name: str, db_path: str = None) -> Optional[MassPropertiesInfo]:
    """Get mass properties for a component's visual mesh.
    
    Args:
        clean_name: Component clean name (matches obj_folder)
        db_path: Optional database path
        
    Returns:
        MassPropertiesInfo object or None if not found
    """
    db_service = DatabaseServices(db_path)
    return db_service.get_mass_properties_by_obj_folder(clean_name)

