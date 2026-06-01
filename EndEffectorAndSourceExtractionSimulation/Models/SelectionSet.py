from typing import List, Optional, Tuple
from dataclasses import dataclass, field
from .Cylinder import Cylinder
from .DefaultClasses import DefaultClassManager
import numpy as np
from .MeshReference import MeshReference
# Create a global default class manager
_default_class_manager = DefaultClassManager()


@dataclass
class SelectionSet:
    """Represents a selection set containing cylinders, meshes, pose information, and component data."""
    
    selection_set_id: int
    name: str
    cylinders: List[Cylinder]
    
    # Mesh references
    visual_meshes: List[MeshReference] = field(default_factory=list)
    collision_meshes: List[MeshReference] = field(default_factory=list)
    
    # Pose information using matrices
    translation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    
    # Component information - actual values
    clean_name: str = ""
    obj_file: str = ""
    obj_folder: str = ""
    visuals_path: str = ""  # Path to visual meshes directory (e.g., "Assemblyfiles/Visuals/CU/CU_Source_Holder_Visual")
    class_name: str = ""  # Actual class string instead of class_id
    joint_id: int = 0
    
    # MuJoCo class references (using DefaultClassManager)
    visual_class: str = "visual_class"
    collision_class: str = "collision_class"
    cylinder_class: str = "cylinder_class"
    
    def __post_init__(self):
        """Initialize computed properties after dataclass creation."""
        if not self.cylinders:
            self.cylinders = []
        if not self.visual_meshes:
            self.visual_meshes = []
        if not self.collision_meshes:
            self.collision_meshes = []
        
        # Set default classes based on component name using DefaultClassManager
        self.visual_class = _default_class_manager.get_visual_class_for_component(self.clean_name)
        self.collision_class = _default_class_manager.get_collision_class_for_component(self.clean_name)
        self.cylinder_class = _default_class_manager.get_cylinder_class_for_component(self.clean_name)
    
    @classmethod
    def from_pose_components(cls, selection_set_id: int, name: str, cylinders: List[Cylinder],
                           position_x: float, position_y: float, position_z: float,
                           r00: float, r01: float, r02: float,
                           r10: float, r11: float, r12: float,
                           r20: float, r21: float, r22: float,
                           clean_name: str, obj_file: str, obj_folder: str,
                           class_name: str, joint_id: int,
                           visual_meshes: Optional[List[MeshReference]] = None,
                           collision_meshes: Optional[List[MeshReference]] = None,
                           visuals_path: str = "") -> 'SelectionSet':
        """Create SelectionSet from individual pose components."""
        translation = np.array([position_x, position_y, position_z])
        rotation = np.array([
            [r00, r01, r02],
            [r10, r11, r12],
            [r20, r21, r22]
        ])
        
        return cls(
            selection_set_id=selection_set_id,
            name=name,
            cylinders=cylinders,
            visual_meshes=visual_meshes or [],
            collision_meshes=collision_meshes or [],
            translation=translation,
            rotation=rotation,
            clean_name=clean_name,
            obj_file=obj_file,
            obj_folder=obj_folder,
            visuals_path=visuals_path,
            class_name=class_name,
            joint_id=joint_id
        )
    
    @property
    def transformation_matrix(self) -> np.ndarray:
        """Get 4x4 homogeneous transformation matrix."""
        T = np.eye(4)
        T[0:3, 0:3] = self.rotation
        T[0:3, 3] = self.translation
        return T
    
    def add_cylinder(self, cylinder: Cylinder) -> None:
        """Add a cylinder to this selection set."""
        self.cylinders.append(cylinder)
    
    def get_cylinder_rgba(self) -> str:
        """Get RGBA color string for cylinders based on class."""
        if self.class_name == 'CU':
            return '0.8 0.6 0.2 0.5'  # Golden
        elif self.class_name == 'EE':
            return '0.2 0.6 0.8 0.5'  # Blue
        elif self.class_name == 'Source':
            return '0.8 0.2 0.2 0.5'  # Red
        else:
            return '0.5 0.5 0.5 0.5'  # Gray
    
    @staticmethod
    def get_default_class_manager() -> DefaultClassManager:
        """Get the global default class manager."""
        return _default_class_manager
    
    def __repr__(self) -> str:
        return (f"SelectionSet(id={self.selection_set_id}, name='{self.name}', "
                f"class='{self.class_name}', cylinders={len(self.cylinders)}, "
                f"visual_meshes={len(self.visual_meshes)}, "
                f"collision_meshes={len(self.collision_meshes)}, "
                f"pos=({self.translation[0]:.2f}, {self.translation[1]:.2f}, {self.translation[2]:.2f}), "
                f"visual_class='{self.visual_class}', "
                f"collision_class='{self.collision_class}', "
                f"cylinder_class='{self.cylinder_class}')")

