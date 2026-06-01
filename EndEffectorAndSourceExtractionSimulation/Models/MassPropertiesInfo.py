from dataclasses import dataclass
from typing import Tuple
import numpy as np

@dataclass
class MassPropertiesInfo:
    """Represents mass properties for a visual mesh."""
    id: int
    obj_folder: str  # Changed from obj_file
    density: float
    mass: float
    com_x: float
    com_y: float
    com_z: float
    com_world_x: float
    com_world_y: float
    com_world_z: float
    ixx: float
    iyy: float
    izz: float
    ixy: float
    ixz: float
    iyz: float
    principal_ixx: float
    principal_iyy: float
    principal_izz: float
    principal_quat_w: float
    principal_quat_x: float
    principal_quat_y: float
    principal_quat_z: float
    created_at: str

    @property
    def com(self) -> Tuple[float, float, float]:
        """Return center of mass as tuple (x, y, z) in meters (relative to class center)."""
        return (self.com_x, self.com_y, self.com_z)

    @property
    def com_world(self) -> Tuple[float, float, float]:
        """Return center of mass as tuple (x, y, z) in meters (world coordinates)."""
        return (self.com_world_x, self.com_world_y, self.com_world_z)

    @property
    def inertia_diagonal(self) -> Tuple[float, float, float]:
        """Return diagonal moments of inertia (Ixx, Iyy, Izz) in kg·m²."""
        return (self.ixx, self.iyy, self.izz)

    @property
    def inertia_products(self) -> Tuple[float, float, float]:
        """Return products of inertia (Ixy, Ixz, Iyz) in kg·m²."""
        return (self.ixy, self.ixz, self.iyz)

    @property
    def inertia_matrix(self) -> np.ndarray:
        """Return full 3x3 inertia tensor matrix in kg·m²."""
        return np.array([
            [self.ixx, self.ixy, self.ixz],
            [self.ixy, self.iyy, self.iyz],
            [self.ixz, self.iyz, self.izz]
        ])

    @property
    def principal_moments(self) -> Tuple[float, float, float]:
        """Return principal moments (I1, I2, I3) in kg·m²."""
        return (self.principal_ixx, self.principal_iyy, self.principal_izz)

    @property
    def principal_quat(self) -> Tuple[float, float, float, float]:
        """Return principal axes quaternion (w, x, y, z)."""
        return (self.principal_quat_w, self.principal_quat_x, self.principal_quat_y, self.principal_quat_z)