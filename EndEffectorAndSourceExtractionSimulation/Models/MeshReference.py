from typing import Optional, Tuple
import numpy as np
from Models.MuJoCoObjects.MuJoCoMaterial import MuJoCoMaterial
from Models.MuJoCoObjects.MuJoCoMesh import MuJoCoMesh

class MeshReference:
    def __init__(self,
                 file_path: str,
                 mesh_name: str,
                 mesh_type: str,
                 scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 material: Optional[MuJoCoMaterial] = None,
                 relative_position: Optional[np.ndarray] = None,
                 relative_rotation: Optional[np.ndarray] = None):
        self.file_path = file_path
        self.mesh_name = mesh_name
        self.mesh_type = mesh_type
        self.scale = scale
        self.material = material
        self.relative_position = relative_position if relative_position is not None else np.zeros(3)
        self.relative_rotation = relative_rotation if relative_rotation is not None else np.eye(3)
        self.mesh = MuJoCoMesh(name=mesh_name, file=file_path, scale=scale)
