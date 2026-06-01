from typing import Optional, Tuple
import numpy as np
from .MuJoCoMaterial import MuJoCoMaterial
from .MuJoCoMesh import MuJoCoMesh

class MuJoCoGeom:
    def __init__(self,
                 name: str,
                 geom_type: str,
                 mujoco_class: str,
                 mesh: Optional[MuJoCoMesh] = None,
                 material: Optional[MuJoCoMaterial] = None,
                 mass: float = 0.0,
                 pos: Optional[np.ndarray] = None,
                 quat: Optional[Tuple[float, float, float, float]] = None,
                 rgba: Optional[Tuple[float, float, float, float]] = None,
                 size: Optional[Tuple[float, ...]] = None):
        self.name = name
        self.geom_type = geom_type
        self.mujoco_class = mujoco_class
        self.mesh = mesh
        self.material = material
        self.mass = mass
        self.pos = pos if pos is not None else np.zeros(3)
        self.quat = quat
        self.rgba = rgba
        self.size = size

    def to_xml_attribs(self) -> dict:
        attribs = {
            'name': self.name,
            'type': self.geom_type,
            'mass': str(self.mass),
            'class': self.mujoco_class,
        }
        if self.mesh:
            attribs['mesh'] = self.mesh.name
        if self.material:
            attribs['material'] = self.material.name
        elif self.rgba:
            attribs['rgba'] = f"{self.rgba[0]} {self.rgba[1]} {self.rgba[2]} {self.rgba[3]}"
        if not np.allclose(self.pos, np.zeros(3)):
            attribs['pos'] = f"{self.pos[0]:.6f} {self.pos[1]:.6f} {self.pos[2]:.6f}"
        if self.quat:
            attribs['quat'] = f"{self.quat[0]:.6f} {self.quat[1]:.6f} {self.quat[2]:.6f} {self.quat[3]:.6f}"
        if self.size:
            attribs['size'] = ' '.join(str(s) for s in self.size)
        return attribs