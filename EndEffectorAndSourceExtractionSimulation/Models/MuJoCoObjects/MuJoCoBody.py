from typing import List, Optional, Tuple
import numpy as np
from .MuJoCoInertial import MuJoCoInertial
from .MuJoCoGeom import MuJoCoGeom
from .MuJoCoJoint import MuJoCoJoint

class MuJoCoBody:
    def __init__(self,
                 name: str,
                 pos: Optional[np.ndarray] = None,
                 quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
                 inertial: Optional[MuJoCoInertial] = None):
        self.name = name
        self.pos = pos if pos is not None else np.zeros(3)
        self.quat = quat
        self.inertial = inertial
        self.joints: List[MuJoCoJoint] = []
        self.geoms: List[MuJoCoGeom] = []
        self.children: List['MuJoCoBody'] = []
        self.include_files: List[str] = []

    def add_joint(self, joint: MuJoCoJoint) -> None:
        self.joints.append(joint)

    def add_geom(self, geom: MuJoCoGeom) -> None:
        self.geoms.append(geom)

    def add_child(self, body: 'MuJoCoBody') -> None:
        self.children.append(body)

    def add_include(self, path: str) -> None:
        self.include_files.append(path)

    def to_xml_attribs(self) -> dict:
        return {
            'name': self.name,
            'pos': f"{self.pos[0]:.32f} {self.pos[1]:.32f} {self.pos[2]:.32f}",
            'quat': f"{self.quat[0]:.32f} {self.quat[1]:.32f} {self.quat[2]:.32f} {self.quat[3]:.32f}",
        }


