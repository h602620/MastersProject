from typing import Tuple, Optional
import numpy as np

class MuJoCoJoint:
    def __init__(self,
                 name: str,
                 joint_type: str,
                 pos: Optional[np.ndarray] = None,
                 axis: Optional[np.ndarray] = None,
                 limited: bool = True,
                 range: Optional[Tuple[float, float]] = None,
                 stiffness: float = 0.0,
                 springref: float = 0.0,
                 damping: float = 0.0,
                 frictionloss: float = 0.0):
        self.name = name
        self.joint_type = joint_type
        self.pos = pos if pos is not None else np.zeros(3)
        self.axis = axis if axis is not None else np.array([0.0, 0.0, 1.0])
        self.limited = limited
        self.range = range
        self.stiffness = stiffness
        self.springref = springref
        self.damping = damping
        self.frictionloss = frictionloss

    def to_xml_attribs(self) -> dict:
        attribs = {
            'name': self.name,
            'type': self.joint_type,
            'limited': str(self.limited).lower(),
            'pos': f"{self.pos[0]:.6f} {self.pos[1]:.6f} {self.pos[2]:.6f}",
            'axis': f"{self.axis[0]:.6f} {self.axis[1]:.6f} {self.axis[2]:.6f}",
        }
        if self.stiffness:
            attribs['stiffness'] = str(self.stiffness)
        if self.springref:
            attribs['springref'] = str(self.springref)
        if self.damping:
            attribs['damping'] = str(self.damping)
        if self.frictionloss:
            attribs['frictionloss'] = str(self.frictionloss)
        if self.range:
            attribs['range'] = f"{self.range[0]} {self.range[1]}"
        return attribs


