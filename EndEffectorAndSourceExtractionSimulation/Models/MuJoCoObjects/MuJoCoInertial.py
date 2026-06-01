from typing import Tuple
import numpy as np

class MuJoCoInertial:
    def __init__(self,
                 mass: float,
                 pos: np.ndarray,
                 quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
                 diaginertia: Tuple[float, float, float] = (1e-6, 1e-6, 1e-6)):
        self.mass = mass
        self.pos = pos
        self.quat = quat
        self.diaginertia = diaginertia

    def to_xml_attribs(self) -> dict:
        return {
            'mass': f"{self.mass:.6f}",
            'pos': f"{self.pos[0]} {self.pos[1]} {self.pos[2]}",
            'quat': f"{self.quat[0]} {self.quat[1]} {self.quat[2]} {self.quat[3]}",
            'diaginertia': f"{self.diaginertia[0]:.9f} {self.diaginertia[1]:.9f} {self.diaginertia[2]:.9f}"
        }


