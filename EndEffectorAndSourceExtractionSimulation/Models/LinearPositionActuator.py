from .Actuator import Actuator
from typing import Optional, Tuple, Any
import xml.etree.ElementTree as ET
import math

class LinearPositionActuator(Actuator):
    """Linear position actuator (MuJoCo position actuator) with optional first-order filter."""
    def __init__(self,
                 name: str,
                 joint: str,
                 kp: float = 1.0,
                 kv: float = 0.0,
                 dampratio: Optional[float] = None,
                 timeconst: float = 0.0,
                 ctrllimited: bool = False,
                 ctrlrange: Optional[Tuple[float,float]] = None,
                 forcelimited: bool = False,
                 forcerange: Optional[Tuple[float,float]] = None,
                 gear: Optional[float] = None,
                 class_type: Optional[str] = None,
                 group: Optional[int] = None,
                 user: Any = None,
                 **kwargs):
        super().__init__(name=name, class_type=class_type, group=group, ctrllimited=ctrllimited,
                         forcelimited=forcelimited, ctrlrange=ctrlrange, forcerange=forcerange,
                         gear=gear, joint=joint, user=user, **kwargs)
        self.kp = float(kp)
        self.kv = None if dampratio is not None else float(kv)
        self.dampratio = None if dampratio is None else float(dampratio)
        self.timeconst = float(timeconst)
        # support inheritrange passed via kwargs (normalize)
        _inheritrange = kwargs.pop('inheritrange', 0.0)
        self.inheritrange = None if _inheritrange is None else float(_inheritrange)

    def to_xml(self, joint_name: Optional[str] = None) -> ET.Element:
        """Serialize the linear position actuator to an xml.etree.ElementTree.Element.
        If joint_name is provided it overrides the stored joint name."""
        elem = ET.Element('position')
        if self.name:
            elem.set('name', str(self.name))
        if self.class_type:
            elem.set('class', str(self.class_type))
        if self.group is not None:
            elem.set('group', str(self.group))
        if self.ctrllimited is not None:
            elem.set('ctrllimited', 'true' if self.ctrllimited else 'false')
        if self.forcelimited is not None:
            elem.set('forcelimited', 'true' if self.forcelimited else 'false')

        joint = joint_name if joint_name is not None else getattr(self, 'joint', None)
        if joint:
            elem.set('joint', str(joint))

        if self.ctrlrange:
            try:
                lo, hi = self.ctrlrange
                elem.set('ctrlrange', f"{float(lo)} {float(hi)}")
            except Exception:
                pass
        if self.forcerange:
            try:
                lo, hi = self.forcerange
                elem.set('forcerange', f"{float(lo)} {float(hi)}")
            except Exception:
                pass
        if self.gear is not None:
            elem.set('gear', str(self.gear))

        # Position-servo specific attributes
        elem.set('kp', str(self.kp))
        if self.dampratio is not None:
            elem.set('dampratio', str(self.dampratio))
        elif self.kv is not None:
            elem.set('kv', str(self.kv))

        # Avoid direct float equality checks — use isclose
        if self.timeconst is not None and not math.isclose(self.timeconst, 0.0, rel_tol=0.0, abs_tol=1e-12):
            elem.set('timeconst', str(self.timeconst))
        if self.inheritrange is not None and not math.isclose(float(self.inheritrange), 0.0, rel_tol=0.0, abs_tol=1e-12):
            elem.set('inheritrange', str(self.inheritrange))

        return elem
