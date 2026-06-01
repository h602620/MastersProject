from .Actuator import Actuator
from typing import Optional, Tuple, Any
import xml.etree.ElementTree as ET

class ForceActuator(Actuator):
    """Force/torque actuator for direct force control in MuJoCo. defined as motor type actuator."""
    def __init__(self,
                 name: str,
                 joint: str,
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

    def to_xml(self, joint_name: Optional[str] = None) -> ET.Element:
        """Serialize the force actuator to an xml.etree.ElementTree.Element.
        If joint_name is provided it overrides the stored joint name."""
        elem = ET.Element('motor')  # MuJoCo uses 'motor' for direct force/torque control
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

        return elem