from .Actuator import Actuator  # Import the Actuator class
import xml.etree.ElementTree as ET
import math
from typing import Optional

class PositionActuator(Actuator):
    """Represents a MuJoCo position actuator with optional first-order filter."""

    def __init__(self, kp=1.0, kv=0.0, dampratio=0.0, timeconst=0.0, inheritrange=0.0, **kwargs):
        """
        Initialize the PositionActuator object with the given parameters.

        Parameters:
        - kp: Position feedback gain (default: 1.0).
        - kv: Damping applied by the actuator (default: 0.0).
        - dampratio: Damping ratio (default: 0.0).
        - timeconst: Time-constant of optional first-order filter (default: 0.0).
        - inheritrange: Automatically set ctrlrange based on the target's range (default: 0.0).
        - kwargs: Additional parameters inherited from the Actuator class.
        """
        super().__init__(**kwargs)  # Initialize the parent Actuator class
        self.kp = kp
        self.kv = kv
        self.dampratio = dampratio
        self.timeconst = timeconst
        self.inheritrange = inheritrange

    def __repr__(self):
        return (f"PositionActuator(name={self.name}, kp={self.kp}, kv={self.kv}, "
                f"dampratio={self.dampratio}, timeconst={self.timeconst}, "
                f"inheritrange={self.inheritrange}, joint={self.joint})")

    def to_xml(self, joint_name: Optional[str] = None) -> ET.Element:
        """Serialize this PositionActuator to a <position> XML element.
        If joint_name is provided it overrides self.joint for the element.
        """
        elem = ET.Element('position')
        if getattr(self, "name", None):
            elem.set('name', str(self.name))

        joint = joint_name if joint_name is not None else getattr(self, "joint", None)
        if joint:
            elem.set('joint', str(joint))

        # Only set a 'class' attribute if it names a real default-class (avoid using the tag name)
        if getattr(self, "class_type", None):
            elem.set('class', str(self.class_type))

        # required/primary attrs
        elem.set('kp', str(self.kp))

        # optional numeric attrs (use isclose to avoid float equality)
        if getattr(self, 'kv', None) is not None and not math.isclose(float(self.kv), 0.0, abs_tol=1e-12):
            elem.set('kv', str(self.kv))

        if getattr(self, 'gear', None) is not None:
            elem.set('gear', str(self.gear))

        # ctrl/force limits
        if getattr(self, 'ctrllimited', False) and getattr(self, 'ctrlrange', None):
            cr = self.ctrlrange
            elem.set('ctrllimited', 'true')
            elem.set('ctrlrange', f"{cr[0]} {cr[1]}")
        if getattr(self, 'forcelimited', False) and getattr(self, 'forcerange', None):
            fr = self.forcerange
            elem.set('forcelimited', 'true')
            elem.set('forcerange', f"{fr[0]} {fr[1]}")

        # timeconstant / dampratio
        if getattr(self, 'timeconst', 0.0) and (not math.isclose(float(self.timeconst), 0.0, abs_tol=1e-12)):
            elem.set('timeconst', str(self.timeconst))
        if getattr(self, 'dampratio', 0.0) and (not math.isclose(float(self.dampratio), 0.0, abs_tol=1e-12)):
            elem.set('dampratio', str(self.dampratio))

        return elem