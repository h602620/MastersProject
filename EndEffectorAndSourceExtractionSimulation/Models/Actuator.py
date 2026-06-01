from abc import ABC, abstractmethod

class Actuator(ABC):
    """Represents a MuJoCo motor/actuator definition.

    Subclasses must implement to_xml(self) -> xml.etree.ElementTree.Element.
    """

    def __init__(self, name=None, class_type=None, group=None, ctrllimited=None, forcelimited=None, ctrlrange=None, 
                 forcerange=None, lengthrange=None, gear=None, cranklength=None, joint=None, jointinparent=None, 
                 tendon=None, cranksite=None, slidersite=None, site=None, refsite=None, user=None):
        """
        Initialize the Actuator object with the given parameters.
        Parameters:
        - name: Name of the actuator.
        - class_type: Class of the actuator.
        - group: Group ID for the actuator.
        - ctrllimited: Whether control is limited (True/False).
        - forcelimited: Whether force is limited (True/False).
        - ctrlrange: Control range (tuple or list).
        - forcerange: Force range (tuple or list).
        - lengthrange: Length range (tuple or list).
        - gear: Gear ratio.
        - cranklength: Length of the crank.
        - joint: Associated joint name.
        - jointinparent: Joint in the parent body.
        - tendon: Associated tendon name.
        - cranksite: Crank site name.
        - slidersite: Slider site name.
        - site: Associated site name.
        - refsite: Reference site name.
        - user: User-defined parameters.
        """
        self.name = name
        self.class_type = class_type
        self.group = group
        self.ctrllimited = ctrllimited
        self.forcelimited = forcelimited
        self.ctrlrange = ctrlrange
        self.forcerange = forcerange
        self.lengthrange = lengthrange
        self.gear = gear
        self.cranklength = cranklength
        self.joint = joint
        self.jointinparent = jointinparent
        self.tendon = tendon
        self.cranksite = cranksite
        self.slidersite = slidersite
        self.site = site
        self.refsite = refsite
        self.user = user

    @abstractmethod
    def to_xml(self):
        """Serialize actuator to an xml.etree.ElementTree.Element.
        Must be implemented by subclasses.
        """
        raise NotImplementedError

