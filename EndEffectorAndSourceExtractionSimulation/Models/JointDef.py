import xml.etree.ElementTree as ET

class JointDef:
    """Represents a revolute joint with limits and center of rotation."""
    def __init__(self, joint_id: int, name: str, min_value: float, max_value: float, center: tuple, axis: tuple = (0, 0, 1)):
        self.joint_id = joint_id
        self.name = name
        self.min_value = min_value
        self.max_value = max_value
        self.center = center  # (x, y, z)
        self.axis = axis      # (ax, ay, az)
        

    def __repr__(self):
        return (f"JointDef({self.joint_id}, name={self.name}, "
                f"limits=({self.min_value}, {self.max_value}), center={self.center}, axis={self.axis})")

    def add_to_body(self, body: ET.Element, joint_type: str = 'hinge', pos: tuple | None = None,
                    damping: float = 100.0, frictionloss: float = 0.5) -> ET.Element:
        """Create and append a <joint> element under `body` using this JointDef.
        Pos defaults to the stored center if not provided.
        """
        if pos is None:
            pos = self.center if getattr(self, 'center', None) is not None else (0.0, 0.0, 0.0)

        joint_elem = ET.SubElement(body, 'joint')
        joint_elem.set('name', self.name)
        joint_elem.set('type', joint_type)
        joint_elem.set('pos', f"{pos[0]} {pos[1]} {pos[2]}")
        joint_elem.set('axis', f"{self.axis[0]} {self.axis[1]} {self.axis[2]}")
        joint_elem.set('range', f"{self.min_value} {self.max_value}")
        joint_elem.set('damping', str(damping))
        joint_elem.set('frictionloss', str(frictionloss))
        return joint_elem