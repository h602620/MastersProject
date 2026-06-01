from dataclasses import dataclass, field
from typing import Dict, Optional
import xml.etree.ElementTree as ET


@dataclass
class GeomClassDefinition:
    """Defines properties for a MuJoCo geom class."""
    name: str
    parent_class: Optional['GeomClassDefinition'] = None  # Direct reference to parent
    group: Optional[int] = None
    geom_type: Optional[str] = None
    contype: Optional[str] = None
    conaffinity: Optional[str] = None
    friction: Optional[str] = None
    solref: Optional[str] = None
    solimp: Optional[str] = None
    rgba: Optional[str] = None
    rgb: Optional[str] = None   # Separate RGB override
    alpha: Optional[float] = None  # Separate alpha channel override
    material: Optional[str] = None
    margin: Optional[str] = None  
    
    def get_inherited_value(self, attr_name: str):
        """Get attribute value with inheritance fallback."""
        value = getattr(self, attr_name)
        if value is not None:
            return value
        if self.parent_class is not None:
            return self.parent_class.get_inherited_value(attr_name)
        return None
    
    
    def to_xml(self, parent: ET.Element) -> ET.Element:
        """Convert this class definition to XML with inherited properties."""
        default_elem = ET.SubElement(parent, 'default')
        default_elem.set('class', self.name)
        
        geom_elem = ET.SubElement(default_elem, 'geom')
        
        # Get inherited values
        group = self.get_inherited_value('group')
        geom_type = self.get_inherited_value('geom_type')
        contype = self.get_inherited_value('contype')
        conaffinity = self.get_inherited_value('conaffinity')
        friction = self.get_inherited_value('friction')
        solref = self.get_inherited_value('solref')
        solimp = self.get_inherited_value('solimp')
        rgba = self.get_inherited_value('rgba')
        margin = self.get_inherited_value('margin')
        
        if group is not None:
            geom_elem.set('group', str(group))
        if geom_type is not None:
            geom_elem.set('type', geom_type)
        if contype is not None:
            geom_elem.set('contype', contype)
        if conaffinity is not None:
            geom_elem.set('conaffinity', conaffinity)
        if friction is not None:
            geom_elem.set('friction', friction)
        if solref is not None:
            geom_elem.set('solref', solref)
        if solimp is not None:
            geom_elem.set('solimp', solimp)
        if rgba is not None:
            geom_elem.set('rgba', rgba)
        if margin is not None:
            geom_elem.set('margin', margin)
        
        return default_elem


@dataclass
class DefaultClassManager:
    """Manages MuJoCo default class definitions with inheritance support."""
    
    classes: Dict[str, GeomClassDefinition] = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize with standard classes."""
        self._initialize_standard_classes()
    
    def _initialize_standard_classes(self):
        """Create standard MuJoCo class definitions with inheritance."""
        
        # ========== BASE CLASSES (MUST BE DEFINED FIRST) ==========
        
        # Base visual class
        visual_base = GeomClassDefinition(
            name='visual_class',
            group=1,
            geom_type='mesh',
            contype='0',
            conaffinity='0',
            margin='0.0'
        )
        self.classes['visual_class'] = visual_base

        # Base collision class - INCREASED STIFFNESS
        collision_base = GeomClassDefinition(
            name='collision_class',
            group=2,
            geom_type='mesh',
            friction='0.1 0.05 0.05',     
            solref="0.0002 1",              # Reduced from 0.001 to 0.0001 (10x stiffer)
            solimp="0.95 0.99 0.0001 0.5 2",  # Increased from 0.9/0.95 to 0.95/0.99
            margin='0.0'
        )
        self.classes['collision_class'] = collision_base

        # Base cylinder class - INCREASED STIFFNESS
        cylinder_base = GeomClassDefinition(
            name='cylinder_class',
            group=0,
            geom_type='cylinder',
            friction='0.1 0.05 0.05',     
            solref="0.0002 1",              # Reduced from 0.001 to 0.0001 (10x stiffer)
            solimp="0.95 0.99 0.0001 0.5 2",  # Increased from 0.9/0.95 to 0.95/0.99
            margin='0.0'
        )
        self.classes['cylinder_class'] = cylinder_base

        # Aluminum 6062 material classes (inherit from base classes)
        aluminum_collision = GeomClassDefinition(
            name='Aluminum_6062_collision_class',
            parent_class=collision_base,
            friction='1.35 0.3 0.05',
            solref="0.0002 1",              # Increased stiffness
            solimp="0.95 0.99 0.0001 0.5 2"
        )
        self.classes['Aluminum_6062_collision_class'] = aluminum_collision

        aluminum_cylinder = GeomClassDefinition(
            name='Aluminum_6062_cylinder_class',
            parent_class=cylinder_base,
            friction='1.35 0.3 0.05',
            solref='0.0002 1',              # Increased stiffness (was 0.02)
            solimp='0.95 0.99 0.0001',      # Increased from 0.90 0.95
        )
        self.classes['Aluminum_6062_cylinder_class'] = aluminum_cylinder


        # CU_In / CU_Out visual classes
        self.classes['CU_In_visual_class'] = GeomClassDefinition(
            name='CU_In_visual_class',
            parent_class=visual_base,
            group=3
        )
        self.classes['CU_Out_visual_class'] = GeomClassDefinition(
            name='CU_Out_visual_class',
            parent_class=visual_base,
            group=3
        )

        # CU_In / CU_Out collision classes - use contype bit 2 (binary: 0010 = 2)
        self.classes['CU_In_collision_class'] = GeomClassDefinition(
            name='CU_In_collision_class',
            parent_class=collision_base,
            contype='2',
            conaffinity='5',
            group=0
        )
        self.classes['CU_Out_collision_class'] = GeomClassDefinition(
            name='CU_Out_collision_class',
            parent_class=collision_base,
            contype='2',
            conaffinity='5',
            group=0
        )

        # CU_Source_Holder classes
        self.classes['CU_Source_Holder_visual_class'] = GeomClassDefinition(
            name='CU_Source_Holder_visual_class',
            parent_class=visual_base
        )
        self.classes['CU_Source_Holder_collision_class'] = GeomClassDefinition(
            name='CU_Source_Holder_collision_class',
            parent_class=collision_base,
            contype='4',
            conaffinity='36',
        )

        # Source classes - inherit from aluminum classes
        self.classes['Source_visual_class'] = GeomClassDefinition(
            name='Source_visual_class',
            parent_class=visual_base,
            group=1
        )
        self.classes['Source_collision_class'] = GeomClassDefinition(
            name='Source_collision_class',
            parent_class=aluminum_collision,
            conaffinity='13',
        )
        self.classes['Source_cylinder_class'] = GeomClassDefinition(
            name='Source_cylinder_class',
            parent_class=aluminum_cylinder,
            conaffinity='13'
        )

        # CU_Spring_Ring classes - NOW INHERIT FROM ALUMINUM CLASSES
        self.classes['CU_Spring_Ring_visual_class'] = GeomClassDefinition(
            name='CU_Spring_Ring_visual_class',
            parent_class=visual_base
        )
        self.classes['CU_Spring_Ring_collision_class'] = GeomClassDefinition(
            name='CU_Spring_Ring_collision_class',
            parent_class=aluminum_collision,
            contype='8',
            conaffinity='1',
        )
        self.classes['CU_Spring_Ring_cylinder_class'] = GeomClassDefinition(
            name='CU_Spring_Ring_cylinder_class',
            parent_class=aluminum_cylinder,
            contype='8',
            conaffinity='1',
        )

        # EE_Gripper classes - inherit from aluminum classes
        self.classes['EE_Gripper_visual_class'] = GeomClassDefinition(
            name='EE_Gripper_visual_class',
            parent_class=visual_base,
            alpha=0.5,
            rgba='0.698039 0.000000 0.000000 0.1'
        )
        self.classes['EE_Gripper_collision_class'] = GeomClassDefinition(
            name='EE_Gripper_collision_class',
            parent_class=aluminum_collision,
            contype='1',
            conaffinity='15',
            group=0
        )

        self.classes['EE_Cylinderbased_Gripper_visual_class'] = GeomClassDefinition(
            name='EE_Cylinderbased_Gripper_visual_class',
            parent_class=visual_base,
        )
        self.classes['EE_Cylinderbased_Gripper_collision_class'] = GeomClassDefinition(
            name='EE_Cylinderbased_Gripper_collision_class',
            parent_class=aluminum_collision,
            contype='32',
            conaffinity='46',  # Changed from 47 to 46 (removes bit 0)
            group=0
        )
        self.classes['EE_Cylinderbased_Gripper_cylinder_class'] = GeomClassDefinition(
            name='EE_Cylinderbased_Gripper_cylinder_class',
            parent_class=aluminum_cylinder,
            group=1,
            contype='32',
            conaffinity='47',
            rgba='0 0 1 1'
        )

        self.classes['EE_Outer_Spring_Ring_collision_class'] = GeomClassDefinition(
            name='EE_Outer_Spring_Ring_collision_class',
            parent_class=collision_base,
            group=6,
            contype='1',
            conaffinity='43',
        )

        # EE spring rings - inherit from aluminum classes
        self.classes['EE_Inner_Spring_Ring_cylinder_class'] = GeomClassDefinition(
            name='EE_Inner_Spring_Ring_cylinder_class',
            parent_class=aluminum_cylinder,
            group=6,
            contype='1',
            conaffinity='10'
        )

       

        self.classes['EE_Cylinders_cylinder_class'] = GeomClassDefinition(
            name='EE_Cylinders_cylinder_class',
            parent_class=aluminum_cylinder,
            group=4,
            contype='1',
            conaffinity='15'
        )
        
        
  
     
    
    def add_class(self, class_def: GeomClassDefinition) -> None:
        """Add or update a class definition."""
        self.classes[class_def.name] = class_def
    
    def get_class(self, name: str) -> Optional[GeomClassDefinition]:
        """Get a class definition by name."""
        return self.classes.get(name)
    
    def remove_class(self, name: str) -> bool:
        """Remove a class definition. Returns True if removed, False if not found."""
        if name in self.classes:
            del self.classes[name]
            return True
        return False
    
    def get_visual_class_for_component(self, component_name: str) -> str:
        """Get the appropriate visual class name for a component."""
        class_name = f"{component_name}_visual_class"
        return class_name if class_name in self.classes else "visual_class"
    
    def get_collision_class_for_component(self, component_name: str) -> str:
        """Get the appropriate collision class name for a component."""
        class_name = f"{component_name}_collision_class"
        return class_name if class_name in self.classes else "collision_class"
    
    def get_cylinder_class_for_component(self, component_name: str) -> str:
        """Get the appropriate cylinder class name for a component."""
        class_name = f"{component_name}_cylinder_class"
        return class_name if class_name in self.classes else "cylinder_class"
    
    def to_xml(self, parent: ET.Element) -> ET.Element:
        """Create XML default section with all class definitions (flat structure)."""
        default_root = ET.SubElement(parent, 'default')
        
        # Add classes in a logical order (base classes first, then derived)
        order = [
            'visual_class',
            'CU_In_visual_class',
            'CU_Out_visual_class',
            'Source_visual_class',
            'collision_class',
            'cylinder_class',
            'CU_Source_Holder_visual_class',
            'CU_Source_Holder_collision_class',
            'CU_Source_Holder_cylinder_class',
            'CU_Spring_Ring_visual_class',
            'CU_Spring_Ring_collision_class',
            'CU_Spring_Ring_cylinder_class'
        ]
        
        for class_name in order:
            if class_name in self.classes:
                self.classes[class_name].to_xml(default_root)
        
        # Add any remaining classes not in the order list
        for class_name, class_def in self.classes.items():
            if class_name not in order:
                class_def.to_xml(default_root)
        
        return default_root
    
    def __repr__(self) -> str:
        return f"DefaultClassManager(classes={list(self.classes.keys())})"