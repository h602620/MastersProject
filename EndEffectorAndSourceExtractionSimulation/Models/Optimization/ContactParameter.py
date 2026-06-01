from dataclasses import dataclass
from typing import Optional, List
import numpy as np
from lxml import etree


@dataclass
class ContactParameter:
    """
    Defines a parameter to optimize with bounds and update logic.
    Supports both scalar and vector parameters (e.g., friction, solimp).
    All values are stored as numpy arrays internally.
    
    Generalized to work with any XML element type (geom, joint, motor, body, etc.)
    by searching for elements by name and setting the specified attribute.
    """
    name: str
    lower: np.ndarray
    upper: np.ndarray
    initial: np.ndarray
    xml_attribute: str  # XML attribute name (e.g., 'friction', 'damping', 'gear')
    target_names: List[str]  # Names of elements to apply parameter to
    element_type: str = 'geom'  # XML element type: 'geom', 'joint', 'motor', 'body', etc.
    search_path: Optional[str] = None  # XPath search pattern (auto-generated if None)
    description: Optional[str] = None
    
    def __init__(self, name: str, lower, upper, initial, 
                 xml_attribute: str, target_names: List[str],
                 element_type: str = 'geom',
                 search_path: Optional[str] = None,
                 description: Optional[str] = None):
        """
        Initialize parameter with array conversion.
        
        Parameters accept scalars, lists, or arrays - all converted to numpy arrays.
        
        Args:
            name: Parameter identifier for optimization
            lower: Lower bounds (scalar or array)
            upper: Upper bounds (scalar or array)
            initial: Initial values (scalar or array)
            xml_attribute: XML attribute to update (e.g., 'friction', 'damping', 'gear')
            target_names: List of element names to apply parameter to
            element_type: Type of XML element ('geom', 'joint', 'motor', 'body', 'actuator', etc.)
            search_path: Custom XPath search pattern (auto-generated if None)
            description: Optional description
        """
        self.name = name
        self.lower = np.atleast_1d(np.asarray(lower, dtype=np.float64))
        self.upper = np.atleast_1d(np.asarray(upper, dtype=np.float64))
        self.initial = np.atleast_1d(np.asarray(initial, dtype=np.float64))
        self.xml_attribute = xml_attribute
        self.target_names = target_names if isinstance(target_names, list) else [target_names]
        self.element_type = element_type
        self.search_path = search_path
        self.description = description
        
        self._validate()
    
    def _validate(self):
        """Validate parameter bounds and dimensions."""
        if not (len(self.lower) == len(self.upper) == len(self.initial)):
            raise ValueError(
                f"Parameter '{self.name}': dimensions must match. "
                f"lower={len(self.lower)}, upper={len(self.upper)}, initial={len(self.initial)}"
            )
        
        for i in range(len(self.initial)):
            if not (self.lower[i] <= self.initial[i] <= self.upper[i]):
                raise ValueError(
                    f"Parameter '{self.name}[{i}]': initial value {self.initial[i]} "
                    f"must be between lower={self.lower[i]} and upper={self.upper[i]}"
                )
        
        if not self.target_names:
            raise ValueError(f"Parameter '{self.name}': target_names cannot be empty")
    
    @property
    def dimension(self) -> int:
        """Number of scalar values in this parameter."""
        return len(self.initial)
    
    def clip(self, values) -> np.ndarray:
        """Clip values to parameter bounds."""
        values = np.atleast_1d(np.asarray(values, dtype=np.float64))
        
        if len(values) != self.dimension:
            raise ValueError(f"Expected {self.dimension} values, got {len(values)}")
        
        return np.clip(values, self.lower, self.upper)
    
    def _get_search_path(self) -> str:
        """Get XPath search pattern for finding elements."""
        if self.search_path:
            return self.search_path
        
        # Auto-generate search path based on element type
        if self.element_type == 'geom' and any('_class' in name for name in self.target_names):
            # Special case: searching for geom class definitions
            return './/default[@class]'
        else:
            # General case: search for any element of the specified type
            return f'.//{self.element_type}'
    
    def apply(self, root: etree.Element, values) -> None:
        """
        Apply parameter values to XML elements by setting the specified attribute.
        
        Searches for elements matching target_names and updates the xml_attribute.
        
        Args:
            root: Root XML element to search from
            values: Parameter values to apply
        """
        clipped_values = self.clip(values)
        search_path = self._get_search_path()
        
        # Format value as space-separated string for multi-value parameters
        if self.dimension > 1:
            value_string = ' '.join([f"{v:.6f}" for v in clipped_values])
        else:
            value_string = f"{clipped_values[0]:.6f}"
        
        found_count = 0
        
        for target_name in self.target_names:
            # Search for the element
            element = None
            
            # Special handling for class-based geom definitions
            if self.element_type == 'geom' and '_class' in target_name:
                for default in root.findall(search_path):
                    if default.get('class') == target_name:
                        # Find geom within the class definition
                        geom = default.find('geom')
                        if geom is not None:
                            element = geom
                            break
            else:
                # General element search by name attribute
                for elem in root.findall(search_path):
                    if elem.get('name') == target_name:
                        element = elem
                        break
            
            if element is None:
                print(f"  Warning: Could not find {self.element_type} '{target_name}' in XML")
                continue
            
            # Apply the value
            element.set(self.xml_attribute, value_string)
            found_count += 1
            print(f"  Applied {self.xml_attribute}='{value_string}' to {self.element_type} '{target_name}'")
        
        if found_count == 0:
            raise ValueError(
                f"Parameter '{self.name}': None of the target {self.element_type}s were found: {self.target_names}"
            )



