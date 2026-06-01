
import numpy as np
from dataclasses import dataclass
from typing import List
from Models.Optimization.ContactParameter import ContactParameter
@dataclass
class ClassParameterSet:
    """Defines parameters to optimize for a specific geom class."""
    class_name: str
    parameters: List[ContactParameter]
    
    def __repr__(self):
        return f"ClassParameterSet(class_name='{self.class_name}', n_params={len(self.parameters)})"

