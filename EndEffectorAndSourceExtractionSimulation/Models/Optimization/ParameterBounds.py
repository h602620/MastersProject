
from dataclasses import dataclass

import numpy as np
@dataclass
class ParameterBounds:
    """Bounds for a single parameter."""
    name: str
    lower: float
    upper: float
    initial: float
    
    def clip(self, value: float) -> float:
        """Clip value to bounds."""
        return np.clip(value, self.lower, self.upper)
