from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class Cylinder:
    """Represents a cylinder geometry matching database structure."""
    
    id: int
    class_id: int
    component_name: str
    body_name: str
    radius: float
    height: float
    axis: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    created_at: str
    class_name: Optional[str] = None