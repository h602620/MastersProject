from typing import Dict, Iterator, List, Optional
from .MuJoCoObjects.MuJoCoMaterial import MuJoCoMaterial


class MaterialRegistry:
    """Replaces Set[str] used_material_names and Dict[str, Dict[str, str]] material_definitions."""

    def __init__(self):
        self._materials: Dict[str, MuJoCoMaterial] = {}

    def add(self, material: MuJoCoMaterial) -> None:
        self._materials[material.name] = material

    def get(self, name: str) -> Optional[MuJoCoMaterial]:
        return self._materials.get(name)

    def __contains__(self, item) -> bool:
        if isinstance(item, str):
            return item in self._materials
        if isinstance(item, MuJoCoMaterial):
            return item.name in self._materials
        return False

    def __iter__(self) -> Iterator[MuJoCoMaterial]:
        return iter(self._materials.values())

    def __len__(self) -> int:
        return len(self._materials)

    def clear(self) -> None:
        self._materials.clear()

    def names(self) -> List[str]:
        return list(self._materials.keys())