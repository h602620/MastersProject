from typing import List, Optional, Dict
from Models.SelectionSet import SelectionSet, MeshReference
from EndEffectorAndSourceExtractionSimulation.Models.MaterialRegistry import MaterialRegistry


class SelectionSetData:
    """Holds all pre-collected mesh and material data for a SelectionSet before XML generation."""

    def __init__(self, selection_set: SelectionSet):
        self.selection_set = selection_set
        self.visual_meshes: List[MeshReference] = []
        self.collision_meshes: List[MeshReference] = []
        self.material_registry: MaterialRegistry = MaterialRegistry()
        self.visual_geom_path: Optional[str] = None
        self.collision_geom_path: Optional[str] = None
        self.visual_mesh_path: Optional[str] = None
        self.collision_mesh_path: Optional[str] = None

    @property
    def clean_name(self) -> str:
        return self.selection_set.clean_name

    @property
    def class_name(self) -> str:
        return self.selection_set.class_name

    def __repr__(self) -> str:
        return (f"SelectionSetData(name={self.clean_name}, "
                f"visual={len(self.visual_meshes)}, "
                f"collision={len(self.collision_meshes)})")