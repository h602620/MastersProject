from typing import Dict, Iterator, List, Optional


class GeneratedFile:
    """Replaces bare str path tracking for generated XML files."""

    def __init__(self, path: str, owner_name: str, file_category: str):
        self.path = path                    # e.g. "output/Visuals/CU_In/CU_In_visual_meshes.xml"
        self.owner_name = owner_name        # e.g. "CU_In"
        self.file_category = file_category  # 'visual_mesh', 'collision_mesh', 'visual_geom', 'collision_geom'

    def __repr__(self) -> str:
        return f"GeneratedFile({self.file_category}, owner={self.owner_name}, path={self.path})"


class FileRegistry:
    """Replaces Set[str] for generated_mesh_files, generated_geom_files,
    included_mesh_files, included_geom_files."""

    def __init__(self):
        self._files: Dict[str, GeneratedFile] = {}

    def add(self, file: GeneratedFile) -> None:
        self._files[file.path] = file

    def get(self, path: str) -> Optional[GeneratedFile]:
        return self._files.get(path)

    def __contains__(self, item) -> bool:
        if isinstance(item, str):
            return item in self._files
        if isinstance(item, GeneratedFile):
            return item.path in self._files
        return False

    def __iter__(self) -> Iterator[GeneratedFile]:
        return iter(self._files.values())

    def __len__(self) -> int:
        return len(self._files)

    def clear(self) -> None:
        self._files.clear()

    def by_owner(self, owner_name: str) -> List[GeneratedFile]:
        return [f for f in self._files.values() if f.owner_name == owner_name]

    def by_category(self, category: str) -> List[GeneratedFile]:
        return [f for f in self._files.values() if f.file_category == category]