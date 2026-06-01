import xml.etree.ElementTree as ET
import os
from typing import Dict, List, Set, Any

from Models.SelectionSet import SelectionSet, MeshReference
from Models.DefaultClasses import DefaultClassManager
from Models.MuJoCoXMLSerializer import MuJoCoXMLSerializer
from Models.MuJoCoModelBuilder import MuJoCoModelBuilder

from Services.Services import get_selection_sets, get_all_classes, get_camera_sites
from Helpers.Motor_Methods import add_EE_actuation_models
from Helpers.Camera_Methods import add_camera_to_body
from Helpers.Formatation_Methods import add_include_if_valid
from Helpers.Group_Methods import (
    discover_and_populate_meshes_for_selection_set,
    discover_class_visual_meshes,
    add_selection_set_assets_to_main_asset,
    generate_xml_class_visual_meshes,
)
from Helpers.Initialization_Methods import (
    create_root_element,
    add_compiler_settings,
    add_physics_options,
    add_size_limits,
    add_default_materials,
    create_default_classes,
)
from Helpers.Finalization_Methods import save_xml, generate_scene_xml_minimal


# ---------------------------------------------------------------------------
# Model builder – produces MuJoCoBody trees from SelectionSet data
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Main generator – orchestrates discovery, building, and serialisation
# ---------------------------------------------------------------------------

class MuJoCoXMLGenerator:
    """Generate MuJoCo XML files from SelectionSet objects."""

    def __init__(self,
                 model_name: str = 'CERN_Assembly_Database',
                 db_path: str = 'selection_sets.db',
                 default_material_opacity: float = 1.0,
                 gripper_type: str = 'mesh'):
        self.model_name = model_name
        self.db_path = db_path
        self.default_material_opacity = float(default_material_opacity)

        if gripper_type not in ('mesh', 'cylinder'):
            raise ValueError(f"gripper_type must be 'mesh' or 'cylinder', got '{gripper_type}'")
        self.gripper_type = gripper_type
        self._update_gripper_names()

        self.default_class_manager = DefaultClassManager()
        self.available_default_classes: Set[str] = set(self.default_class_manager.classes.keys())
        self.available_default_classes.add("visual_class")

        self.physics_config = {
            'timestep': '0.002',
            'iterations': '50',
            'solver': 'Newton',
            'gravity': '0 0 -9.81',
        }
        self.size_limits = {
            'njmax': '3000',
            'nconmax': '2000',
            'nstack': '10000000',
        }

        # State reset on each generate call
        self._reset()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def set_gripper_type(self, gripper_type: str) -> None:
        if gripper_type not in ('mesh', 'cylinder'):
            raise ValueError(f"Invalid gripper_type '{gripper_type}'")
        self.gripper_type = gripper_type
        self._update_gripper_names()

    def generate_from_selection_sets(self,
                                     output_path: str = None,
                                     auto_discover_meshes: bool = True,
                                     base_visual_folder: str = "Assemblyfiles/Visuals",
                                     generate_scene: bool = True) -> str:
        self._reset()

        # ── Load data ────────────────────────────────────────────────────
        all_ss = get_selection_sets(self.db_path)
        selection_sets = [ss for ss in all_ss if ss.clean_name != self.excluded_gripper]

        all_classes = get_all_classes(self.db_path)
        class_name_to_info = {c.class_name: c for c in all_classes}

        all_camera_sites = get_camera_sites(self.db_path)
        camera_sites_by_class: Dict[str, list] = {}
        for site in all_camera_sites:
            camera_sites_by_class.setdefault(site.class_name, []).append(site)

        groups: Dict[str, List[SelectionSet]] = {}
        for ss in selection_sets:
            groups.setdefault(ss.class_name.strip() or "Ungrouped", []).append(ss)

        class_names = [k for k in groups if k != "Ungrouped"]

        # ── Discover meshes ──────────────────────────────────────────────
        self._discover_all_visuals(class_names, selection_sets, base_visual_folder)
        if auto_discover_meshes:
            self._discover_meshes_for_selection_sets(selection_sets)

        # ── Build ET root (header, defaults, asset) ──────────────────────
        mujoco_root = self._build_xml_header()
        asset = ET.SubElement(mujoco_root, 'asset')
        add_default_materials(self.used_material_names, asset,
                              default_alpha=self.default_material_opacity)
        self._add_all_class_visual_assets(asset)
        add_selection_set_assets_to_main_asset(
            asset, selection_sets, self.used_material_names,
            self.generated_mesh_files, self.included_mesh_files,
            default_alpha=self.default_material_opacity,
        )

        # ── Build worldbody using MuJoCoBody objects ─────────────────────
        worldbody = ET.SubElement(mujoco_root, 'worldbody')
        actuator_elem = ET.SubElement(mujoco_root, 'actuator')
        sensor_elem = ET.SubElement(mujoco_root, 'sensor')

        serializer = MuJoCoXMLSerializer()

        builder = MuJoCoModelBuilder(
            db_path=self.db_path,
            all_class_visual_meshes=self.all_class_visual_meshes,
            generated_geom_files=self.generated_geom_files,
            gripper_excluded=self.excluded_gripper,
        )

        for class_name in sorted(groups):
            sets = groups[class_name]

            if class_name != "Ungrouped" and class_name in class_name_to_info:
                class_info = class_name_to_info[class_name]
                class_body = builder.build_class_body(class_name, class_info, sets)
                class_elem = serializer.write_body(worldbody, class_body)

                # Source freejoint
                if class_name == "Source":
                    fj = ET.Element('freejoint')
                    fj.set('name', f"{class_name}_freejoint")
                    class_elem.insert(0, fj)

                # EE actuation
                if class_name == "EE":
                    add_EE_actuation_models(class_elem, actuator_elem, sensor_elem, class_name)

                # Cameras
                for site in camera_sites_by_class.get(class_name, []):
                    add_camera_to_body(class_elem, site, class_name)
            else:
                for body_obj in builder.build_ungrouped_bodies(sets):
                    serializer.write_body(worldbody, body_obj)

        # ── Save ─────────────────────────────────────────────────────────
        if output_path is None:
            output_path = f"output/{self.model_name}.xml"

        save_xml(mujoco_root, output_path)

        scene_path = None
        if generate_scene:
            scene_path = generate_scene_xml_minimal(
                model_file=os.path.basename(output_path),
                output_path=output_path.replace('.xml', '_scene.xml'),
                scene_name=f"{self.model_name}_Scene",
            )

        return scene_path if generate_scene else output_path

    def generate_combined_model(self, output_path: str = None) -> str:
        if output_path is None:
            output_path = f"output/{self.model_name}_combined.xml"
        return self.generate_from_selection_sets(output_path, auto_discover_meshes=True)

    def get_selection_set_summary(self) -> Dict[str, Any]:
        selection_sets = get_selection_sets(self.db_path)
        groups: Dict[str, List[SelectionSet]] = {}
        for ss in selection_sets:
            groups.setdefault(ss.class_name.strip() or "Ungrouped", []).append(ss)

        class_names = [k for k in groups if k != "Ungrouped"]
        self._discover_all_visuals(class_names, selection_sets)

        summary: Dict[str, Any] = {
            'total_selection_sets': len(selection_sets),
            'classes': {},
            'total_visual_meshes': 0,
            'total_collision_meshes': 0,
            'total_cylinders': 0,
            'total_class_visuals': sum(
                len(m) for m in self.all_class_visual_meshes.values()
            ),
        }
        for ss in selection_sets:
            cls = ss.class_name
            entry = summary['classes'].setdefault(cls, {
                'count': 0, 'visual_meshes': 0,
                'collision_meshes': 0, 'cylinders': 0,
                'class_visuals': len(self.all_class_visual_meshes.get(cls, [])),
            })
            entry['count'] += 1
            entry['visual_meshes'] += len(ss.visual_meshes)
            entry['collision_meshes'] += len(ss.collision_meshes)
            entry['cylinders'] += len(ss.cylinders)
            summary['total_visual_meshes'] += len(ss.visual_meshes)
            summary['total_collision_meshes'] += len(ss.collision_meshes)
            summary['total_cylinders'] += len(ss.cylinders)

        return summary

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _reset(self) -> None:
        self.used_mesh_names: Set[str] = set()
        self.used_material_names: Set[str] = set()
        self.generated_geom_files: Set[str] = set()
        self.generated_mesh_files: Set[str] = set()
        self.included_mesh_files: Set[str] = set()
        self.included_geom_files: Set[str] = set()
        self.all_class_visual_meshes: Dict[str, List[MeshReference]] = {}
        self.class_material_definitions: Dict[str, Dict[str, Dict[str, str]]] = {}

    def _update_gripper_names(self) -> None:
        if self.gripper_type == 'mesh':
            self.active_gripper = "EE_Gripper"
            self.excluded_gripper = "EE_Cylinderbased_Gripper"
        else:
            self.active_gripper = "EE_Cylinderbased_Gripper"
            self.excluded_gripper = "EE_Gripper"

    def _build_xml_header(self) -> ET.Element:
        root = create_root_element(self.model_name)
        add_compiler_settings(root)
        visual = ET.SubElement(root, 'visual')
        g = ET.SubElement(visual, 'global')
        g.set('offwidth', '1920')
        g.set('offheight', '1080')
        ET.SubElement(visual, 'quality').set('shadowsize', '4096')
        add_physics_options(root, self.physics_config)
        add_size_limits(root, self.size_limits)
        create_default_classes(root)
        return root

    def _discover_meshes_for_selection_sets(self, selection_sets: List[SelectionSet]) -> None:
        for ss in selection_sets:
            if not ss.collision_meshes:
                discover_and_populate_meshes_for_selection_set(ss)

    def _discover_all_visuals(self,
                               class_names: List[str],
                               selection_sets: List[SelectionSet],
                               base_visual_folder: str = "Assemblyfiles/Visuals") -> None:
        # 1. Try class-level folder first (e.g. Source/Source_Visual)
        for name in class_names:
            if name not in self.all_class_visual_meshes:
                meshes, mat_defs = discover_class_visual_meshes(name, base_visual_folder)
                if meshes:
                    self.all_class_visual_meshes[name] = meshes
                    self.class_material_definitions[name] = mat_defs

        # 2. For each selection set, try component-level folder
        #    e.g. CU_In -> Assemblyfiles/Visuals/CU/CU_In/CU_In_Visual
        for ss in selection_sets:
            if ss.clean_name and ss.clean_name not in self.all_class_visual_meshes:
                # Try component-specific path: <base>/<class>/<clean_name>/<clean_name>_Visual
                component_folder = os.path.join(
                    base_visual_folder,
                    ss.class_name,
                    ss.clean_name,
                    f"{ss.clean_name}_Visual"
                )
                meshes, mat_defs = discover_class_visual_meshes(
                    ss.clean_name, 
                    base_visual_folder,
                    override_folder=component_folder   # pass explicit path
                )
                if meshes:
                    self.all_class_visual_meshes[ss.clean_name] = meshes
                    self.class_material_definitions[ss.clean_name] = mat_defs
                else:
                    # Fallback: try <base>/<clean_name>/<clean_name>_Visual
                    fallback_folder = os.path.join(
                        base_visual_folder,
                        ss.clean_name,
                        f"{ss.clean_name}_Visual"
                    )
                    meshes, mat_defs = discover_class_visual_meshes(
                        ss.clean_name,
                        base_visual_folder,
                        override_folder=fallback_folder
                    )
                    if meshes:
                        self.all_class_visual_meshes[ss.clean_name] = meshes
                        self.class_material_definitions[ss.clean_name] = mat_defs

    def _add_all_class_visual_assets(self, asset: ET.Element) -> None:
        # First pass: collect and add all unique materials
        for class_name, mesh_refs in self.all_class_visual_meshes.items():
            for mat_name, mat_attrs in self.class_material_definitions.get(class_name, {}).items():
                if mat_name not in self.used_material_names:
                    parts = str(mat_attrs.get('rgba', '0.8 0.8 0.8 1.0')).split()
                    rgb = ' '.join(parts[:3]) if len(parts) >= 3 else '0.8 0.8 0.8'
                    alpha = max(0.0, min(1.0, float(self.default_material_opacity)))
                    mat_elem = ET.SubElement(asset, 'material')
                    mat_elem.set('name', mat_name)
                    mat_elem.set('rgba', f"{rgb} {alpha}")
                    mat_elem.set('specular', mat_attrs.get('specular', '0.5'))
                    mat_elem.set('shininess', mat_attrs.get('shininess', '0.5'))
                    self.used_material_names.add(mat_name)

        # Second pass: generate mesh files for all classes
        for class_name, mesh_refs in self.all_class_visual_meshes.items():
            mesh_file = generate_xml_class_visual_meshes(
                class_name, mesh_refs, self.generated_mesh_files
            )
            if mesh_file and mesh_file not in self.included_mesh_files:
                add_include_if_valid(asset, mesh_file)
                self.included_mesh_files.add(mesh_file)

            for mr in mesh_refs:
                self.used_mesh_names.add(mr.mesh_name)