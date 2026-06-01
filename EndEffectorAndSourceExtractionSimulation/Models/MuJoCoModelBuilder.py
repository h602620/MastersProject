from typing import List, Optional, Dict, Set, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET
from .MuJoCoObjects import MuJoCoBody, MuJoCoInertial, MuJoCoJoint, MuJoCoGeom
from .MeshReference import MeshReference
from .SelectionSet import SelectionSet
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
from typing import Dict, List, Set, Optional, Tuple

from Models.SelectionSet import SelectionSet, MeshReference

from Models.MuJoCoObjects.MuJoCoBody import MuJoCoBody
from Models.MuJoCoObjects.MuJoCoGeom import MuJoCoGeom
from Models.MuJoCoObjects.MuJoCoJoint import MuJoCoJoint
from Models.MuJoCoObjects.MuJoCoInertial import MuJoCoInertial


from Services.Services import get_mass_properties_for_component

from Helpers.Group_Methods import (
    generate_xml_collision_geoms_for_selection_set,
    generate_selection_set_visual_geom_file,
)

from Helpers.Spring_Methods import add_spring_joint_for_selection_set


class MuJoCoModelBuilder:
    """Builds a list of root MuJoCoBody objects from selection-set data."""

    def __init__(self,
                 db_path: str,
                 all_class_visual_meshes: Dict[str, List[MeshReference]],
                 generated_geom_files: Set[str],
                 gripper_excluded: str):
        self.db_path = db_path
        self.all_class_visual_meshes = all_class_visual_meshes
        self.generated_geom_files = generated_geom_files
        self.gripper_excluded = gripper_excluded

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def build_class_body(self,
                         class_name: str,
                         class_info,
                         sets: List[SelectionSet]) -> MuJoCoBody:
        """Build the parent body for one class and attach all child bodies."""
        parent = MuJoCoBody(
            name=f"{class_name}_group",
            pos=np.array([class_info.position_x,
                          class_info.position_y,
                          class_info.position_z]),
        )

        for ss in sets:
            child = self._build_selection_set_body(ss)
            parent.add_child(child)

        return parent

    def build_ungrouped_bodies(self, sets: List[SelectionSet]) -> List[MuJoCoBody]:
        return [self._build_selection_set_body(ss) for ss in sets]

    # ------------------------------------------------------------------ #
    # Per-selection-set body
    # ------------------------------------------------------------------ #

    def _build_selection_set_body(self, ss: SelectionSet) -> MuJoCoBody:
        mass_props = get_mass_properties_for_component(ss.clean_name, db_path=self.db_path)
        qw, qx, qy, qz = mass_props.principal_quat

        inertial = MuJoCoInertial(
            mass=mass_props.mass,
            pos=np.zeros(3),
            quat=(1.0, 0.0, 0.0, 0.0),
            diaginertia=(
                mass_props.principal_ixx,
                mass_props.principal_iyy,
                mass_props.principal_izz,
            ),
        )

        body = MuJoCoBody(
            name=ss.name,
            pos=ss.translation.copy(),
            quat=(qw, qx, qy, qz),
            inertial=inertial,
        )

        # Spring / slide joint (delegates to existing helper via a shim)
        self._attach_spring_joint(body, ss, principal_quat=(qw, qx, qy, qz))

        # Visual geom include
        self._attach_visual_geoms(body, ss)

        # Collision geom include
        self._attach_collision_geoms(body, ss)

        # Inline cylinder geoms
        self._attach_cylinders(body, ss, principal_quat=(qw, qx, qy, qz))

        return body

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _attach_spring_joint(self,
                              body: MuJoCoBody,
                              ss: SelectionSet,
                              principal_quat: Tuple) -> None:
        """
        Re-use the existing add_spring_joint_for_selection_set helper by
        building a temporary ET.Element, then reading back what it added.
        """
        tmp = ET.Element('body')
        add_spring_joint_for_selection_set(tmp, ss, principal_quat=principal_quat)
        for joint_elem in tmp.findall('joint'):
            axis_str = joint_elem.get('axis', '0 0 1')
            axis = np.array([float(v) for v in axis_str.split()])
            pos_str = joint_elem.get('pos', '0 0 0')
            pos = np.array([float(v) for v in pos_str.split()])
            range_str = joint_elem.get('range')
            rng = tuple(float(v) for v in range_str.split()) if range_str else None
            joint = MuJoCoJoint(
                name=joint_elem.get('name', f"{ss.name}_joint"),
                joint_type=joint_elem.get('type', 'slide'),
                pos=pos,
                axis=axis,
                limited=joint_elem.get('limited', 'true') == 'true',
                range=rng,
                stiffness=float(joint_elem.get('stiffness', 0)),
                springref=float(joint_elem.get('springref', 0)),
                damping=float(joint_elem.get('damping', 0)),
                frictionloss=float(joint_elem.get('frictionloss', 0)),
            )
            body.add_joint(joint)

    def _attach_visual_geoms(self, body: MuJoCoBody, ss: SelectionSet) -> None:
        visual_meshes = (
            self.all_class_visual_meshes.get(ss.clean_name)
            or ss.visual_meshes
        )
        path = generate_selection_set_visual_geom_file(
            ss, visual_meshes, self.generated_geom_files
        )
        if path:
            body.add_include(path)

    def _attach_collision_geoms(self, body: MuJoCoBody, ss: SelectionSet) -> None:
        path = generate_xml_collision_geoms_for_selection_set(
            self.generated_geom_files, ss, ss.clean_name
        )
        if path:
            body.add_include(path)

    def _attach_cylinders(self,
                           body: MuJoCoBody,
                           ss: SelectionSet,
                           principal_quat: Tuple) -> None:
        if not ss.cylinders:
            return

        qw, qx, qy, qz = principal_quat
        rotation = R.from_quat([qx, qy, qz, qw])
        world_to_body = rotation.inv()

        mass_props = get_mass_properties_for_component(ss.clean_name, db_path=self.db_path)
        com_world = np.array([
            mass_props.com_world_x,
            mass_props.com_world_y,
            mass_props.com_world_z,
        ])

        z_axis = np.array([0.0, 0.0, 1.0])

        for i, cylinder in enumerate(ss.cylinders):
            axis_world = np.array(cylinder.axis)
            axis_world /= np.linalg.norm(axis_world)
            origin_world = np.array(cylinder.origin)

            origin_body = world_to_body.apply(origin_world - com_world)
            axis_body = world_to_body.apply(axis_world)
            axis_body /= np.linalg.norm(axis_body)
            center_body = origin_body + axis_body * (cylinder.height / 2)

            quat: Optional[Tuple] = None
            if not np.allclose(axis_body, z_axis, atol=1e-6):
                rot_axis = np.cross(z_axis, axis_body)
                if np.linalg.norm(rot_axis) > 1e-6:
                    rot_axis /= np.linalg.norm(rot_axis)
                    angle = np.arccos(np.clip(np.dot(z_axis, axis_body), -1.0, 1.0))
                    q = R.from_rotvec(angle * rot_axis).as_quat()
                    quat = (q[3], q[0], q[1], q[2])
                elif np.dot(z_axis, axis_body) < 0:
                    q = R.from_rotvec([np.pi, 0.0, 0.0]).as_quat()
                    quat = (q[3], q[0], q[1], q[2])

            geom = MuJoCoGeom(
                name=f"{ss.name}_cylinder_{i}",
                geom_type='cylinder',
                mujoco_class=ss.cylinder_class,
                pos=center_body,
                quat=quat,
                size=(cylinder.radius, cylinder.height / 2),
                rgba=tuple(float(v) for v in ss.get_cylinder_rgba().split()),
            )
            body.add_geom(geom)

