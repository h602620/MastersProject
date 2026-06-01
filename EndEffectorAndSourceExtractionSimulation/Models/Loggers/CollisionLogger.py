import os
import csv
import itertools
from typing import List, Tuple, Dict, Optional, Any
import math
import numpy as np
import mujoco
from dataclasses import dataclass, field
from Models.Loggers.BaseLogger import BaseLogger


class CollisionLogger(BaseLogger):
    """
    Collision logger without internal threading.

    Records per-sample:
      - requested pair statistics (counts, summed force norms)
      - per-body accumulated world force vectors (and their norms)
      - body world poses (x,y,z, rpy) and body-local poses (relative to parent)
      - per-contact world forces and per-contact body-local forces
    """

    @dataclass
    class ContactWorld:
        geom1: int
        geom2: int
        body1: str
        body2: str
        force: Tuple[float, float, float]
        torque: Tuple[float, float, float]
        friction_force: Tuple[float, float, float]  # NEW: tangential friction forces
        friction_torque: Tuple[float, float, float]  # NEW: friction torques

    @dataclass
    class ContactLocal:
        body: str
        geom1: int
        geom2: int
        force_local: Tuple[float, float, float]
        torque_local: Tuple[float, float, float]
        friction_force_local: Tuple[float, float, float]  # NEW
        friction_torque_local: Tuple[float, float, float]  # NEW

    @dataclass
    class SampleSnapshot:
        """Snapshot of collision data at a specific timestep."""
        # Required fields (no defaults) - must come first
        total_contact_force: np.ndarray
        total_contacts: int
        total_pair_force: float  # ADD THIS
        body_pos: Dict[str, Dict[str, Tuple[float, float, float]]]
        body_rotm: Dict[str, Tuple[float, ...]]
        body_forces: Dict[str, float]
        body_force_vecs: Dict[str, Tuple[float, float, float]]
        # Optional fields (with defaults) - must come after
        pair_map: Dict[Tuple[str, str], Tuple[int, float]] = field(default_factory=dict)
        body_vecs: Dict[str, np.ndarray] = field(default_factory=dict)
        collisions_world: List['CollisionLogger.ContactWorld'] = field(default_factory=list)
        collisions_local: List['CollisionLogger.ContactLocal'] = field(default_factory=list)

    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 body_list: Optional[List[str]] = None,
                 body_map: Optional[Dict[str, List[str]]] = None,
                 interval: float = 0.002,
                 folder: str = "csv"):
        # Call parent constructor
        super().__init__(model, data, interval, folder)
        
        if (body_list is None) and (body_map is None):
            raise ValueError("provide body_list or body_map")

        # build unique unordered pairs to monitor
        if body_map is not None:
            pairs = set()
            for a, targets in body_map.items():
                for b in targets:
                    if a == b:
                        continue
                    pair = tuple(sorted((a, b)))
                    pairs.add(pair)
            self.pairs = sorted(pairs)
        else:
            self.pairs = list(itertools.combinations(sorted(set(body_list)), 2))

        # list of body names referenced by pairs
        self.body_names = sorted({n for pair in self.pairs for n in pair})

        # resolve body ids (mj_name2id returns -1 if not found)
        self._body_ids: Dict[str, int] = {}
        for name in self.body_names:
            body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            if body_id < 0:
                raise ValueError(f"Body '{name}' not found in model")
            self._body_ids[name] = body_id

        # reverse mapping id -> name for O(1) lookup
        self._id_to_name: Dict[int, str] = {bid: name for name, bid in self._body_ids.items()}
        # set of monitored body ids (for quick membership checks)
        self._monitored_ids = set(self._id_to_name.keys())

        # buffer stores tuples (time, SampleSnapshot)
        self._buffer: List[Tuple[float, CollisionLogger.SampleSnapshot]] = []

        # last sample time - used to respect interval unless force=True
        # Note: this is also set in parent, but we keep it here for clarity
        self._last_sample_time: Optional[float] = None

    def get_logger_name(self) -> str:
        """Return the name of this logger."""
        return "CollisionLogger"

    # -----------------------------
    # sampling
    # -----------------------------
    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        if sim_time is None:
            sim_time = float(getattr(self.data, "time", 0.0))

        # respect sampling interval unless forced
        if (not force) and (self._last_sample_time is not None):
            if (sim_time - self._last_sample_time) < self.interval:
                return

        sample_snapshot = self._sample_once()
        self._buffer.append((float(sim_time), sample_snapshot))
        self._last_sample_time = float(sim_time)

    def get_buffer(self) -> List[Tuple[float, 'CollisionLogger.SampleSnapshot']]:
        return list(self._buffer)

    def reset(self) -> None:
        self._buffer.clear()
        self._last_sample_time = None

    # -----------------------------
    # internal math helpers
    # -----------------------------
    @staticmethod
    def _rotmat_to_rpy(mat: np.ndarray) -> Tuple[float, float, float]:
        """Convert rotation matrix to roll-pitch-yaw angles."""
        if mat.shape != (3, 3):
            raise ValueError(f"Expected 3x3 rotation matrix, got shape {mat.shape}")
        
        r00, r01, r02 = mat[0, 0], mat[0, 1], mat[0, 2]
        r10, r11, r12 = mat[1, 0], mat[1, 1], mat[1, 2]
        r20, r21, r22 = mat[2, 0], mat[2, 1], mat[2, 2]
        
        roll = math.atan2(r21, r22)
        pitch = math.atan2(-r20, math.hypot(r21, r22))
        yaw = math.atan2(r10, r00)
        return (float(roll), float(pitch), float(yaw))

    # -----------------------------
    # internal helpers
    # -----------------------------
    def _read_contact_force_torque(self, contact_index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (force3, torque3) for a contact index in world frame."""
        if contact_index < 0 or contact_index >= self.data.ncon:
            raise IndexError(f"Contact index {contact_index} out of range [0, {self.data.ncon})")
        
        buf = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(self.model, self.data, int(contact_index), buf)
        force = buf[:3].astype(np.float64)
        torque = buf[3:6].astype(np.float64)
        return force, torque

    def _read_contact_friction(self, contact_index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (normal_force3, friction_force3, normal_torque3, friction_torque3) for a contact.
        
        MuJoCo contact forces are 6D: [normal, tangent1, tangent2, torsion, roll1, roll2]
        We extract:
        - Normal force (along contact normal)
        - Friction force (tangent1, tangent2 components in world frame)
        - Normal torque (torsion component)
        - Friction torque (roll1, roll2 components)
        """
        if contact_index < 0 or contact_index >= self.data.ncon:
            raise IndexError(f"Contact index {contact_index} out of range [0, {self.data.ncon})")
        
        # Get 6D contact force in contact frame
        contact = self.data.contact[contact_index]
        c_arr = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(self.model, self.data, int(contact_index), c_arr)
        
        # c_arr components:
        # [0] = normal force magnitude
        # [1] = tangent force 1 (friction)
        # [2] = tangent force 2 (friction)
        # [3] = torsional torque
        # [4] = rolling torque 1
        # [5] = rolling torque 2
    
        # Get contact frame rotation matrix (contact normal is along Z-axis)
        contact_frame = np.array(contact.frame, dtype=np.float64).reshape(3, 3)
    
        # Transform forces from contact frame to world frame
        # Normal force (along contact normal - Z axis in contact frame)
        normal_force_contact = np.array([0, 0, c_arr[0]], dtype=np.float64)
        normal_force_world = contact_frame @ normal_force_contact
    
        # Friction forces (tangential - X and Y axes in contact frame)
        friction_force_contact = np.array([c_arr[1], c_arr[2], 0], dtype=np.float64)
        friction_force_world = contact_frame @ friction_force_contact
    
        # Normal torque (torsion around contact normal)
        normal_torque_contact = np.array([0, 0, c_arr[3]], dtype=np.float64)
        normal_torque_world = contact_frame @ normal_torque_contact
    
        # Friction torque (rolling resistance)
        friction_torque_contact = np.array([c_arr[4], c_arr[5], 0], dtype=np.float64)
        friction_torque_world = contact_frame @ friction_torque_contact
    
        return normal_force_world, friction_force_world, normal_torque_world, friction_torque_world

    def _record_world_contact(self,
                          collisions_world: List['CollisionLogger.ContactWorld'],
                          geom1: int, geom2: int,
                          body1_id: int, body2_id: int,
                          normal_force: np.ndarray, 
                          friction_force: np.ndarray,
                          normal_torque: np.ndarray,
                          friction_torque: np.ndarray) -> None:
        name1 = self._id_to_name.get(body1_id)
        name2 = self._id_to_name.get(body2_id)
        
        # Total force = normal + friction
        total_force = normal_force + friction_force
        total_torque = normal_torque + friction_torque
        
        collisions_world.append(
            CollisionLogger.ContactWorld(
                geom1=int(geom1),
                geom2=int(geom2),
                body1=(name1 if name1 is not None else str(body1_id)),
                body2=(name2 if name2 is not None else str(body2_id)),
                force=(float(total_force[0]), float(total_force[1]), float(total_force[2])),
                torque=(float(total_torque[0]), float(total_torque[1]), float(total_torque[2])),
                friction_force=(float(friction_force[0]), float(friction_force[1]), float(friction_force[2])),
                friction_torque=(float(friction_torque[0]), float(friction_torque[1]), float(friction_torque[2]))
            )
        )

    def _compute_local_contact_for_body(self, body_id: int,
                                        normal_force: np.ndarray,
                                        friction_force: np.ndarray,
                                        normal_torque: np.ndarray,
                                        friction_torque: np.ndarray) -> Tuple[
                                            Tuple[float, float, float], 
                                            Tuple[float, float, float],
                                            Tuple[float, float, float],
                                            Tuple[float, float, float]]:
        """Compute contact forces and torques in body's local frame."""
        if body_id < 0 or body_id >= self.model.nbody:
            raise IndexError(f"Body ID {body_id} out of range")
        
        xmat_flat = np.array(self.data.xmat[body_id], dtype=np.float64)
        xmat = xmat_flat.reshape(3, 3)
        
        # World to body frame = xmat.T
        total_force = normal_force + friction_force
        total_torque = normal_torque + friction_torque
        
        force_local = xmat.T @ total_force
        torque_local = xmat.T @ total_torque
        friction_force_local = xmat.T @ friction_force
        friction_torque_local = xmat.T @ friction_torque
        
        return (
            (float(force_local[0]), float(force_local[1]), float(force_local[2])),
            (float(torque_local[0]), float(torque_local[1]), float(torque_local[2])),
            (float(friction_force_local[0]), float(friction_force_local[1]), float(friction_force_local[2])),
            (float(friction_torque_local[0]), float(friction_torque_local[1]), float(friction_torque_local[2]))
        )

    def _accumulate_pair_and_body(self,
                                  pair_map: Dict[Tuple[str, str], Tuple[int, float]],
                                  body_vecs: Dict[str, np.ndarray],
                                  body1_id: int, body2_id: int,
                                  contact_force: np.ndarray) -> None:
        """Update pair statistics and per-body accumulated world force vectors."""
        name1 = self._id_to_name.get(body1_id)
        name2 = self._id_to_name.get(body2_id)

        # accumulate per-body if monitored
        if body1_id in self._monitored_ids and (name1 is not None):
            body_vecs[name1] += contact_force
        if body2_id in self._monitored_ids and (name2 is not None):
            body_vecs[name2] += contact_force

        # pair stats (if both monitored and requested)
        if (name1 is not None) and (name2 is not None) and (name1 != name2):
            pair = tuple(sorted((name1, name2)))
            if pair in pair_map:
                cnt, prev_force = pair_map[pair]
                pair_map[pair] = (cnt + 1, prev_force + float(np.linalg.norm(contact_force)))

    # -----------------------------
    # core sampling logic
    # -----------------------------
    def _sample_once(self) -> 'CollisionLogger.SampleSnapshot':
        pair_map: Dict[Tuple[str, str], Tuple[int, float]] = {pair: (0, 0.0) for pair in self.pairs}
        body_vecs: Dict[str, np.ndarray] = {name: np.zeros(3, dtype=np.float64) for name in self.body_names}
        total_contact_vec = np.zeros(3, dtype=np.float64)
        total_contacts = 0

        collisions_world: List['CollisionLogger.ContactWorld'] = []
        collisions_local: List['CollisionLogger.ContactLocal'] = []

        ncon = int(getattr(self.data, "ncon", 0))
        contact_array = getattr(self.data, "contact", None)
        
        if contact_array is None and ncon > 0:
            raise RuntimeError("Contact array is None but ncon > 0")
        
        for contact_index in range(ncon):
            contact = contact_array[contact_index]

            geom1 = int(getattr(contact, "geom1", -1))
            geom2 = int(getattr(contact, "geom2", -1))
            
            if geom1 < 0 or geom2 < 0:
                raise ValueError(f"Invalid geom IDs in contact {contact_index}: geom1={geom1}, geom2={geom2}")
            
            ngeom = getattr(self.model, "ngeom", 0)
            if geom1 >= ngeom or geom2 >= ngeom:
                raise ValueError(f"Geom ID out of range in contact {contact_index}: geom1={geom1}, geom2={geom2}, ngeom={ngeom}")

            body1_id = int(self.model.geom_bodyid[geom1])
            body2_id = int(self.model.geom_bodyid[geom2])

            # Read friction-separated forces (UPDATED)
            normal_force, friction_force, normal_torque, friction_torque = self._read_contact_friction(contact_index)
            total_force = normal_force + friction_force

            # Record world contact (UPDATED - pass all 4 force/torque components)
            self._record_world_contact(collisions_world, geom1, geom2, body1_id, body2_id,
                                      normal_force, friction_force, normal_torque, friction_torque)

            # Accumulate totals (use total force)
            total_contact_vec += total_force
            if np.any(total_force != 0.0):
                total_contacts += 1

            # Update pair and body accumulators (use total force)
            self._accumulate_pair_and_body(pair_map, body_vecs, body1_id, body2_id, total_force)

            # Per-contact local forces (UPDATED)
            for body_id, body_name in ((body1_id, self._id_to_name.get(body1_id)),
                                       (body2_id, self._id_to_name.get(body2_id))):
                if (body_id in self._monitored_ids) and (body_name is not None):
                    force_local, torque_local, friction_force_local, friction_torque_local = \
                        self._compute_local_contact_for_body(body_id, normal_force, friction_force,
                                                            normal_torque, friction_torque)
                    collisions_local.append(
                        CollisionLogger.ContactLocal(
                            body=body_name,
                            geom1=int(geom1),
                            geom2=int(geom2),
                            force_local=force_local,
                            torque_local=torque_local,
                            friction_force_local=friction_force_local,
                            friction_torque_local=friction_torque_local
                        )
                    )

        # prepare SampleSnapshot instance
        total_pair_force = sum(v for _, v in pair_map.values())
        total_contact_force_norm = float(np.linalg.norm(total_contact_vec))
        body_forces_norms: Dict[str, float] = {name: float(np.linalg.norm(vec)) for name, vec in body_vecs.items()}
        body_force_vecs: Dict[str, Tuple[float, float, float]] = {
            name: (float(vec[0]), float(vec[1]), float(vec[2])) for name, vec in body_vecs.items()
        }

        # capture monitored body world poses
        body_pos: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
        body_rotm: Dict[str, Tuple[float, ...]] = {}
        
        for name, bid in self._body_ids.items():
            if bid < 0 or bid >= self.model.nbody:
                raise ValueError(f"Body '{name}' has invalid ID {bid}")
            
            pos_tuple, rpy_tuple, rot_flat = self._read_body_world_pose(bid)
            body_pos[name] = {"pos": pos_tuple, "rpy": rpy_tuple}
            body_rotm[name] = rot_flat
 
        snapshot = CollisionLogger.SampleSnapshot(
            total_contact_force=total_contact_vec,  # Changed parameter name
            total_contacts=total_contacts,
            total_pair_force=total_pair_force,  # ADD THIS LINE
            body_pos=body_pos,
            body_rotm=body_rotm,
            body_forces=body_forces_norms,
            body_force_vecs=body_force_vecs,
            pair_map=pair_map,
            body_vecs=body_vecs,
            collisions_world=collisions_world,
            collisions_local=collisions_local
        )
 
        return snapshot

    def _name_for_bodyid(self, bodyid: int) -> Optional[str]:
        return self._id_to_name.get(bodyid)

    # -----------------------------
    # CSV writers
    # -----------------------------
    def flush_csv(self, filename: str = "collisions_log.csv", keep_buffer: bool = True) -> str:
        """
        Write collision summary CSV with columns:
        time, total_contacts, total_pair_force, total_contact_force_norm, body1, force1, body2, force2, ...
        """
        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded.")

        out_dir = os.path.join(self.folder, "Collisions")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, filename)

        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)

            # Build header row
            header = ["time", "total_contacts", "total_pair_force", "total_contact_force_norm"]
            for name in self.body_names:
                header.append(name)
            w.writerow(header)

            # Write data rows
            for sim_t, snapshot in self._buffer:
                total_cnt = snapshot.total_contacts
                total_pair_force = snapshot.total_pair_force
                
                # Calculate magnitude of the total_contact_force vector
                total_contact_force_norm = float(np.linalg.norm(snapshot.total_contact_force))
                
                # Start building the row
                row = [
                    f"{sim_t:.6f}", 
                    str(total_cnt), 
                    f"{total_pair_force:.12g}", 
                    f"{total_contact_force_norm:.12g}"
                ]
                
                # Add body force magnitudes
                for name in self.body_names:
                    force_val = snapshot.body_forces.get(name, 0.0)
                    row.append(f"{force_val:.12g}")
                
                w.writerow(row)

        if not keep_buffer:
            self.reset()

        return os.path.abspath(csv_path)

    def save_body_positions(self, folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        return self.save_body_poses_world(folder=folder, keep_buffer=keep_buffer)

    def save_body_poses_world(self, folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Body_data", "Pose_world")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files = {}
        writers = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["time", "x", "y", "z", "rx", "ry", "rz"])
            files[name] = f
            writers[name] = w

        for sim_t, snapshot in self._buffer:
            pos_map = snapshot.body_pos
            for name in self.body_names:
                if name not in pos_map:
                    raise KeyError(f"Body '{name}' not found in snapshot position data")
                
                entry = pos_map[name]
                px, py, pz = entry["pos"]
                rx, ry, rz = entry["rpy"]
                writers[name].writerow([f"{sim_t:.6f}", f"{px:.12g}", f"{py:.12g}", f"{pz:.12g}",
                                        f"{rx:.12g}", f"{ry:.12g}", f"{rz:.12g}"])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_body_poses_local(self, folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        """Save per-body poses relative to parent body (local frame)."""
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Body_data", "Pose_local")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files = {}
        writers = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["time", "x", "y", "z", "rx", "ry", "rz"])
            files[name] = f
            writers[name] = w

        # resolve parent ids once
        parent_ids = {}
        parent_arr = getattr(self.model, "body_parentid", None)
        if parent_arr is None:
            raise RuntimeError("Model does not have body_parentid attribute")
        
        for name, bid in self._body_ids.items():
            if bid < 0 or bid >= self.model.nbody:
                raise ValueError(f"Body '{name}' has invalid ID {bid}")
            parent_ids[name] = int(parent_arr[bid])

        for sim_t, snapshot in self._buffer:
            pos_map = snapshot.body_pos
            rotm_map = snapshot.body_rotm
            
            for name in self.body_names:
                bid = self._body_ids[name]
                parent_bid = parent_ids[name]

                # child world pose from snapshot
                if name not in pos_map:
                    raise KeyError(f"Body '{name}' not found in snapshot position data")
                
                child_entry = pos_map[name]
                cpos = np.array(child_entry["pos"], dtype=np.float64)
                
                if name not in rotm_map:
                    raise KeyError(f"Body '{name}' not found in snapshot rotation data")
                
                cmat_flat = rotm_map[name]
                cmat = np.array(cmat_flat, dtype=np.float64).reshape(3, 3)

                # if no parent (root body), use world pose
                if parent_bid < 0:
                    rx, ry, rz = child_entry["rpy"]
                    writers[name].writerow([f"{sim_t:.6f}", f"{cpos[0]:.12g}", f"{cpos[1]:.12g}", f"{cpos[2]:.12g}",
                                            f"{rx:.12g}", f"{ry:.12g}", f"{rz:.12g}"])
                    continue

                # get parent pose
                parent_name = self._id_to_name.get(parent_bid)
                if parent_name is not None:
                    if parent_name not in pos_map or parent_name not in rotm_map:
                        raise KeyError(f"Parent body '{parent_name}' not found in snapshot data")
                    
                    parent_entry = pos_map[parent_name]
                    parent_rot_flat = rotm_map[parent_name]
                else:
                    # parent not monitored -> read from data
                    if parent_bid < 0 or parent_bid >= self.model.nbody:
                        raise ValueError(f"Parent body ID {parent_bid} out of range")
                    
                    ppos_arr = np.array(self.data.xpos[parent_bid], dtype=np.float64)[:3]
                    pmat_arr = np.array(self.data.xmat[parent_bid], dtype=np.float64).reshape(3, 3)
                    parent_rpy = self._rotmat_to_rpy(pmat_arr)
                    parent_entry = {"pos": (float(ppos_arr[0]), float(ppos_arr[1]), float(ppos_arr[2])),
                                    "rpy": (float(parent_rpy[0]), float(parent_rpy[1]), float(parent_rpy[2]))}
                    parent_rot_flat = tuple(float(x) for x in pmat_arr.flatten())

                ppos = np.array(parent_entry["pos"], dtype=np.float64)
                pmat = np.array(parent_rot_flat, dtype=np.float64).reshape(3, 3)

                # compute local pose
                local_pos = pmat.T @ (cpos - ppos)
                local_rot = pmat.T @ cmat
                rx, ry, rz = self._rotmat_to_rpy(local_rot)
                writers[name].writerow([f"{sim_t:.6f}", f"{local_pos[0]:.12g}", f"{local_pos[1]:.12g}", f"{local_pos[2]:.12g}",
                                        f"{rx:.12g}", f"{ry:.12g}", f"{rz:.12g}"])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_collisions_world(self, filename: str = "Collisions_world.csv", folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        """Write per-body world-frame collision CSVs."""
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Collisions", "Collisions_World")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}_collisions.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            # Updated header with friction columns
            w.writerow(["time", "fx", "fy", "fz", "tx", "ty", "tz", 
                       "friction_fx", "friction_fy", "friction_fz",
                       "friction_tx", "friction_ty", "friction_tz",
                       "geom1", "geom2", "body1", "body2"])
            files[name] = f
            writers[name] = w

        for sim_t, snapshot in self._buffer:
            for c in snapshot.collisions_world:
                for _, body_name in (("body1", c.body1), ("body2", c.body2)):
                    if body_name in writers:
                        fx, fy, fz = c.force
                        tx, ty, tz = c.torque
                        ffx, ffy, ffz = c.friction_force
                        ftx, fty, ftz = c.friction_torque
                        writers[body_name].writerow([
                            f"{sim_t:.6f}",
                            f"{fx:.12g}", f"{fy:.12g}", f"{fz:.12g}",
                            f"{tx:.12g}", f"{ty:.12g}", f"{tz:.12g}",
                            f"{ffx:.12g}", f"{ffy:.12g}", f"{ffz:.12g}",
                            f"{ftx:.12g}", f"{fty:.12g}", f"{ftz:.12g}",
                            c.geom1, c.geom2, c.body1, c.body2
                        ])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_collisions_local(self, filename: str = "Collisions_innate.csv", folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        """Write per-body local-frame collision CSVs."""
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Collisions", "Collisions_Innate")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}_collisions.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            # Updated header with friction columns
            w.writerow(["time", "fx_local", "fy_local", "fz_local", 
                       "tx_local", "ty_local", "tz_local",
                       "friction_fx_local", "friction_fy_local", "friction_fz_local",
                       "friction_tx_local", "friction_ty_local", "friction_tz_local",
                       "geom1", "geom2"])
            files[name] = f
            writers[name] = w

        for sim_t, snapshot in self._buffer:
            for lc in snapshot.collisions_local:
                if lc.body in writers:
                    bx, by, bz = lc.force_local
                    tx, ty, tz = lc.torque_local
                    ffx, ffy, ffz = lc.friction_force_local
                    ftx, fty, ftz = lc.friction_torque_local
                    writers[lc.body].writerow([
                        f"{sim_t:.6f}",
                        f"{bx:.12g}", f"{by:.12g}", f"{bz:.12g}",
                        f"{tx:.12g}", f"{ty:.12g}", f"{tz:.12g}",
                        f"{ffx:.12g}", f"{ffy:.12g}", f"{ffz:.12g}",
                        f"{ftx:.12g}", f"{fty:.12g}", f"{ftz:.12g}",
                        lc.geom1, lc.geom2
                    ])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_body_forces_world(self, folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        """Save per-body summed world force vectors."""
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Body_data", "Forces_world")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}_forces.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["time", "fx", "fy", "fz", "norm"])
            files[name] = f
            writers[name] = w

        for sim_t, snapshot in self._buffer:
            vec_map = snapshot.body_force_vecs
            for name in self.body_names:
                if name not in vec_map:
                    raise KeyError(f"Body '{name}' not found in force vector data")
                
                fx, fy, fz = vec_map[name]
                norm = float(math.hypot(fx, math.hypot(fy, fz)))
                writers[name].writerow([f"{sim_t:.6f}", f"{fx:.12g}", f"{fy:.12g}", f"{fz:.12g}", f"{norm:.12g}"])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_body_forces_local(self, folder: Optional[str] = None, keep_buffer: bool = True) -> str:
        """Save per-body summed force vectors in local frame."""
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Body_data", "Forces_local")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("CollisionLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}
        for name in self.body_names:
            path = os.path.join(out_dir, f"{name}_forces_local.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["time", "fx_local", "fy_local", "fz_local", "norm_local"])
            files[name] = f
            writers[name] = w

        for sim_t, snapshot in self._buffer:
            world_vec_map = snapshot.body_force_vecs
            rotm_map = snapshot.body_rotm
            
            for name in self.body_names:
                if name not in world_vec_map:
                    raise KeyError(f"Body '{name}' not found in force vector data")
                if name not in rotm_map:
                    raise KeyError(f"Body '{name}' not found in rotation matrix data")
                
                wx, wy, wz = world_vec_map[name]
                world_vec = np.array([wx, wy, wz], dtype=np.float64)

                rot_flat = rotm_map[name]
                mat = np.array(rot_flat, dtype=np.float64).reshape(3, 3)

                # world -> body (local) = mat.T @ world_vec
                local_vec = mat.T @ world_vec
                lx, ly, lz = float(local_vec[0]), float(local_vec[1]), float(local_vec[2])
                norm_local = float(math.hypot(lx, math.hypot(ly, lz)))

                writers[name].writerow([f"{sim_t:.6f}", f"{lx:.12g}", f"{ly:.12g}", f"{lz:.12g}", f"{norm_local:.12g}"])

        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        return os.path.abspath(out_dir)

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        if folder is None:
            folder = self.folder
        os.makedirs(folder, exist_ok=True)
        
        out = {}
        out["pairs_summary"] = self.flush_csv("collisions_log.csv", keep_buffer=True)
        out["body_world"] = self.save_body_poses_world(folder=folder, keep_buffer=True)
        out["body_forces"] = self.save_body_forces_world(folder=folder, keep_buffer=True)
        out["body_forces_local"] = self.save_body_forces_local(folder=folder, keep_buffer=True)
        out["body_local"] = self.save_body_poses_local(folder=folder, keep_buffer=True)
        out["collisions_world"] = self.save_collisions_world(folder=folder, keep_buffer=True)
        out["collisions_innate"] = self.save_collisions_local(folder=folder, keep_buffer=keep_buffer)
        
        if not keep_buffer:
            self.reset()
        return out

    def _read_body_world_pose(self, body_id: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, ...]]:
        """Read world pose for a single body id."""
        if body_id < 0 or body_id >= self.model.nbody:
            raise IndexError(f"Body ID {body_id} out of range [0, {self.model.nbody})")
        
        pos_arr = np.array(self.data.xpos[body_id], dtype=np.float64)[:3]
        mat = np.array(self.data.xmat[body_id], dtype=np.float64).reshape(3, 3)
        rpy = self._rotmat_to_rpy(mat)
        rot_flat = tuple(float(x) for x in mat.flatten())

        return ((float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2])), (rpy[0], rpy[1], rpy[2]), rot_flat)