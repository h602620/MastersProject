import os
import csv
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import mujoco
from dataclasses import dataclass, field
from Models.Loggers.BaseLogger import BaseLogger


class JointLogger(BaseLogger):
    """
    Joint logger that records joint states over time.
    
    Records per-sample:
      - joint positions (qpos)
      - joint velocities (qvel)
      - joint constraint forces/torques (qfrc_constraint)
      - joint type (revolute, prismatic, etc.)
    
    Saves one CSV file per joint with columns: time, position, velocity, force
    Also creates a joint_info.csv with joint metadata (name, type, unit)
    
    Note: Uses qfrc_constraint to capture actual joint reaction forces.
    """

    @dataclass
    class JointSnapshot:
        """Snapshot of all joint states at a single timestep."""
        joint_positions: Dict[str, float] = field(default_factory=dict)
        joint_velocities: Dict[str, float] = field(default_factory=dict)
        joint_forces: Dict[str, float] = field(default_factory=dict)

    # MuJoCo joint type enumeration
    JOINT_TYPES = {
        0: "free",
        1: "ball",
        2: "slide",      # prismatic
        3: "hinge",      # revolute
    }

    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 joint_list: Optional[List[str]] = None,
                 interval: float = 0.002,
                 folder: str = "csv"):
        """
        Initialize JointLogger.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            joint_list: List of joint names to monitor. If None, monitors all joints.
            interval: Sampling interval in seconds
            folder: Output folder for CSV files
        """
        super().__init__(model, data, interval, folder)
        
        # If no joint list provided, monitor all joints
        if joint_list is None:
            self.joint_names = []
            for i in range(self.model.njnt):
                name = self.model.joint(i).name
                if name:  # Only include named joints
                    self.joint_names.append(name)
        else:
            self.joint_names = list(joint_list)

        # Resolve joint ids and validate
        self._joint_ids: Dict[str, int] = {}
        self._joint_types: Dict[str, str] = {}
        self._joint_type_ids: Dict[str, int] = {}
        self._joint_qpos_addr: Dict[str, int] = {}
        self._joint_qvel_addr: Dict[str, int] = {}
        
        for name in self.joint_names:
            joint_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
            if joint_id < 0:
                raise ValueError(f"Joint '{name}' not found in model")
            
            self._joint_ids[name] = joint_id
            
            # Get joint type
            joint_type_id = int(self.model.jnt_type[joint_id])
            self._joint_type_ids[name] = joint_type_id
            self._joint_types[name] = self.JOINT_TYPES.get(joint_type_id, f"unknown({joint_type_id})")
            
            # Get the address in qpos and qvel arrays
            self._joint_qpos_addr[name] = int(self.model.jnt_qposadr[joint_id])
            self._joint_qvel_addr[name] = int(self.model.jnt_dofadr[joint_id])

        # Buffer stores tuples (time, JointSnapshot)
        self._buffer: List[Tuple[float, JointLogger.JointSnapshot]] = []
        self._last_sample_time: Optional[float] = None

        print(f"JointLogger initialized (using qfrc_constraint):")
        print(f"  Monitoring {len(self.joint_names)} joints:")
        for name in self.joint_names:
            joint_type = self._joint_types[name]
            unit = "rad" if joint_type in ["hinge", "ball"] else "m" if joint_type == "slide" else "mixed"
            print(f"    {name}: type={joint_type}, unit={unit}")

    def get_logger_name(self) -> str:
        """Return the name of this logger."""
        return "JointLogger"
    
    def get_joint_type(self, joint_name: str) -> str:
        """
        Get the type of a joint.
        
        Args:
            joint_name: Name of the joint
            
        Returns:
            Joint type as string (e.g., 'hinge', 'slide', 'free', 'ball')
        """
        if joint_name not in self._joint_types:
            raise ValueError(f"Joint '{joint_name}' not found in monitored joints")
        return self._joint_types[joint_name]
    
    def get_joint_unit(self, joint_name: str) -> Tuple[str, str, str]:
        """
        Get the units for position, velocity, and force for a joint.
        
        Args:
            joint_name: Name of the joint
            
        Returns:
            Tuple of (position_unit, velocity_unit, force_unit)
        """
        joint_type = self.get_joint_type(joint_name)
        
        if joint_type == "hinge":  # revolute
            return ("rad", "rad/s", "Nm")
        elif joint_type == "slide":  # prismatic
            return ("m", "m/s", "N")
        elif joint_type == "ball":  # ball joint
            return ("quat", "rad/s", "Nm")
        elif joint_type == "free":  # free joint
            return ("mixed", "mixed", "mixed")
        else:
            return ("unknown", "unknown", "unknown")

    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        """
        Sample the current joint states.
        
        Args:
            sim_time: Simulation time. If None, uses data.time
            force: If True, ignore the sampling interval
        """
        if sim_time is None:
            sim_time = float(getattr(self.data, "time", 0.0))

        # Respect sampling interval unless forced
        if (not force) and (self._last_sample_time is not None):
            if (sim_time - self._last_sample_time) < self.interval:
                return

        snapshot = self._sample_once()
        self._buffer.append((float(sim_time), snapshot))
        self._last_sample_time = float(sim_time)

    def _sample_once(self) -> 'JointLogger.JointSnapshot':
        """Sample joint states once."""
        joint_positions: Dict[str, float] = {}
        joint_velocities: Dict[str, float] = {}
        joint_forces: Dict[str, float] = {}

        # Sample joint positions, velocities, and constraint forces
        for name in self.joint_names:
            qpos_addr = self._joint_qpos_addr[name]
            qvel_addr = self._joint_qvel_addr[name]

            # Position
            if qpos_addr < len(self.data.qpos):
                joint_positions[name] = float(self.data.qpos[qpos_addr])
            else:
                raise IndexError(f"Joint '{name}' qpos address {qpos_addr} out of range")

            # Velocity
            if qvel_addr < len(self.data.qvel):
                joint_velocities[name] = float(self.data.qvel[qvel_addr])
            else:
                raise IndexError(f"Joint '{name}' qvel address {qvel_addr} out of range")

            # Constraint Force/Torque
            if qvel_addr < len(self.data.qfrc_constraint):
                joint_forces[name] = float(self.data.qfrc_constraint[qvel_addr])
            else:
                raise IndexError(f"Joint '{name}' qfrc_constraint address {qvel_addr} out of range")

        return JointLogger.JointSnapshot(
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            joint_forces=joint_forces
        )

    def get_buffer(self) -> List[Tuple[float, 'JointLogger.JointSnapshot']]:
        """Return a copy of the internal buffer."""
        return list(self._buffer)

    def reset(self) -> None:
        """Clear the buffer and reset sampling time."""
        self._buffer.clear()
        self._last_sample_time = None

    def save_joint_info(self, folder: Optional[str] = None) -> str:
        """
        Save joint metadata (name, type, units) to a CSV file.
        
        Args:
            folder: Output folder. If None, uses self.folder
            
        Returns:
            Absolute path to the saved file
        """
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Joint_data")
        os.makedirs(out_dir, exist_ok=True)
        
        info_path = os.path.join(out_dir, "joint_info.csv")
        
        with open(info_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["joint_name", "joint_type", "position_unit", "velocity_unit", "force_unit"])
            
            for name in self.joint_names:
                joint_type = self._joint_types[name]
                pos_unit, vel_unit, force_unit = self.get_joint_unit(name)
                writer.writerow([name, joint_type, pos_unit, vel_unit, force_unit])
        
        return os.path.abspath(info_path)

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """
        Save all joint data as individual CSV files.
        
        Args:
            folder: Output folder. If None, uses self.folder
            keep_buffer: If False, clears buffer after saving
            
        Returns:
            Dictionary with paths to saved directory and info file
        """
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Joint_data")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("JointLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}

        # Open files for each joint
        for name in self.joint_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            
            # Get units for header comment
            pos_unit, vel_unit, force_unit = self.get_joint_unit(name)
            joint_type = self._joint_types[name]
            
            # Write header with type and units
            w.writerow([f"# Joint: {name}, Type: {joint_type}"])
            w.writerow([f"# Units: position={pos_unit}, velocity={vel_unit}, force={force_unit}"])
            w.writerow([f"# Force source: qfrc_constraint (joint reaction forces)"])
            w.writerow(["time", "position", "velocity", "force"])
            
            files[name] = f
            writers[name] = w

        # Write data
        for sim_t, snapshot in self._buffer:
            for name in self.joint_names:
                pos = snapshot.joint_positions.get(name, 0.0)
                vel = snapshot.joint_velocities.get(name, 0.0)
                force = snapshot.joint_forces.get(name, 0.0)
                writers[name].writerow([
                    f"{sim_t:.6f}",
                    f"{pos:.12g}",
                    f"{vel:.12g}",
                    f"{force:.12g}"
                ])

        # Close all files
        for f in files.values():
            f.close()

        # Save joint info metadata
        info_path = self.save_joint_info(folder=folder)

        if not keep_buffer:
            self.reset()
        
        return {
            "joints": os.path.abspath(out_dir),
            "joint_info": info_path
        }