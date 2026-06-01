import os
import csv
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import mujoco
from dataclasses import dataclass, field


class ActuatorLogger:
    """
    Actuator logger that records actuator control signals over time.
    
    Records per-sample:
      - actuator control signals (ctrl)
      - actuator forces (actuator_force if available)
    
    Saves one CSV file per actuator with columns: time, control, force
    """

    @dataclass
    class ActuatorSnapshot:
        """Snapshot of all actuator states at a single timestep."""
        actuator_controls: Dict[str, float] = field(default_factory=dict)
        actuator_forces: Dict[str, float] = field(default_factory=dict)

    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 actuator_list: Optional[List[str]] = None,
                 interval: float = 0.002,
                 folder: str = "csv"):
        """
        Initialize the ActuatorLogger.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            actuator_list: List of actuator names to monitor. If None, monitors all actuators.
            interval: Minimum time between samples (seconds)
            folder: Base folder for CSV output
        """
        self.model = model
        self.data = data
        self.interval = max(1e-9, float(interval))
        self.folder = folder
        os.makedirs(self.folder, exist_ok=True)

        # If no actuator list provided, monitor all actuators
        if actuator_list is None:
            self.actuator_names = []
            for i in range(self.model.nu):
                name = self.model.actuator(i).name
                if name:  # Only include named actuators
                    self.actuator_names.append(name)
        else:
            self.actuator_names = list(actuator_list)

        # Resolve actuator ids and validate
        self._actuator_ids: Dict[str, int] = {}
        
        for name in self.actuator_names:
            actuator_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
            if actuator_id < 0:
                raise ValueError(f"Actuator '{name}' not found in model")
            
            self._actuator_ids[name] = actuator_id

        # Buffer stores tuples (time, ActuatorSnapshot)
        self._buffer: List[Tuple[float, ActuatorLogger.ActuatorSnapshot]] = []
        self._last_sample_time: Optional[float] = None

        print(f"ActuatorLogger initialized:")
        print(f"  Monitoring {len(self.actuator_names)} actuators: {self.actuator_names}")

    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        """
        Sample the current actuator states.
        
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

    def _sample_once(self) -> 'ActuatorLogger.ActuatorSnapshot':
        """Sample actuator states once."""
        actuator_controls: Dict[str, float] = {}
        actuator_forces: Dict[str, float] = {}

        # Sample actuator controls and forces
        for name in self.actuator_names:
            actuator_id = self._actuator_ids[name]

            # Control signal
            if actuator_id < len(self.data.ctrl):
                actuator_controls[name] = float(self.data.ctrl[actuator_id])
            else:
                raise IndexError(f"Actuator '{name}' control address {actuator_id} out of range")

            # Actuator force (if available)
            if hasattr(self.data, 'actuator_force') and actuator_id < len(self.data.actuator_force):
                actuator_forces[name] = float(self.data.actuator_force[actuator_id])
            else:
                actuator_forces[name] = 0.0  # Not all MuJoCo versions have this

        return ActuatorLogger.ActuatorSnapshot(
            actuator_controls=actuator_controls,
            actuator_forces=actuator_forces
        )

    def get_buffer(self) -> List[Tuple[float, 'ActuatorLogger.ActuatorSnapshot']]:
        """Return a copy of the internal buffer."""
        return list(self._buffer)

    def reset(self) -> None:
        """Clear the buffer and reset sampling time."""
        self._buffer.clear()
        self._last_sample_time = None

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """
        Save all actuator data as individual CSV files.
        
        Args:
            folder: Output folder. If None, uses self.folder
            keep_buffer: If False, clears buffer after saving
            
        Returns:
            Dictionary with path to saved directory
        """
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Actuator_data")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("ActuatorLogger: no samples recorded")

        if not self.actuator_names:
            print("Warning: No actuators to save")
            return {"actuators": out_dir}

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}

        # Open files for each actuator
        for name in self.actuator_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            w.writerow(["time", "control", "force"])
            files[name] = f
            writers[name] = w

        # Write data
        for sim_t, snapshot in self._buffer:
            for name in self.actuator_names:
                ctrl = snapshot.actuator_controls.get(name, 0.0)
                force = snapshot.actuator_forces.get(name, 0.0)
                writers[name].writerow([
                    f"{sim_t:.6f}",
                    f"{ctrl:.12g}",
                    f"{force:.12g}"
                ])

        # Close all files
        for f in files.values():
            f.close()

        if not keep_buffer:
            self.reset()
        
        return {"actuators": os.path.abspath(out_dir)}