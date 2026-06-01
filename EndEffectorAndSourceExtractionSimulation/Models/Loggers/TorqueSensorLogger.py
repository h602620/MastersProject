import os
import csv
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import mujoco
from dataclasses import dataclass, field
from Models.Loggers.BaseLogger import BaseLogger


class TorqueSensorLogger(BaseLogger):
    """
    Torque/Force sensor logger that records MuJoCo force and torque sensor data over time.
    
    Only monitors sensors of type:
      - actuatorfrc (force/torque sensors on actuators)
      - force sensors
      - torque sensors
    
    Saves one CSV file per sensor with columns: time, value(s)
    """

    @dataclass
    class SensorSnapshot:
        """Snapshot of all sensor readings at a single timestep."""
        sensor_data: Dict[str, List[float]] = field(default_factory=dict)

    # Sensor types we care about (force/torque related)
    # Note: Type IDs from mujoco.mjtSensor enum
    FORCE_TORQUE_SENSOR_TYPES = {
        4: "force",
        5: "torque",
        15: "actuatorfrc"  # Corrected from 14 to 15
    }

    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 sensor_list: Optional[List[str]] = None,
                 interval: float = 0.002,
                 folder: str = "csv"):
        super().__init__(model, data, interval, folder)
        
        # Debug: print all sensors in the model (can be removed later)
        print(f"\nDebug: Total sensors in model: {self.model.nsensor}")
        for i in range(self.model.nsensor):
            sensor_name = self.model.sensor(i).name
            sensor_type = int(self.model.sensor_type[i])
            sensor_dim = int(self.model.sensor_dim[i])
            print(f"  Sensor {i}: name='{sensor_name}', type={sensor_type}, dim={sensor_dim}")
        
        # If no sensor list provided, auto-discover force/torque sensors
        if sensor_list is None:
            self.sensor_names = []
            for i in range(self.model.nsensor):
                sensor_type = int(self.model.sensor_type[i])
                # Only include force/torque related sensors
                if sensor_type in self.FORCE_TORQUE_SENSOR_TYPES:
                    name = self.model.sensor(i).name
                    if name:  # Only include named sensors
                        self.sensor_names.append(name)
                        print(f"  → Found force/torque sensor: {name} (type={self.FORCE_TORQUE_SENSOR_TYPES[sensor_type]})")
                else:
                    name = self.model.sensor(i).name
                    if name:  # Only print warning for named sensors
                        print(f"  → Skipping sensor '{name}': type={sensor_type} not in {list(self.FORCE_TORQUE_SENSOR_TYPES.keys())}")
        else:
            # Validate that requested sensors are force/torque types
            self.sensor_names = []
            for name in sensor_list:
                sensor_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name))
                if sensor_id < 0:
                    raise ValueError(f"Sensor '{name}' not found in model")
                
                sensor_type = int(self.model.sensor_type[sensor_id])
                if sensor_type not in self.FORCE_TORQUE_SENSOR_TYPES:
                    type_name = self.FORCE_TORQUE_SENSOR_TYPES.get(sensor_type, f"type_{sensor_type}")
                    print(f"Warning: Sensor '{name}' is type {sensor_type} ({type_name}), not a force/torque sensor. Skipping.")
                    continue
                
                self.sensor_names.append(name)

        if not self.sensor_names:
            print("Warning: No force/torque sensors found in model")

        # Resolve sensor ids, types, and dimensions
        self._sensor_ids: Dict[str, int] = {}
        self._sensor_types: Dict[str, int] = {}
        self._sensor_dims: Dict[str, int] = {}
        self._sensor_addrs: Dict[str, int] = {}
        
        for name in self.sensor_names:
            sensor_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name))
            if sensor_id < 0:
                raise ValueError(f"Sensor '{name}' not found in model")
            
            self._sensor_ids[name] = sensor_id
            self._sensor_types[name] = int(self.model.sensor_type[sensor_id])
            self._sensor_dims[name] = int(self.model.sensor_dim[sensor_id])
            self._sensor_addrs[name] = int(self.model.sensor_adr[sensor_id])

        # Buffer stores tuples (time, SensorSnapshot)
        self._buffer: List[Tuple[float, TorqueSensorLogger.SensorSnapshot]] = []
        self._last_sample_time: Optional[float] = None

        # Print summary
        print(f"\nTorqueSensorLogger initialized:")
        print(f"  Monitoring {len(self.sensor_names)} force/torque sensors:")
        for name in self.sensor_names:
            sensor_type = self._sensor_types[name]
            sensor_dim = self._sensor_dims[name]
            type_name = self.FORCE_TORQUE_SENSOR_TYPES[sensor_type]
            print(f"    {name}: type={type_name}, dim={sensor_dim}")

    def get_logger_name(self) -> str:
        """Return the name of this logger."""
        return "TorqueSensorLogger"

    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        """
        Sample the current sensor states.
        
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

    def _sample_once(self) -> 'TorqueSensorLogger.SensorSnapshot':
        """Sample sensor states once."""
        sensor_data: Dict[str, List[float]] = {}

        # Sample all force/torque sensors
        for name in self.sensor_names:
            sensor_addr = self._sensor_addrs[name]
            sensor_dim = self._sensor_dims[name]

            # Read sensor values from sensordata array
            if sensor_addr + sensor_dim > len(self.data.sensordata):
                raise IndexError(f"Sensor '{name}' address range [{sensor_addr}:{sensor_addr + sensor_dim}] "
                               f"exceeds sensordata array length {len(self.data.sensordata)}")
            
            values = []
            for i in range(sensor_dim):
                values.append(float(self.data.sensordata[sensor_addr + i]))
            
            sensor_data[name] = values

        return TorqueSensorLogger.SensorSnapshot(sensor_data=sensor_data)

    def get_buffer(self) -> List[Tuple[float, 'TorqueSensorLogger.SensorSnapshot']]:
        """Return a copy of the internal buffer."""
        return list(self._buffer)

    def reset(self) -> None:
        """Clear the buffer and reset sampling time."""
        self._buffer.clear()
        self._last_sample_time = None

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """
        Save all force/torque sensor data as individual CSV files.
        
        Args:
            folder: Output folder. If None, uses self.folder
            keep_buffer: If False, clears buffer after saving
            
        Returns:
            Dictionary with path to saved directory
        """
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Torque_Sensor_data")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("TorqueSensorLogger: no samples recorded")

        if not self.sensor_names:
            print("Warning: No force/torque sensors to save")
            return {"torque_sensors": os.path.abspath(out_dir)}

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}

        # Open files for each sensor
        for name in self.sensor_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            
            # Create header based on sensor dimension and type
            sensor_dim = self._sensor_dims[name]
            sensor_type = self._sensor_types[name]
            type_name = self.FORCE_TORQUE_SENSOR_TYPES[sensor_type]
            
            if sensor_dim == 1:
                # Single value (e.g., actuatorfrc)
                header = ["time", type_name]
            elif sensor_dim == 3:
                # 3D force or torque
                if type_name == "force":
                    header = ["time", "fx", "fy", "fz"]
                elif type_name == "torque":
                    header = ["time", "tx", "ty", "tz"]
                else:
                    header = ["time"] + [f"{type_name}_{i}" for i in range(sensor_dim)]
            else:
                # Generic multi-dimensional
                header = ["time"] + [f"{type_name}_{i}" for i in range(sensor_dim)]
            
            w.writerow(header)
            files[name] = f
            writers[name] = w

        # Write data
        for sim_t, snapshot in self._buffer:
            for name in self.sensor_names:
                if name not in snapshot.sensor_data:
                    raise KeyError(f"Sensor '{name}' not found in snapshot data")
                
                values = snapshot.sensor_data[name]
                row = [f"{sim_t:.6f}"] + [f"{v:.12g}" for v in values]
                writers[name].writerow(row)

        # Close all files
        for f in files.values():
            f.close()

        print(f"Saved {len(self.sensor_names)} sensor files to {out_dir}")

        if not keep_buffer:
            self.reset()
        
        return {"torque_sensors": os.path.abspath(out_dir)}