import os
import csv
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import mujoco
from dataclasses import dataclass, field

# Unimplemented 
class SensorLogger:
    """
    Sensor logger that records MuJoCo sensor data over time.
    
    Records data from MuJoCo sensors including:
      - actuatorfrc (force/torque sensors on actuators)
      - force sensors
      - torque sensors
      - touch sensors
      - and any other sensor types defined in the model
    
    Saves one CSV file per sensor with columns: time, value(s)
    """

    @dataclass
    class SensorSnapshot:
        """Snapshot of all sensor readings at a single timestep."""
        sensor_data: Dict[str, List[float]] = field(default_factory=dict)

    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 sensor_list: Optional[List[str]] = None,
                 interval: float = 0.002,
                 folder: str = "csv"):
        """
        Initialize the SensorLogger.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            sensor_list: List of sensor names to monitor. If None, monitors all sensors.
            interval: Minimum time between samples (seconds)
            folder: Base folder for CSV output
        """
        self.model = model
        self.data = data
        self.interval = max(1e-9, float(interval))
        self.folder = folder
        os.makedirs(self.folder, exist_ok=True)

        # If no sensor list provided, monitor all sensors
        if sensor_list is None:
            self.sensor_names = []
            for i in range(self.model.nsensor):
                name = self.model.sensor(i).name
                if name:  # Only include named sensors
                    self.sensor_names.append(name)
        else:
            self.sensor_names = list(sensor_list)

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
            # Get sensor type (actuatorfrc, force, torque, etc.)
            self._sensor_types[name] = int(self.model.sensor_type[sensor_id])
            # Get sensor dimension (how many values it outputs)
            self._sensor_dims[name] = int(self.model.sensor_dim[sensor_id])
            # Get address in sensordata array
            self._sensor_addrs[name] = int(self.model.sensor_adr[sensor_id])

        # Buffer stores tuples (time, SensorSnapshot)
        self._buffer: List[Tuple[float, SensorLogger.SensorSnapshot]] = []
        self._last_sample_time: Optional[float] = None

        # Print summary
        sensor_type_names = {
            0: "touch", 1: "accelerometer", 2: "velocimeter", 3: "gyro",
            4: "force", 5: "torque", 6: "magnetometer", 7: "rangefinder",
            8: "jointpos", 9: "jointvel", 10: "tendonpos", 11: "tendonvel",
            12: "actuatorpos", 13: "actuatorvel", 14: "actuatorfrc",
            15: "ballquat", 16: "ballangvel", 17: "jointlimitpos", 18: "jointlimitvel",
            19: "jointlimitfrc", 20: "tendonlimitpos", 21: "tendonlimitvel",
            22: "tendonlimitfrc", 23: "framepos", 24: "framequat",
            25: "framelinvel", 26: "frameangvel", 27: "framelinacc",
            28: "frameangacc", 29: "subtreecom", 30: "subtreelinvel",
            31: "subtreeangmom", 32: "user"
        }
        
        print(f"SensorLogger initialized:")
        print(f"  Monitoring {len(self.sensor_names)} sensors:")
        for name in self.sensor_names:
            sensor_type = self._sensor_types[name]
            sensor_dim = self._sensor_dims[name]
            type_name = sensor_type_names.get(sensor_type, f"unknown({sensor_type})")
            print(f"    {name}: type={type_name}, dim={sensor_dim}")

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

    def _sample_once(self) -> 'SensorLogger.SensorSnapshot':
        """Sample sensor states once."""
        sensor_data: Dict[str, List[float]] = {}

        # Sample all sensors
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

        return SensorLogger.SensorSnapshot(sensor_data=sensor_data)

    def get_buffer(self) -> List[Tuple[float, 'SensorLogger.SensorSnapshot']]:
        """Return a copy of the internal buffer."""
        return list(self._buffer)

    def reset(self) -> None:
        """Clear the buffer and reset sampling time."""
        self._buffer.clear()
        self._last_sample_time = None

    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """
        Save all sensor data as individual CSV files.
        
        Args:
            folder: Output folder. If None, uses self.folder
            keep_buffer: If False, clears buffer after saving
            
        Returns:
            Dictionary with path to saved directory
        """
        if folder is None:
            folder = self.folder
        out_dir = os.path.join(folder, "Sensor_data")
        os.makedirs(out_dir, exist_ok=True)

        if not self._buffer:
            raise RuntimeError("SensorLogger: no samples recorded")

        files: Dict[str, Any] = {}
        writers: Dict[str, Any] = {}

        # Open files for each sensor
        for name in self.sensor_names:
            path = os.path.join(out_dir, f"{name}.csv")
            f = open(path, "w", newline="")
            w = csv.writer(f)
            
            # Create header based on sensor dimension
            sensor_dim = self._sensor_dims[name]
            if sensor_dim == 1:
                header = ["time", "value"]
            else:
                header = ["time"] + [f"value_{i}" for i in range(sensor_dim)]
            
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

        if not keep_buffer:
            self.reset()
        
        return {"sensors": os.path.abspath(out_dir)}