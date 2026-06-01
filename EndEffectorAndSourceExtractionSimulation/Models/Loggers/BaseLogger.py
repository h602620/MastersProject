from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import mujoco
from pathlib import Path
from datetime import datetime


class BaseLogger(ABC):
    """Base class for all MuJoCo loggers with timestamped folder support."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        interval: float,
        folder: str = "SimulationData",
        simulation_timestamp: Optional[str] = None,
        logger_subfolder: Optional[str] = None
    ):
        """
        Initialize base logger with hierarchical folder structure.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            interval: Sampling interval in seconds
            folder: Base folder path (default: "SimulationData")
            simulation_timestamp: Shared timestamp for this simulation run (YYYY-MM-DD_HH-MM-SS)
            logger_subfolder: Subfolder name for this specific logger (e.g., "CERNFormatLog")
        """
        self.model = model
        self.data = data
        self.interval = interval
        
        # Create folder structure: SimulationData/timestamp/logger_subfolder
        base_path = Path(folder)
        
        if simulation_timestamp is None:
            # Generate timestamp if not provided (fallback)
            simulation_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        self.simulation_timestamp = simulation_timestamp
        
        # Build hierarchical path
        if logger_subfolder:
            self.folder = base_path / simulation_timestamp / logger_subfolder
        else:
            self.folder = base_path / simulation_timestamp
        
        self.folder.mkdir(parents=True, exist_ok=True)
        
        self._last_sample_time: Optional[float] = None

    @abstractmethod
    def sample(self, sim_time: Optional[float] = None, force: bool = False) -> None:
        """Sample data at current timestep."""
        pass

    @abstractmethod
    def get_buffer(self) -> Any:
        """Return logged data buffer."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear buffer and reset logger state."""
        pass

    @abstractmethod
    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """Save all logged data to files."""
        pass

    @abstractmethod
    def get_logger_name(self) -> str:
        """Return the name of this logger."""
        pass