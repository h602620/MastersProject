import csv
import numpy as np
import mujoco
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
from Models.Loggers.BaseLogger import BaseLogger


@dataclass
class TrajectoryPoint:
    """Single point in trajectory with time and control values."""
    time_csv: float                      # Time value from CSV (in original CSV units)
    time_sim_s: float                    # Time converted to simulation seconds
    control_values: Dict[str, float]     # Dictionary of actuator_name -> control value


class CERNTrajectoryPlanner:
    """
    General trajectory planner that reads DataFrame columns and applies control signals to actuators.
    
    Features:
    - Configurable actuator mappings (actuator_name -> DataFrame column)
    - No internal scaling or preprocessing (apply all transformations to DataFrame before passing)
    - Supports position, velocity, and force control (depends on actuator type in XML)
    - Logger integration
    - Fixed number of simulation steps based on trajectory duration
    """
    
    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 trajectory_df: 'pd.DataFrame',
                 actuator_column_mapping: Dict[str, str],
                 time_scale: float = 0.001,
                 realtime: bool = True,
                 loggers: Optional[List[BaseLogger]] = None,
                 time_column: str = 'TimeSeconds'):
        """
        Initialize the trajectory planner.
        
        Parameters:
        -----------
        model : mujoco.MjModel
            MuJoCo model
        data : mujoco.MjData
            MuJoCo data
        trajectory_df : pd.DataFrame
            DataFrame with trajectory data (all scaling/preprocessing already applied)
        actuator_column_mapping : Dict[str, str]
            Maps actuator names to DataFrame columns. Example:
            {
                'EE_Rotary_Actuator': 'Control6',      # Position control (radians)
                'EE_Linear_Actuator': 'Control1'       # Position/force control
            }
        time_scale : float
            Multiplier to convert CSV time to seconds (default: 0.001)
        realtime : bool
            If True, synchronize simulation to real-world time (default: True)
        loggers : Optional[List[BaseLogger]]
            List of logger instances to sample during step() calls
        time_column : str
            Name of the time column in DataFrame (default: 'TimeSeconds')
        """
        self.model = model
        self.data = data
        self.trajectory_df = trajectory_df
        self.time_scale = time_scale
        self.realtime = realtime
        self.time_column = time_column
        self.actuator_column_mapping = actuator_column_mapping

        # Store loggers
        self.loggers: List[BaseLogger] = []
        if loggers:
            self.add_loggers(loggers)

        # Trajectory state
        self.current_index = 0
        self.current_step = 0
        self.is_complete = False
        self.start_time = 0.0
        self.real_start_time = None

        # Get trajectory start time offset
        if len(trajectory_df) > 0:
            self.trajectory_time_offset = float(trajectory_df[self.time_column].iloc[0])
        else:
            self.trajectory_time_offset = 0.0
        
        print(f"\n=== CERNTrajectoryPlanner Initialization ===")
        print(f"Time scale factor: {self.time_scale}× (CSV → Seconds)")
        print(f"Trajectory time offset: {self.trajectory_time_offset:.3f} (CSV units)")
        print(f"Real-time mode: {'ENABLED' if realtime else 'DISABLED'}")
        print(f"Time column: {self.time_column}")
        print(f"MuJoCo timestep: {model.opt.timestep:.6f} seconds")
        
        # Validate and get actuator IDs
        self.actuator_ids = {}
        
        print(f"\n=== Actuator Mapping ===")
        for actuator_name, column_name in actuator_column_mapping.items():
            try:
                actuator_id = model.actuator(actuator_name).id
                self.actuator_ids[actuator_name] = actuator_id
                actuator_type = model.actuator_dyntype[actuator_id]
                type_names = {0: 'none', 1: 'integrator', 2: 'filter', 3: 'muscle', 4: 'user'}
                type_str = type_names.get(actuator_type, f'unknown({actuator_type})')
                
                print(f"✓ Actuator '{actuator_name}' (ID: {actuator_id}, Type: {type_str}) ← Column '{column_name}'")
            except KeyError:
                raise ValueError(f"Actuator '{actuator_name}' not found in model")
        
        # Load trajectory
        self.trajectory = self._load_trajectory()
        
        # Calculate total steps based on trajectory duration and timestep
        self.trajectory_duration = self.trajectory[-1].time_sim_s
        self.total_steps = int(self.trajectory_duration / model.opt.timestep)
        
        print(f"\n✓ Loaded {len(self.trajectory)} trajectory points")
        print(f"  Duration (CSV): {self.trajectory[-1].time_csv:.3f}")
        print(f"  Duration (Sim): {self.trajectory_duration:.3f} seconds")
        print(f"  Total simulation steps: {self.total_steps}")
        
        # Print control value statistics
        self._print_control_statistics()
        print("=" * 50 + "\n")
    
    def _load_trajectory(self) -> List[TrajectoryPoint]:
        """Load trajectory from DataFrame with time scaling."""
        # Check required columns
        required_columns = [self.time_column] + list(self.actuator_column_mapping.values())
        missing_columns = [col for col in required_columns if col not in self.trajectory_df.columns]
        if missing_columns:
            raise ValueError(f"DataFrame missing required columns: {missing_columns}")

        trajectory = []
        
        for _, row in self.trajectory_df.iterrows():
            try:
                # Parse time
                time_csv = float(row[self.time_column])
                normalized_time_csv = time_csv - self.trajectory_time_offset
                time_sim_s = normalized_time_csv * self.time_scale
                
                # Parse control values for each actuator
                control_values = {}
                for actuator_name, column_name in self.actuator_column_mapping.items():
                    control_values[actuator_name] = float(row[column_name])
                
                point = TrajectoryPoint(
                    time_csv=normalized_time_csv,
                    time_sim_s=time_sim_s,
                    control_values=control_values
                )
                trajectory.append(point)
                
            except (ValueError, KeyError) as e:
                print(f"Warning: Skipping invalid row: {e}")
                continue

        if len(trajectory) == 0:
            raise ValueError("No valid trajectory points loaded from DataFrame")
        
        return trajectory
    
    def _print_control_statistics(self) -> None:
        """Print statistics for each control signal."""
        print(f"\n=== Control Signal Statistics ===")
        
        for actuator_name, column_name in self.actuator_column_mapping.items():
            values = [p.control_values[actuator_name] for p in self.trajectory]
            
            print(f"\n{actuator_name} (Column: {column_name}):")
            print(f"  Min: {min(values):.6f}")
            print(f"  Max: {max(values):.6f}")
            print(f"  Mean: {np.mean(values):.6f}")
            print(f"  Std Dev: {np.std(values):.6f}")
            print(f"  Range: {max(values) - min(values):.6f}")
            
            # Warn if no variation
            if max(values) - min(values) < 0.001:
                print(f"  ⚠️ WARNING: '{column_name}' has no significant variation!")
    
    def reset(self) -> None:
        """Reset trajectory execution to beginning."""
        self.current_index = 0
        self.current_step = 0
        self.is_complete = False
        self.start_time = self.data.time
        self.real_start_time = None
        print(f"✓ Trajectory reset at sim time {self.start_time:.3f}s")
    
    def add_logger(self, logger: BaseLogger) -> None:
        """Add a logger to be sampled during trajectory execution."""
        if not isinstance(logger, BaseLogger):
            raise TypeError(f"Logger must inherit from BaseLogger, got {type(logger)}")
        self.loggers.append(logger)

    def add_loggers(self, loggers: List[BaseLogger]) -> None:
        """Add multiple loggers at once."""
        for logger in loggers:
            self.add_logger(logger)

    def step(self, realtime: Optional[bool] = None) -> bool:
        """
        Execute one step of the trajectory using interpolation.
        The simulation will run for exactly total_steps based on trajectory duration.
        
        Returns:
        --------
        bool
            True if step was executed, False if trajectory is complete
        """
        if self.is_complete:
            return False

        use_realtime = realtime if realtime is not None else self.realtime
        
        # Initialize real start time on first step
        if self.real_start_time is None:
            self.real_start_time = time.time()

        # Check if we've completed all steps
        if self.current_step >= self.total_steps:
            self.is_complete = True
            actual_duration = time.time() - self.real_start_time if self.real_start_time else None
            print(f"✓ Trajectory complete after {self.current_step} steps")
            print(f"  Trajectory duration: {self.trajectory_duration:.3f}s")
            print(f"  Simulation time: {self.data.time:.3f}s")
          
            if actual_duration:
                speed_ratio = self.trajectory_duration / actual_duration
                print(f"  Real-time duration: {actual_duration:.3f}s")
                print(f"  Speed ratio: {speed_ratio:.2f}x real-time")
                if speed_ratio < 0.95:
                    print(f"  ⚠️ Simulation ran SLOWER than real-time")
                elif speed_ratio > 1.05:
                    print(f"  ⚠️ Simulation ran FASTER than real-time")
                else:
                    print(f"  ✓ Simulation matched real-time")
            return False
    
        # Calculate current simulation time based on step count
        elapsed_simulation_time = self.current_step * self.model.opt.timestep
    
        # Find two points to interpolate between
        next_idx = self.current_index
        while next_idx < len(self.trajectory) - 1:
            if self.trajectory[next_idx].time_sim_s >= elapsed_simulation_time:
                break
            next_idx += 1
    
        # Interpolate between current and next point
        prev_idx = max(0, next_idx - 1)
        self.current_index = next_idx
    
        p1 = self.trajectory[prev_idx]
        p2 = self.trajectory[next_idx]
    
        # Linear interpolation factor
        if p2.time_sim_s != p1.time_sim_s:
            alpha = (elapsed_simulation_time - p1.time_sim_s) / (p2.time_sim_s - p1.time_sim_s)
            alpha = np.clip(alpha, 0.0, 1.0)
        else:
            alpha = 0.0
    
        # Interpolate control values
        interpolated_values = {}
        for actuator_name in self.actuator_column_mapping.keys():
            v1 = p1.control_values[actuator_name]
            v2 = p2.control_values[actuator_name]
            interpolated_values[actuator_name] = v1 + alpha * (v2 - v1)
    
        # Apply interpolated control values
        self._apply_control(interpolated_values)
    
        # Sample loggers
        sim_time = float(getattr(self.data, "time", 0.0))
        # Interpolate CSV time as well for logging
        control_timestep_ms = p1.time_csv + alpha * (p2.time_csv - p1.time_csv)
    
        for logger in self.loggers:
            try:
                if getattr(logger, "get_logger_name", lambda: "")() == "CERNFormatLogger":
                    logger.sample(sim_time=sim_time, control_time_ms=(control_timestep_ms + self.trajectory_time_offset))
                else:
                    logger.sample(sim_time=sim_time)
            except TypeError:
                try:
                    logger.sample(sim_time)
                except Exception as e:
                    print(f"Error sampling {getattr(logger, 'get_logger_name', lambda: type(logger).__name__)()}: {e}")
            except Exception as e:
                print(f"Error sampling {logger.get_logger_name()}: {e}")

        # Real-time synchronization
        if use_realtime and self.real_start_time is not None:
            real_elapsed = time.time() - self.real_start_time
            if elapsed_simulation_time > real_elapsed:
                time_diff = elapsed_simulation_time - real_elapsed
                time.sleep(time_diff)

        # Increment step counter
        self.current_step += 1

        return True

    def _apply_control(self, control_values: Dict[str, float]) -> None:
        """
        Apply control values directly to actuators.
        
        Parameters:
        -----------
        control_values : Dict[str, float]
            Dictionary mapping actuator names to control values
        """
        for actuator_name, value in control_values.items():
            actuator_id = self.actuator_ids[actuator_name]
            self.data.ctrl[actuator_id] = value

    def save_logger_data(self) -> None:
        """Save data from all attached loggers."""
        print("\n=== Saving data from all loggers ===")
        for logger in self.loggers:
            try:
                buffer_len = len(logger.get_buffer())
                print(f"\n{logger.get_logger_name()}: {buffer_len} samples recorded")

                if buffer_len > 0:
                    out = logger.save_all(folder=None, keep_buffer=False)
                    print(f"  Saved: {out}")
                else:
                    print(f"  No samples to save")
            except Exception as e:
                print(f"  Error saving {logger.get_logger_name()}: {e}")
                import traceback
                traceback.print_exc()
    
    def get_progress(self) -> float:
        """
        Get trajectory execution progress.
        
        Returns:
        --------
        float
            Progress from 0.0 (start) to 1.0 (complete)
        """
        if self.total_steps == 0:
            return 1.0
        return self.current_step / self.total_steps
    
    def get_current_setpoint(self) -> Optional[Dict[str, float]]:
        """
        Get current trajectory setpoint (interpolated).

        Returns:
        --------
        Optional[Dict[str, float]]
            Dictionary of actuator_name -> control_value, or None if complete
        """
        if self.is_complete or self.current_step >= self.total_steps:
            return None

        elapsed_simulation_time = self.current_step * self.model.opt.timestep
        
        # Find interpolation points
        next_idx = 0
        while next_idx < len(self.trajectory) - 1:
            if self.trajectory[next_idx].time_sim_s >= elapsed_simulation_time:
                break
            next_idx += 1
        
        prev_idx = max(0, next_idx - 1)
        p1 = self.trajectory[prev_idx]
        p2 = self.trajectory[next_idx]
        
        if p2.time_sim_s != p1.time_sim_s:
            alpha = (elapsed_simulation_time - p1.time_sim_s) / (p2.time_sim_s - p1.time_sim_s)
            alpha = np.clip(alpha, 0.0, 1.0)
        else:
            alpha = 0.0
        
        interpolated = {}
        for actuator_name in self.actuator_column_mapping.keys():
            v1 = p1.control_values[actuator_name]
            v2 = p2.control_values[actuator_name]
            interpolated[actuator_name] = v1 + alpha * (v2 - v1)
        
        return interpolated
    
    def get_trajectory_info(self) -> Dict[str, any]:
        """Get information about the loaded trajectory."""
        if len(self.trajectory) == 0:
            return {}
        
        info = {
            'num_points': len(self.trajectory),
            'duration_csv': self.trajectory[-1].time_csv,
            'duration_sim_s': self.trajectory_duration,
            'total_steps': self.total_steps,
            'timestep': self.model.opt.timestep,
            'time_scale': self.time_scale,
            'realtime_enabled': self.realtime,
            'actuators': {}
        }
        
        # Add statistics for each actuator
        for actuator_name in self.actuator_column_mapping.keys():
            values = [p.control_values[actuator_name] for p in self.trajectory]
            info['actuators'][actuator_name] = {
                'min': min(values),
                'max': max(values),
                'mean': np.mean(values),
                'std': np.std(values),
                'column': self.actuator_column_mapping[actuator_name]
            }
        
        return info

    def get_elapsed_real_time(self) -> float:
        """
        Get elapsed real-world time since trajectory started.
        
        Returns:
        --------
        float
            Elapsed real time in seconds, or 0.0 if not started
        """
        if self.real_start_time is None:
            return 0.0
        return time.time() - self.real_start_time
    
    def get_speed_ratio(self) -> float:
        """
        Get current speed ratio (simulation time / real time).
        
        Returns:
        --------
        float
            Speed ratio (>1.0 = faster than real-time, <1.0 = slower), or 0.0 if not started
        """
        elapsed_real = self.get_elapsed_real_time()
        if elapsed_real == 0.0:
            return 0.0
        elapsed_sim = self.current_step * self.model.opt.timestep
        return elapsed_sim / elapsed_real

