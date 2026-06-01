import csv
import mujoco
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time
from typing import Optional, List, Tuple, Dict, Any
from scipy.spatial.transform import Rotation as R
from .BaseLogger import BaseLogger


class CERNFormatLogger(BaseLogger):
    """
    Logger that outputs data in the CERN ARM format.
    Adapted for the end effector with linear + rotary joints.
    Compatible with the existing CERN data analysis pipeline.
    
    Unit conversions:
    - Applies a single SCALE factor to length, velocity, acceleration, force, and torque
    - Default SCALE = 0.01 converts cm-based simulation to meters (SI units)
    - Rotary joint angles (radians) are never scaled
    
    Uses pandas DataFrame for efficient data management.
    """
    
    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 interval: float = 0.002,
                 folder: str = "Simulation_data",
                 filename: Optional[str] = None,
                 ee_body_name: str = "EE_group",
                 scale: float = 0.01,
                 simulation_timestamp: Optional[str] = None):
        """
        Initialize the CERN format logger with timestamped folder support.
        
        Args:
            model: MuJoCo model
            data: MuJoCo data
            interval: Sampling interval in seconds
            folder: Base folder path (default: "Simulation_data")
            filename: Output CSV filename (if None, uses simulation_timestamp.csv)
            ee_body_name: Name of end effector body
            scale: Conversion factor for length-based units (default: 0.01 for cm→m)
                  Applied to: position, velocity, acceleration, force, torque
                  Not applied to: angles (radians), angular velocities, angular accelerations
            simulation_timestamp: Shared timestamp for this simulation run
        """
        # Store scale factor
        self.scale = scale
        
        # Call parent constructor with logger subfolder
        super().__init__(
            model, 
            data, 
            interval, 
            folder,
            simulation_timestamp=simulation_timestamp,
            logger_subfolder="CERNFormatLog"
        )
        
        print("\n" + "="*60, flush=True)
        print("=== Initializing CERNFormatLogger ===", flush=True)
        print("="*60 + "\n", flush=True)
        print(f"Simulation timestamp: {self.simulation_timestamp}", flush=True)
        print(f"Output folder: {self.folder}", flush=True)
        print(f"Unit conversion scale: {self.scale}×", flush=True)
        print(f"  Applied to: length, velocity, acceleration, force, torque", flush=True)
        print(f"  Not applied to: angles (rad), angular vel/acc (rad/s, rad/s²)", flush=True)
        
        # Setup filename (use simulation timestamp if not provided)
        if filename is None:
            filename = f"{self.simulation_timestamp}.csv"
        self.filename = filename
        
        print(f"\nOutput file: {filename}", flush=True)
        
        # Get body ID
        try:
            self.ee_body_id = model.body(ee_body_name).id
            print(f"End effector body: {ee_body_name} (ID: {self.ee_body_id})", flush=True)
        except KeyError:
            raise ValueError(f"Body '{ee_body_name}' not found in model")
        
        # Joint type mapping
        self.joint_mapping = {}
        self.linear_joint_id = None
        self.rotary_joint_id = None
        
        # Actuator mapping
        self.actuator_mapping = {}
        self.linear_actuator_id = None
        self.rotary_actuator_id = None
        
        print(f"\n--- Discovering Joints ---", flush=True)
        try:
            linear_jnt = model.joint("EE_Linear_Joint")
            self.linear_joint_id = linear_jnt.id
            linear_type = model.jnt_type[self.linear_joint_id]
            self.joint_mapping[0] = {
                'id': self.linear_joint_id,
                'type': 'slide' if linear_type == 2 else 'unknown',
                'type_id': linear_type,
                'name': 'EE_Linear_Joint'
            }
            print(f"✓ Linear joint found: ID {self.linear_joint_id}", flush=True)
        except KeyError as e:
            print(f"⚠ Warning: Linear joint not found - {e}", flush=True)
        
        try:
            rotary_jnt = model.joint("EE_Rotary_Joint")
            self.rotary_joint_id = rotary_jnt.id
            rotary_type = model.jnt_type[self.rotary_joint_id]
            self.joint_mapping[5] = {
                'id': self.rotary_joint_id,
                'type': 'hinge' if rotary_type == 3 else 'unknown',
                'type_id': rotary_type,
                'name': 'EE_Rotary_Joint'
            }
            print(f"✓ Rotary joint found: ID {self.rotary_joint_id}", flush=True)
        except KeyError as e:
            print(f"⚠ Warning: Rotary joint not found - {e}", flush=True)
        
        print(f"\n--- Discovering Actuators ---", flush=True)
        try:
            linear_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "EE_Linear_Actuator")
            self.linear_actuator_id = linear_act_id
            self.actuator_mapping[0] = {
                'id': linear_act_id,
                'name': 'EE_Linear_Actuator',
                'joint_idx': 0
            }
            print(f"✓ Linear actuator found: ID {linear_act_id}", flush=True)
        except Exception as e:
            print(f"⚠ Warning: Linear actuator not found - {e}", flush=True)
        
        try:
            rotary_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "EE_Rotary_Actuator")
            self.rotary_actuator_id = rotary_act_id
            self.actuator_mapping[5] = {
                'id': rotary_act_id,
                'name': 'EE_Rotary_Actuator',
                'joint_idx': 5
            }
            print(f"✓ Rotary actuator found: ID {rotary_act_id}", flush=True)
        except Exception as e:
            print(f"⚠ Warning: Rotary actuator not found - {e}", flush=True)
        
        # Auto-discover sensors
        self._force_sensor_ids: List[int] = []
        self._torque_sensor_ids: List[int] = []
        
        print(f"\n--- Discovering Force/Torque Sensors ---", flush=True)
        print(f"Total sensors in model: {model.nsensor}", flush=True)
        
        sensor_type_names = {
            0: "touch", 1: "accelerometer", 2: "velocimeter", 3: "gyro",
            4: "force", 5: "torque", 6: "magnetometer", 7: "rangefinder",
            15: "actuatorfrc"
        }
        
        for i in range(model.nsensor):
            sensor_type = int(model.sensor_type[i])
            sensor_name = model.sensor(i).name or f"sensor_{i}"
            sensor_dim = int(model.sensor_dim[i])
            sensor_addr = int(model.sensor_adr[i])
            type_name = sensor_type_names.get(sensor_type, f"unknown({sensor_type})")
            
            print(f"  Sensor {i}: '{sensor_name}'", flush=True)
            print(f"    Type: {type_name} ({sensor_type})", flush=True)
            print(f"    Dimension: {sensor_dim}", flush=True)
            print(f"    Address: {sensor_addr}", flush=True)
            
            if sensor_type == 4:
                self._force_sensor_ids.append(i)
                print(f"    ✓✓✓ Added to FORCE sensors", flush=True)
            elif sensor_type == 5:
                self._torque_sensor_ids.append(i)
                print(f"    ✓✓✓ Added to TORQUE sensors", flush=True)
            elif sensor_type == 15:
                print(f"    → actuatorfrc detected", flush=True)
                if "force" in sensor_name.lower() or "linear" in sensor_name.lower():
                    self._force_sensor_ids.append(i)
                    print(f"    ✓✓✓ Added to FORCE sensors (actuatorfrc)", flush=True)
                elif "torque" in sensor_name.lower() or "rotary" in sensor_name.lower():
                    self._torque_sensor_ids.append(i)
                    print(f"    ✓✓✓ Added to TORQUE sensors (actuatorfrc)", flush=True)
                else:
                    print(f"    ⚠ actuatorfrc not categorized (name: {sensor_name})", flush=True)
        
        print(f"\n--- Sensor Discovery Complete ---", flush=True)
        print(f"Force sensors found: {len(self._force_sensor_ids)} → IDs: {self._force_sensor_ids}", flush=True)
        print(f"Torque sensors found: {len(self._torque_sensor_ids)} → IDs: {self._torque_sensor_ids}", flush=True)
        
        if len(self._force_sensor_ids) == 0 and len(self._torque_sensor_ids) == 0:
            print("\n⚠⚠⚠ WARNING: No force or torque sensors discovered!", flush=True)
            print("   Sensor columns will contain zero values.", flush=True)
        
        print("="*60 + "\n", flush=True)
        
        # Initialize DataFrame with columns
        self.columns = self._build_columns()
        self.df = pd.DataFrame(columns=self.columns)
        
        print(f"--- Joint Configuration Summary ---", flush=True)
        for idx, joint_info in self.joint_mapping.items():
            print(f"Joint {idx+1}: {joint_info['name']} (Type: {joint_info['type']}, ID: {joint_info['id']})", flush=True)
        print(f"\n--- Actuator Configuration Summary ---", flush=True)
        for idx, act_info in self.actuator_mapping.items():
            print(f"Actuator {idx+1}: {act_info['name']} (ID: {act_info['id']})", flush=True)
        print(f"="*60 + "\n", flush=True)

    def _build_columns(self) -> List[str]:
        """Build DataFrame column names."""
        columns = [
            "TimeMilliseconds",                 # control/trajectory time (CSV)
            "SimulationTimeMilliseconds",       # physics sim time (data.time * 1000)
            # Joint Positions (Linear: scaled, Rotary: rad)
            "Joint1Position", "Joint2Position", "Joint3Position", 
            "Joint4Position", "Joint5Position", "Joint6Position",
            # Joint Velocities (Linear: scaled, Rotary: rad/s)
            "Joint1Velocity", "Joint2Velocity", "Joint3Velocity",
            "Joint4Velocity", "Joint5Velocity", "Joint6Velocity",
            # Joint Accelerations (Linear: scaled, Rotary: rad/s²)
            "Joint1Acceleration", "Joint2Acceleration", "Joint3Acceleration",
            "Joint4Acceleration", "Joint5Acceleration", "Joint6Acceleration",
            # Joint Forces/Torques (scaled)
            "Joint1Torque", "Joint2Torque", "Joint3Torque",
            "Joint4Torque", "Joint5Torque", "Joint6Torque",
            # Control Signals (Linear: scaled, Rotary: rad)
            "Control1", "Control2", "Control3",
            "Control4", "Control5", "Control6",
            # End Effector Position (scaled)
            "PositionX", "PositionY", "PositionZ",
            # End Effector Orientation (rad)
            "OrientationX", "OrientationY", "OrientationZ",
            # End Effector Velocity (scaled)
            "VelocityX", "VelocityY", "VelocityZ",
            # End Effector Angular Velocity (rad/s)
            "AngularVelocityX", "AngularVelocityY", "AngularVelocityZ",
            # End Effector Acceleration (scaled)
            "AccelerationX", "AccelerationY", "AccelerationZ",
            # End Effector Angular Acceleration (rad/s²)
            "AngularAccelerationX", "AngularAccelerationY", "AngularAccelerationZ",
            # End Effector Force (scaled)
            "ForceX", "ForceY", "ForceZ",
            # End Effector Torque (scaled)
            "TorqueX", "TorqueY", "TorqueZ",
            # Sensor Force (scaled)
            "SensorForceX", "SensorForceY", "SensorForceZ",
            # Sensor Torque (scaled)
            "SensorTorqueX", "SensorTorqueY", "SensorTorqueZ",
            # Gravity Force (scaled)
            "GravityForceX", "GravityForceY", "GravityForceZ"
        ]
        return columns

    def _quat_to_euler(self, quat):
        """Convert quaternion to Euler angles."""
        quat_scipy = [quat[1], quat[2], quat[3], quat[0]]
        rotation = R.from_quat(quat_scipy)
        return rotation.as_euler('xyz', degrees=False)
    
    def _calculate_gravity_force_body_frame(self) -> np.ndarray:
        gravity_world = self.model.opt.gravity.copy()

        ee_mass = float(self.model.body_subtreemass[self.ee_body_id])
        if ee_mass == 0.0:
            return np.zeros(3)

        gravity_force_world = ee_mass * gravity_world
        ee_xmat = self.data.xmat[self.ee_body_id].reshape(3, 3)
        gravity_force_body = ee_xmat.T @ gravity_force_world

        return gravity_force_body * self.scale

    def _extract_state(self) -> Dict[str, Any]:
        """Extract current state with scale factor applied."""
        # Joint data (6 joints)
        joint_pos = np.zeros(6)
        joint_vel = np.zeros(6)
        joint_acc = np.zeros(6)
        joint_torque = np.zeros(6)
        
        for idx, joint_info in self.joint_mapping.items():
            joint_id = joint_info['id']
            if joint_id is not None:
                is_linear = (joint_info['type'] == 'slide')
                
                # Linear joints: apply scale, Rotary: keep as radians
                joint_pos[idx] = (self.data.qpos[joint_id] * self.scale 
                                 if is_linear else self.data.qpos[joint_id])
                joint_vel[idx] = (self.data.qvel[joint_id] * self.scale 
                                 if is_linear else self.data.qvel[joint_id])
                joint_acc[idx] = (self.data.qacc[joint_id] * self.scale 
                                 if is_linear else self.data.qacc[joint_id])
                
                # Force/Torque: apply scale
                if self.data.qfrc_actuator.size > joint_id:
                    joint_torque[idx] = self.data.qfrc_actuator[joint_id] * self.scale
        
        # Control signals (6 actuators)
        control = np.zeros(6)
        for idx, act_info in self.actuator_mapping.items():
            act_id = act_info['id']
            if act_id is not None and act_id < len(self.data.ctrl):
                ctrl_value = self.data.ctrl[act_id]
                control[idx] = ctrl_value 
        
        # End effector position (apply scale)
        ee_pos = self.data.xpos[self.ee_body_id].copy() * self.scale
        
        # End effector orientation (radians - no scale)
        ee_quat = self.data.xquat[self.ee_body_id].copy()
        ee_euler = self._quat_to_euler(ee_quat)
        
        # End effector velocities
        ee_vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, 
                                 mujoco.mjtObj.mjOBJ_BODY, 
                                 self.ee_body_id, ee_vel, 0)
        ee_linvel = ee_vel[:3] * self.scale  # Apply scale to linear velocity
        ee_angvel = ee_vel[3:]  # No scale for angular velocity
        
        # End effector accelerations - FIXED: use cvel (Cartesian velocity in world frame)
        # OR compute from objectVelocity changes
        ee_acc = np.zeros(6)
        mujoco.mj_objectAcceleration(self.model, self.data,
                                     mujoco.mjtObj.mjOBJ_BODY,
                                     self.ee_body_id, ee_acc, 0)
        ee_linacc = ee_acc[:3] * self.scale  # Apply scale to linear acceleration
        ee_angacc = ee_acc[3:]  # No scale for angular acceleration
        
        # Calculate gravity force in body frame
        gravity_force_body = self._calculate_gravity_force_body_frame()
        # make sure NaNs never propagate
        gravity_force_body = np.nan_to_num(gravity_force_body, nan=0.0)
        
        # Contact forces/torques (from simulation - apply scale)
        ee_force = np.zeros(3)
        ee_torque = np.zeros(3)
        
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1_body = self.model.geom_bodyid[contact.geom1]
            geom2_body = self.model.geom_bodyid[contact.geom2]
            
            if geom1_body == self.ee_body_id or geom2_body == self.ee_body_id:
                c_force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, c_force)
                ee_force += c_force[:3] * self.scale
                c_torque = c_force[3:6]
                if np.any(np.isnan(c_torque)):
                    c_torque = np.zeros(3)

                ee_torque += c_torque * self.scale

        
        # Sensor forces from force sensor (contact forces only)
        sensor_force_contact = np.zeros(3)
        for sensor_id in self._force_sensor_ids:
            sensor_addr = int(self.model.sensor_adr[sensor_id])
            sensor_dim = int(self.model.sensor_dim[sensor_id])
            
            for i in range(min(sensor_dim, 3)):
                value = self.data.sensordata[sensor_addr + i]
                if not np.isnan(value):
                    sensor_force_contact[i] += value * self.scale
        
        # Total sensor force = contact + gravity (like a real F/T sensor)
        sensor_force_total = sensor_force_contact + gravity_force_body
        
        # Sensor torques (from torque sensor)
        sensor_torque = np.zeros(3)
        for sensor_id in self._torque_sensor_ids:
            sensor_addr = int(self.model.sensor_adr[sensor_id])
            sensor_dim = int(self.model.sensor_dim[sensor_id])
            
            for i in range(min(sensor_dim, 3)):
                value = self.data.sensordata[sensor_addr + i]
                if not np.isnan(value):
                    sensor_torque[i] += value * self.scale
        
        return {
            'joint_positions': joint_pos,
            'joint_velocities': joint_vel,
            'joint_accelerations': joint_acc,
            'joint_torques': joint_torque,
            'control': control,
            'position': ee_pos,
            'orientation': ee_euler,
            'velocity': ee_linvel,
            'angular_velocity': ee_angvel,
            'acceleration': ee_linacc,
            'angular_acceleration': ee_angacc,
            'force': ee_force,
            'torque': ee_torque,
            'sensor_force': sensor_force_total,
            'sensor_torque': sensor_torque,
            'gravity_force': gravity_force_body,
        }
    
    def sample(self, sim_time: float = None, force: bool = False, control_time_ms: Optional[float] = None) -> None:
        """Sample the current state and append to DataFrame.

        Args:
            sim_time: Simulation time in seconds (if None, uses data.time)
            force: If True, sample regardless of interval
            control_time_ms: If provided, stored in TimeMilliseconds from trajectory CSV.
        """
        if sim_time is None:
            sim_time = self.data.time

        if not force:
            if self._last_sample_time is not None:
                if sim_time - self._last_sample_time < self.interval:
                    return

        self._last_sample_time = sim_time

        # Sample state data
        state = self._extract_state()

        # Time columns
        time_ms = control_time_ms 
        sim_time_ms = sim_time * 1000.0

        row_data = {
            'TimeMilliseconds': time_ms,                     # control/trajectory time
            'SimulationTimeMilliseconds': sim_time_ms        # physics sim time
        }

        # Add joint data
        for i, pos in enumerate(state['joint_positions']):
            row_data[f'Joint{i+1}Position'] = pos
        for i, vel in enumerate(state['joint_velocities']):
            row_data[f'Joint{i+1}Velocity'] = vel
        for i, acc in enumerate(state['joint_accelerations']):
            row_data[f'Joint{i+1}Acceleration'] = acc
        for i, torque in enumerate(state['joint_torques']):
            row_data[f'Joint{i+1}Torque'] = torque
        
        # Add control data
        for i, ctrl in enumerate(state['control']):
            row_data[f'Control{i+1}'] = ctrl
        
        # Add end effector data
        row_data['PositionX'], row_data['PositionY'], row_data['PositionZ'] = state['position']
        row_data['OrientationX'], row_data['OrientationY'], row_data['OrientationZ'] = state['orientation']
        row_data['VelocityX'], row_data['VelocityY'], row_data['VelocityZ'] = state['velocity']
        row_data['AngularVelocityX'], row_data['AngularVelocityY'], row_data['AngularVelocityZ'] = state['angular_velocity']
        row_data['AccelerationX'], row_data['AccelerationY'], row_data['AccelerationZ'] = state['acceleration']
        row_data['AngularAccelerationX'], row_data['AngularAccelerationY'], row_data['AngularAccelerationZ'] = state['angular_acceleration']
        row_data['ForceX'], row_data['ForceY'], row_data['ForceZ'] = state['force']
        row_data['TorqueX'], row_data['TorqueY'], row_data['TorqueZ'] = state['torque']
        row_data['SensorForceX'], row_data['SensorForceY'], row_data['SensorForceZ'] = state['sensor_force']
        row_data['SensorTorqueX'], row_data['SensorTorqueY'], row_data['SensorTorqueZ'] = state['sensor_torque']
        row_data['GravityForceX'], row_data['GravityForceY'], row_data['GravityForceZ'] = state['gravity_force']

        # Append to DataFrame
        self.df = pd.concat([self.df, pd.DataFrame([row_data])], ignore_index=True)
    
    def get_dataframe(self) -> pd.DataFrame:
        """Return a copy of the internal DataFrame."""
        return self.df.copy()
    
    def get_buffer(self) -> pd.DataFrame:
        """
        Return the internal DataFrame (required by BaseLogger abstract method).
        
        Returns:
        --------
        pd.DataFrame
            The current DataFrame containing all logged samples
        """
        return self.df
    
    def reset(self) -> None:
        """Clear the DataFrame and reset sampling time."""
        self.df = pd.DataFrame(columns=self.columns)
        self._last_sample_time = None
    
    def save_all(self, folder: Optional[str] = None, keep_buffer: bool = True) -> Dict[str, str]:
        """
        Save DataFrame to CSV file.
        
        Parameters:
        -----------
        folder : str, optional
            Output folder path (uses self.folder if None)
        keep_buffer : bool
            If True, keep DataFrame after saving (default: True)
        
        Returns:
        --------
        Dict[str, str]
            Dictionary with 'csv_file' key containing the saved file path
        """
        if self.df.empty:
            print("No data to save", flush=True)
            return {'csv_file': 'No data'}
        
        # Use provided folder or default
        output_dir = Path(folder) if folder else self.folder
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / self.filename
        
        # Save DataFrame to CSV
        self.df.to_csv(filepath, index=False)
        
        print(f"\n✓ CERN format data saved to: {filepath}", flush=True)
        print(f"  Scale factor: {self.scale}×", flush=True)
        print(f"  Samples: {len(self.df)}", flush=True)
        
        if len(self.df) > 0:
            last_row = self.df.iloc[-1]
            print(f"  Last sensor force: [{last_row['SensorForceX']:.4f}, {last_row['SensorForceY']:.4f}, {last_row['SensorForceZ']:.4f}]", flush=True)
            print(f"  Last gravity force: [{last_row['GravityForceX']:.4f}, {last_row['GravityForceY']:.4f}, {last_row['GravityForceZ']:.4f}]", flush=True)
            print(f"  Last control: [{last_row['Control1']:.4f}, {last_row['Control6']:.4f}]", flush=True)
        
        if not keep_buffer:
            self.reset()
        
        return {'csv_file': str(filepath)}
    
    def get_logger_name(self) -> str:
        return "CERNFormatLogger"
    
    def get_joint_info(self) -> Dict[int, Dict[str, Any]]:
        return self.joint_mapping.copy()
    
    def get_actuator_info(self) -> Dict[int, Dict[str, Any]]:
        return self.actuator_mapping.copy()
    
    def get_sensor_info(self) -> Dict[str, Dict[str, Any]]:
        return {
            'force_sensors': self._force_sensor_ids.copy(),
            'torque_sensors': self._torque_sensor_ids.copy(),
            'num_force_sensors': len(self._force_sensor_ids),
            'num_torque_sensors': len(self._torque_sensor_ids)
        }