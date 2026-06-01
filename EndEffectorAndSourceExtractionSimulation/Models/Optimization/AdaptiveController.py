import sys
import numpy as np
import mujoco
from pathlib import Path
from typing import Dict
from collections import deque

sys.path.append(str(Path(__file__).parent.parent.parent))

class AdaptiveController:
    """Adaptive PD controller with trajectory-based gain scheduling."""
    
    def __init__(self,
                 model: mujoco.MjModel,
                 data: mujoco.MjData,
                 kp_rot_max: float = 50.0,
                 kd_rot_max: float = 2.0,
                 kp_lin_max: float = 2000.0,
                 kd_lin_max: float = 50.0,
                 rot_error_threshold: float = 0.02,
                 lin_error_threshold: float = 0.002,
                 error_window_size: int = 50):
        """
        Initialize adaptive controller.
        
        Parameters:
        -----------
        model : mujoco.MjModel
            MuJoCo model
        data : mujoco.MjData
            MuJoCo data
        kp_rot_max : float
            Maximum rotary proportional gain
        kd_rot_max : float
            Maximum rotary derivative gain
        kp_lin_max : float
            Maximum linear proportional gain
        kd_lin_max : float
            Maximum linear derivative gain
        rot_error_threshold : float
            Rotation error threshold for gain tapering (radians)
        lin_error_threshold : float
            Linear error threshold for gain tapering (meters)
        error_window_size : int
            Window size for RMS error computation
        """
        self.model = model
        self.data = data
        self.kp_rot_max = kp_rot_max
        self.kd_rot_max = kd_rot_max
        self.kp_lin_max = kp_lin_max
        self.kd_lin_max = kd_lin_max
        self.rot_error_threshold = rot_error_threshold
        self.lin_error_threshold = lin_error_threshold
        self.error_window_size = error_window_size
        
        # Error buffers for trajectory-level error computation
        self.rot_error_buffer = deque(maxlen=error_window_size)
        self.lin_error_buffer = deque(maxlen=error_window_size)
        
        # Gain history tracking
        self.gain_history = {
            'rot_kp': [],
            'rot_kd': [],
            'lin_kp': [],
            'lin_kd': [],
            'rot_gain_mult': [],
            'lin_gain_mult': []
        }
        
        # Get actuator and joint IDs
        from Models.Optimization.OptimizationHelpers import get_force_actuator_ids, get_joint_addresses
        self.rot_force_act_id, self.lin_force_act_id = get_force_actuator_ids(model)
        self.rot_qpos_adr, self.lin_qpos_adr, self.rot_dof_adr, self.lin_dof_adr = get_joint_addresses(model)
    
    def compute_adaptive_gains(self) -> tuple:
        """
        Compute adaptive gains based on trajectory RMS error.
        
        Returns:
        --------
        tuple
            (kp_rot, kd_rot, kp_lin, kd_lin)
        """
        # Compute RMS errors over window
        # *** CHANGED: Use available data instead of waiting for full window ***
        if len(self.rot_error_buffer) > 0:
            rot_rms_error = np.sqrt(np.mean(np.array(self.rot_error_buffer)**2))
        else:
            rot_rms_error = self.rot_error_threshold * 2.0  # Force full gains initially
        
        if len(self.lin_error_buffer) > 0:
            lin_rms_error = np.sqrt(np.mean(np.array(self.lin_error_buffer)**2))
        else:
            lin_rms_error = self.lin_error_threshold * 2.0  # Force full gains initially
        
        # Compute gain multipliers (linear taper)
        if rot_rms_error < self.rot_error_threshold:
            gain_mult_rot = max(0.1, rot_rms_error / self.rot_error_threshold)  # *** Add minimum 10% gain ***
        else:
            gain_mult_rot = 1.0
        
        if lin_rms_error < self.lin_error_threshold:
            gain_mult_lin = max(0.1, lin_rms_error / self.lin_error_threshold)  # *** Add minimum 10% gain ***
        else:
            gain_mult_lin = 1.0
        
        # Apply multipliers
        kp_rot = self.kp_rot_max * gain_mult_rot
        kd_rot = self.kd_rot_max * gain_mult_rot
        kp_lin = self.kp_lin_max * gain_mult_lin
        kd_lin = self.kd_lin_max * gain_mult_lin
        
        # Record gains
        self.gain_history['rot_kp'].append(kp_rot)
        self.gain_history['rot_kd'].append(kd_rot)
        self.gain_history['lin_kp'].append(kp_lin)
        self.gain_history['lin_kd'].append(kd_lin)
        self.gain_history['rot_gain_mult'].append(gain_mult_rot)
        self.gain_history['lin_gain_mult'].append(gain_mult_lin)
        
        return kp_rot, kd_rot, kp_lin, kd_lin
    
    def update(self, data: mujoco.MjData, ref_joint6: float, ref_position_z: float, 
               ref_torque: float = 0.0, ref_force: float = 0.0):
        # ── Send raw feedforward forces — negate torque for MuJoCo sign convention ──

        data.ctrl[self.rot_force_act_id] = ref_torque
        data.ctrl[self.lin_force_act_id] =  ref_force

    def get_gain_data(self) -> Dict:
        """
        Get recorded gain history.
        
        Returns:
        --------
        Dict
            Dictionary with gain history arrays
        """
        return {
            'rotation_gains': {
                'kp': np.array(self.gain_history['rot_kp']),
                'ki': np.zeros(len(self.gain_history['rot_kp'])),
                'kd': np.array(self.gain_history['rot_kd'])
            },
            'position_gains': {
                'kp': np.array(self.gain_history['lin_kp']),
                'ki': np.zeros(len(self.gain_history['lin_kp'])),
                'kd': np.array(self.gain_history['lin_kd'])
            },
            'rotation_enabled': np.array(self.gain_history['rot_gain_mult']) > 0.1,
            'position_enabled': np.array(self.gain_history['lin_gain_mult']) > 0.1
        }