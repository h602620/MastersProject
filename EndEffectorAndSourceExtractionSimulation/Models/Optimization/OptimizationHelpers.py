import mujoco
import numpy as np
from typing import Optional, Dict, Tuple


def disable_position_control_actuators(model: mujoco.MjModel, 
                                       linear_actuator_name: str = 'EE_Linear_Actuator',
                                       rotary_actuator_name: str = 'EE_Rotary_Actuator') -> None:
    """
    Disable position control actuators by zeroing their gains and force ranges.
    
    This is typically used when switching from position control to force control mode,
    ensuring that position actuators don't interfere with force-based control.
    
    Parameters:
    -----------
    model : mujoco.MjModel
        MuJoCo model containing the actuators
    linear_actuator_name : str
        Name of the linear position actuator (default: 'EE_Linear_Actuator')
    rotary_actuator_name : str
        Name of the rotary position actuator (default: 'EE_Rotary_Actuator')
    """
    try:
        # Get actuator IDs
        pos_linear_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, linear_actuator_name)
        pos_rotary_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, rotary_actuator_name)
        
        # Disable linear actuator
        model.actuator_gainprm[pos_linear_id, :] = 0
        model.actuator_biasprm[pos_linear_id, :] = 0
        model.actuator_forcerange[pos_linear_id] = [0, 0]
        
        # Disable rotary actuator
        model.actuator_gainprm[pos_rotary_id, :] = 0
        model.actuator_biasprm[pos_rotary_id, :] = 0
        model.actuator_forcerange[pos_rotary_id] = [0, 0]
        
    except Exception as e:
        raise RuntimeError(f"Failed to disable position control actuators: {e}")


def get_joint_addresses(model: mujoco.MjModel,
                       rotary_joint_name: str = 'EE_Rotary_Joint',
                       linear_joint_name: str = 'EE_Linear_Joint') -> tuple:
    """
    Get qpos and qvel addresses for rotary and linear joints.
    
    Parameters:
    -----------
    model : mujoco.MjModel
        MuJoCo model containing the joints
    rotary_joint_name : str
        Name of the rotary joint (default: 'EE_Rotary_Joint')
    linear_joint_name : str
        Name of the linear joint (default: 'EE_Linear_Joint')
        
    Returns:
    --------
    tuple
        (rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr)
    """
    try:
        rotary_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, rotary_joint_name)
        linear_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, linear_joint_name)
        
        rot_qpos_adr = model.jnt_qposadr[rotary_joint_id]
        lin_qpos_adr = model.jnt_qposadr[linear_joint_id]
        rot_dof_adr = model.jnt_dofadr[rotary_joint_id]
        lin_dof_adr = model.jnt_dofadr[linear_joint_id]
        
        return rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr
        
    except Exception as e:
        raise RuntimeError(f"Failed to get joint addresses: {e}")


def get_force_actuator_ids(model: mujoco.MjModel,
                           rotary_actuator_name: str = 'EE_Rotary_Force_Actuator',
                           linear_actuator_name: str = 'EE_Linear_Force_Actuator') -> tuple:
    """
    Get actuator IDs for force control actuators.
    
    Parameters:
    -----------
    model : mujoco.MjModel
        MuJoCo model containing the actuators
    rotary_actuator_name : str
        Name of the rotary force actuator (default: 'EE_Rotary_Force_Actuator')
    linear_actuator_name : str
        Name of the linear force actuator (default: 'EE_Linear_Force_Actuator')
        
    Returns:
    --------
    tuple
        (rot_force_act_id, lin_force_act_id)
    """
    try:
        rot_force_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, rotary_actuator_name)
        lin_force_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, linear_actuator_name)
        
        return rot_force_act_id, lin_force_act_id
        
    except Exception as e:
        raise RuntimeError(f"Failed to get force actuator IDs: {e}")


def compute_cost_components(pos_errors: np.ndarray, 
                            rot_errors: np.ndarray) -> Dict[str, float]:
    """
    Calculate individual cost components from position and rotation error arrays.
    
    Parameters:
    -----------
    pos_errors : np.ndarray
        Array of position errors (meters)
    rot_errors : np.ndarray
        Array of rotation errors (radians)
        
    Returns:
    --------
    Dict[str, float]
        Dictionary with keys: 'pos_rmse', 'rot_rmse', 'pos_max', 'rot_max'
    """
    return {
        'pos_rmse': np.sqrt(np.mean(pos_errors**2)),
        'rot_rmse': np.sqrt(np.mean(rot_errors**2)),
        'pos_max': np.abs(pos_errors).max(),
        'rot_max': np.abs(rot_errors).max()
    }