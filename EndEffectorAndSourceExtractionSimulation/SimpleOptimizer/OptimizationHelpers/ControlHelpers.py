import mujoco

def configure_force_control(model, enabled_actuators, disabled_actuators):
    """
    Configure the model for direct force control by disabling specified actuators
    and configuring enabled force actuators.

    Args:
        model: MjModel instance to configure
        enabled_actuators: List of tuples [(actuator_name, trajectory_column), ...]
                          e.g., [('EE_Rotary_Force_Actuator', 'Joint6Torque'), ...]
        disabled_actuators: List of actuator names to disable
                           e.g., ['EE_Linear_Actuator', 'EE_Rotary_Actuator']

    Returns:
        actuator_mapping: Dictionary mapping enabled actuator names to trajectory columns
    """
    # Build actuator mapping from enabled actuators list
    actuator_mapping = {actuator_name: column for actuator_name, column in enabled_actuators}

    # Disable specified actuators
    for act_name in disabled_actuators:
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        model.actuator_gainprm[act_id, 0] = 0
        model.actuator_biasprm[act_id, :] = 0

    # Configure direct force application (gain = 1.0) for enabled actuators
    for enabled_name, _ in enabled_actuators:
        enabled_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, enabled_name)
        model.actuator_gear[enabled_id, 0] = 1.0

    return actuator_mapping
