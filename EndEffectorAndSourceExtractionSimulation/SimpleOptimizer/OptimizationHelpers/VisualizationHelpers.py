import mujoco
import matplotlib.pyplot as plt

def initialize_viewer(model, data):
    """
    Initialize and configure a MuJoCo viewer in passive mode.
    
    Args:
        model: MjModel instance
        data: MjData instance
        
    Returns:
        viewer: Configured mujoco.viewer instance
    """
    viewer = mujoco.viewer.launch_passive(model, data)
    
    # Configure visualization options
    model.vis.scale.contactwidth = 0.005
    model.vis.scale.contactheight = 0.01
    model.vis.scale.forcewidth = 0.01
    model.vis.scale.constraint = 0.01
    
    # Set camera pose
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0, 0, 0.5]
    viewer.cam.distance = 2.0
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -20
    
    print("  Viewer launched (passive mode)")
    
    return viewer


def initialize_live_plots(model, friction_value):
    """
    Initialize matplotlib figure for live plotting during simulation.
    
    Args:
        model: MjModel instance
        friction_value: Current friction value being tested
        
    Returns:
        fig: matplotlib figure
        axes: list of matplotlib axes
        sensors_available: bool indicating if sensors exist
        sensor_force_id: force sensor ID (or None)
        sensor_torque_id: torque sensor ID (or None)
    """
    plt.ion()
    fig, axes = plt.subplots(4, 1, figsize=(10, 10))
    fig.suptitle(f'Live Simulation: Friction={friction_value:.6f}')
    
    # Check if sensors are available
    try:
        sensor_force_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_group_force')
        sensor_torque_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_group_torque')
        sensors_available = True
    except:
        sensor_force_id = None
        sensor_torque_id = None
        sensors_available = False
    
    return fig, axes, sensors_available, sensor_force_id, sensor_torque_id