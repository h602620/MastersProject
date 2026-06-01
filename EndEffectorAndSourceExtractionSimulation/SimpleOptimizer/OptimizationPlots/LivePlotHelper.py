import numpy as np
import matplotlib.pyplot as plt

def update_live_plots(axes,
                      time_history,
                      joint6_error_history,
                      position_z_error_history,
                      sensor_force_history,
                      sensor_torque_history):
    """
    Update the 4-panel live plot axes with the latest histories.
    Expects axes to be an array-like of 4 matplotlib axes.
    """
    # Joint6 error
    axes[0].clear()
    axes[0].plot(time_history, joint6_error_history, 'b-')
    axes[0].set_ylabel('Joint6 Error (rad)')
    if len(joint6_error_history) > 0:
        axes[0].set_title(
            f"Max Error: {np.max(np.abs(joint6_error_history)):.6f} rad "
            f"({np.max(np.abs(joint6_error_history))*180/np.pi:.2f}°)"
        )
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[0].grid(True)

    # Position Z error
    axes[1].clear()
    axes[1].plot(time_history, position_z_error_history, 'r-')
    axes[1].set_ylabel('Position Y Error (m)')
    if len(position_z_error_history) > 0:
        axes[1].set_title(f"Max Error: {np.max(np.abs(position_z_error_history))*1000:.3f} mm")
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1].grid(True)

    # Force sensor
    axes[2].clear()
    axes[2].plot(time_history, sensor_force_history, 'g-', label='Force Y (sensor)')
    axes[2].set_ylabel('Force Y (N)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title('EE_group Force Sensor (Y-axis)')
    axes[2].legend(loc='best')
    axes[2].grid(True)

    # Torque sensor
    axes[3].clear()
    axes[3].plot(time_history, sensor_torque_history, 'm-', label='Torque Y (sensor)')
    axes[3].set_ylabel('Torque Y (Nm)')
    axes[3].set_xlabel('Time (s)')
    axes[3].set_title('EE_group Torque Sensor (Y-axis)')
    axes[3].legend(loc='best')
    axes[3].grid(True)

    plt.pause(0.001)