import time
from pathlib import Path

from Models.Loggers.CollisionLogger import CollisionLogger
from Models.Loggers.JointLogger import JointLogger
from Models.Loggers.TorqueSensorLogger import TorqueSensorLogger
from Models.Loggers.CERNFormatLogger import CERNFormatLogger
from Models.Loggers.CameraLogger import CameraLogger
from Models.MujocoLoggingInitiator import MujocoLoggingInitiator
from Models.Plotters.OptimizationPlots import plot_live_simulation


# Get the directory where this executor script is located
EXECUTOR_DIR = Path(__file__).parent

# ============================================================
# CONTROL MODE CONFIGURATION
# ============================================================
USE_FORCE_CONTROL = True  # Set to True for force control, False for position control

# Names / substrings of the bodies you requested
targets = [
    "EE_Outer_Spring_Ring",
    "Source",
    "EE_Gripper",
    "CU_In",
    "CU_Spring_Ring",
    "CU_Out",
    "EE_Cylinderbased_Gripper",
]

# Create runner (use only custom.xml from the executor's directory)
xml_path = EXECUTOR_DIR / "my_scene.xml"
if not xml_path.exists():
    raise FileNotFoundError(
        f"Expected model file not found: {xml_path}. "
        f"Place my_scene.xml in the same folder as {__file__}."
    )

print("Using model xml:", xml_path)
print("\n=== Loading model ===")
runner = MujocoLoggingInitiator(str(xml_path), sim_dt=0.002, use_viewer=True)
print(f"Model loaded: {runner.model.nbody} bodies, {runner.model.nu} actuators")

# ============================================================
# CONFIGURE CONTROL MODE
# ============================================================
if USE_FORCE_CONTROL:
    print("\n=== Configuring FORCE control mode ===")
    # Disable position actuators by setting their gains to 0
    try:
        import mujoco
        pos_linear_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Actuator')
        pos_rotary_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Actuator')
        runner.model.actuator_gainprm[pos_linear_id, 0] = 0  # Set kp to 0
        runner.model.actuator_gainprm[pos_rotary_id, 0] = 0  # Set kp to 0
        runner.model.actuator_biasprm[pos_linear_id, :] = 0  # Disable bias
        runner.model.actuator_biasprm[pos_rotary_id, :] = 0  # Disable bias
        print("  - Disabled position actuators (EE_Linear_Actuator, EE_Rotary_Actuator)")
        print("  - Force actuators active (EE_Linear_Force_Actuator, EE_Rotary_Force_Actuator)")
    except Exception as e:
        print(f"  WARNING: Could not configure force control: {e}")
else:
    print("\n=== Configuring POSITION control mode ===")
    # Disable force actuators by setting their gear to 0
    try:
        import mujoco
        force_linear_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')
        force_rotary_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
        runner.model.actuator_gear[force_linear_id, 0] = 0  # Set gear to 0
        runner.model.actuator_gear[force_rotary_id, 0] = 0  # Set gear to 0
        print("  - Disabled force actuators (EE_Linear_Force_Actuator, EE_Rotary_Force_Actuator)")
        print("  - Position actuators active (EE_Linear_Actuator, EE_Rotary_Actuator)")
    except Exception as e:
        print(f"  WARNING: Could not configure position control: {e}")


def find_bodies_by_substrings(model, substrings):
    found = []
    for i in range(model.nbody):
        name = model.body(i).name
        for s in substrings:
            if s in name:  # substring match
                found.append(name)
                break
    return sorted(set(found))


body_list = find_bodies_by_substrings(runner.model, targets)
print("Bodies to log:", body_list)
if not body_list:
    raise RuntimeError(
        "No matching bodies found in model for targets: " + str(targets)
    )

# ---------------------------------------------------------------------
# Setup output directories relative to executor location
# ---------------------------------------------------------------------
csv_output_dir = str(EXECUTOR_DIR / "csv")
sensor_data_dir = str(EXECUTOR_DIR / "Sensor_Data")
camera_output_dir = str(EXECUTOR_DIR / "Camera_Data")

# ---------------------------------------------------------------------
# Setup loggers
# ---------------------------------------------------------------------
print("\n=== Setting up loggers ===")

# If you want the other loggers, uncomment these blocks.

collision_logger = CollisionLogger(
    runner.model,
    runner.data,
    body_list=body_list,
    interval=0.002,
    folder=csv_output_dir,
)
collision_logger.reset()

# joint_logger = JointLogger(
#     runner.model,
#     runner.data,
#     joint_list=None,
#     interval=0.002,
#     folder=csv_output_dir,
# )
# joint_logger.reset()

torque_logger = TorqueSensorLogger(
    runner.model,
    runner.data,
    sensor_list=None,
    interval=0.002,
    folder=csv_output_dir,
)
torque_logger.reset()

# cern_logger = CERNFormatLogger(
#     runner.model,
#     runner.data,
#     interval=0.002,        # Same as sim_dt for consistent sampling
#     folder=sensor_data_dir,
#     ee_body_name="EE_group"  # Change if your end effector body has different name
# )
# cern_logger.reset()

# Option 1: Match video duration to simulation time (recommended for analysis)
camera_logger = CameraLogger(
    runner.model,
    runner.data,
    camera_names=None,      # None = record all cameras
    interval=0.04,          # 25 FPS capture rate
    folder=camera_output_dir,
    width=1920,
    height=1080,
    save_format="mp4",
    use_sim_time=False,      # Video duration matches simulation time
    target_fps=None         # Auto-calculate FPS from timestamps
)


camera_logger.reset()

# Add all loggers to runner
runner.add_loggers(
    [
        #collision_logger,
        # joint_logger,
        torque_logger,
        # cern_logger,
        #camera_logger,
    ]
)

# ---------------------------------------------------------------------
# Run simulation
# ---------------------------------------------------------------------
print("\n=== Starting simulation ===")

# Setup live plotting
fig, axes = None, None

# Data storage
time_history = []
linear_pos_history = []
rotary_pos_history = []
sensor_force_history = []
sensor_torque_history = []

# Get joint and sensor IDs
try:
    linear_joint_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Actuator')
    rotary_joint_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Actuator')
    joints_available = True
except:
    linear_joint_id = -1
    rotary_joint_id = -1
    joints_available = False
    print("Warning: Joint actuators not found")

try:
    sensor_force_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_Force_Sensor')
    sensor_torque_id = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_SENSOR, 'EE_Torque_Sensor')
    sensors_available = True
except:
    sensor_force_id = -1
    sensor_torque_id = -1
    sensors_available = False
    print("Warning: Force/Torque sensors not found")

# Update counter for plotting
plot_update_counter = 0
plot_update_interval = 50  # Update plots every N steps

try:
    if runner.use_viewer:
        runner.start()
        print("\nViewer running. Close viewer to stop.")
        
        while runner.running:
            # Collect data
            if joints_available or sensors_available:
                time_history.append(runner.data.time)
                
                if joints_available:
                    linear_pos_history.append(runner.data.qpos[linear_joint_id])
                    rotary_pos_history.append(runner.data.qpos[rotary_joint_id])
                else:
                    linear_pos_history.append(0.0)
                    rotary_pos_history.append(0.0)
                
                if sensors_available:
                    force_data = runner.data.sensordata[sensor_force_id*3:(sensor_force_id*3)+3]
                    torque_data = runner.data.sensordata[sensor_torque_id*3:(sensor_torque_id*3)+3]
                    sensor_force_history.append(force_data[1] if len(force_data) > 1 else 0.0)
                    sensor_torque_history.append(torque_data[1] if len(torque_data) > 1 else 0.0)
                else:
                    sensor_force_history.append(0.0)
                    sensor_torque_history.append(0.0)
                
                # Update plots periodically
                plot_update_counter += 1
                if plot_update_counter >= plot_update_interval:
                    plot_update_counter = 0
                    fig, axes = plot_live_simulation(
                        time_history,
                        linear_pos_history,
                        rotary_pos_history,
                        sensor_force_history,
                        sensor_torque_history,
                        fig,
                        axes
                    )
        
        print("\nViewer closed. Simulation stopped.")

    else:
        # Headless mode
        runner.start()
        time.sleep(0.5)
        print(f"Runner state after start:")
        print(f"  running: {runner.running}")
        print(f"  sim thread alive: {runner._thread.is_alive() if runner._thread else 'None'}")
        print(f"  active loggers: {len(runner.loggers)}")

        print("\nSimulation running (headless)... Press Ctrl+C to stop.")

        iteration = 0
        while runner.running:
            iteration += 1

            if joints_available or sensors_available:
                time_history.append(runner.data.time)
                # ...collect data same as above...
                
                plot_update_counter += 1
                if plot_update_counter >= plot_update_interval:
                    plot_update_counter = 0
                    fig, axes = plot_live_simulation(
                        time_history,
                        linear_pos_history,
                        rotary_pos_history,
                        sensor_force_history,
                        sensor_torque_history,
                        fig,
                        axes
                    )

            if runner._thread is not None and not runner._thread.is_alive():
                print(f"\nSimulation thread died unexpectedly at iteration {iteration}!")
                break

            time.sleep(0.1)

except KeyboardInterrupt:
    print("\nInterrupted by user")
except Exception as e:
    print(f"\nException in main loop: {e}")
    import traceback

    traceback.print_exc()
finally:
    # Stop the simulation (safe for both viewer/headless)
    print("\n=== Stopping simulation ===")
    runner.stop()

    # Save data from all loggers
    print("\n=== Saving data from all loggers ===")
    for logger in runner.loggers:
        try:
            buffer = logger.get_buffer()
            # CameraLogger.get_buffer() returns a dict {cam: frame_count}
            buffer_len = (
                len(buffer)
                if not isinstance(buffer, dict)
                else sum(buffer.values())
            )
            print(f"\n{logger.get_logger_name()}: {buffer_len} samples recorded")

            if buffer_len > 0:
                # Use None to let each logger use its configured folder
                out = logger.save_all(folder=None, keep_buffer=False)
                print(f"  Saved: {out}")
            else:
                print("  No samples to save")
        except Exception as e:
            print(f"  Error saving {logger.get_logger_name()}: {e}")
            import traceback

            traceback.print_exc()

    print(time.strftime("\nRun completed at %Y-%m-%d %H:%M:%S", time.localtime()))
