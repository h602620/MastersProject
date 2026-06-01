import csv
import time
import threading
from pathlib import Path
from typing import Optional, Sequence, List

import numpy as np
import mujoco
from mujoco.viewer import launch as mujoco_launch

from Models.Loggers.BaseLogger import BaseLogger


class MujocoLoggingInitiator:
    """
    MuJoCo simulator wrapper that supports:
      - interactive viewer (main thread)
      - headless simulation with background thread
      - logging via BaseLogger subclasses
      - safe teardown if viewer window is closed
    """

    def __init__(self, xml_path: str, sim_dt: float = 0.002, use_viewer: bool = True):
        self.xml_path = Path(xml_path)
        self.sim_dt = sim_dt
        self.use_viewer = use_viewer

        # Load model + data
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        # Control buffer
        self.controls = np.zeros(self.model.nu, dtype=float)
        self._controls_lock = threading.Lock()

        # Sensor recording buffer
        self.sensor_log = []
        self._log_lock = threading.Lock()

        # Logger list
        self.loggers: List[BaseLogger] = []

        # Runtime state
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.viewer = None

        print("Sensor names and types:")
        for i in range(self.model.nsensor):
            s = self.model.sensor(i)
            print(f"  s{i}: {s.name} (type {s.type})")

    # --------------------------------------------------------------------
    # Logger management
    # --------------------------------------------------------------------

    def add_logger(self, logger: BaseLogger):
        if not isinstance(logger, BaseLogger):
            raise TypeError(f"Logger must inherit BaseLogger, got {type(logger)}")
        self.loggers.append(logger)
        print(f"Added logger: {logger.get_logger_name()}")

    def add_loggers(self, loggers: List[BaseLogger]):
        for logger in loggers:
            self.add_logger(logger)

    # --------------------------------------------------------------------
    # Simulation start
    # --------------------------------------------------------------------

    def start(self):
        """Start simulation.

        use_viewer=True  -> viewer opens + sim loop on main thread
        use_viewer=False -> sim loop in background thread
        """
        if self.running:
            return

        # Reset MuJoCo state
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.running = True

        # ----------------------------------------------------------
        # VIEWER MODE (main thread simulation)
        # ----------------------------------------------------------
        if self.use_viewer:
            print("Launching MuJoCo viewer on main thread...")
            try:
                viewer = mujoco.viewer.launch_passive(
                    self.model,
                    self.data,
                    show_left_ui=True,
              
                )
            except Exception as exc:
                self.running = False
                raise RuntimeError(f"Viewer launch failed: {exc}") from exc

            if viewer is None:
                self.running = False
                raise RuntimeError("MuJoCo viewer returned None; cannot continue.")

            self.viewer = viewer
            
            # Disable geom group 2 - access the viewer's option correctly
            try:
                # The passive viewer stores options in viewer.opt
                if hasattr(viewer, 'opt'):
                    viewer.opt.geomgroup[2] = 0  # 0 = hidden, 1 = visible
                    print("Disabled geom group 2")
                elif hasattr(viewer, '_scene'):
                    viewer._scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = False
                else:
                    print("Warning: Could not access viewer options to disable geom group")
            except Exception as e:
                print(f"Warning: Could not disable geom group 2: {e}")
            
            with self.viewer as ui:
                print("MuJoCo viewer running...")
                
                # Disable geom group 2 inside the viewer context
                if hasattr(ui, 'opt'):
                    ui.opt.geomgroup[2] = 0
                    print("Disabled geom group 2 in viewer")
                
                while ui.is_running() and self.running:
                    step_start = self.data.time
                    mujoco.mj_step(self.model, self.data)
                    ui.sync()
                    for logger in self.loggers:
                        logger.sample(self.data.time)
                    time.sleep(max(0.0, self.sim_dt - (self.data.time - step_start)))

            print("Viewer closed.")  # falls through to stop
            self.running = False
            return

        # ----------------------------------------------------------
        # HEADLESS MODE (simulation in background thread)
        # ----------------------------------------------------------
        print("Starting headless simulation thread...")
        self._thread = threading.Thread(
            target=self._run_loop_bg_thread,
            daemon=True,
            name="MuJoCoSimThread",
        )
        self._thread.start()

    # --------------------------------------------------------------------
    # Viewer simulation loop (main thread)
    # --------------------------------------------------------------------

    def _loop_with_viewer(self):
        dt = self.sim_dt
        t0 = time.time()

        while self.running:
            # 1. Try rendering viewer — if the user closed the window, this throws
            try:
                self.viewer.render()
            except Exception as e:
                print(f"Viewer closed ({e}). Ending simulation.")
                self.running = False
                break

            # 2. Apply controls
            with self._controls_lock:
                if self.model.nu > 0:
                    self.data.ctrl[:] = self.controls

            # 3. Step simulation
            try:
                mujoco.mj_step(self.model, self.data)
            except Exception:
                try:
                    mujoco.mj_step1(self.model, self.data)
                    mujoco.mj_step2(self.model, self.data)
                except Exception as e:
                    print("mj_step failed:", e)

            # 4. Sample loggers
            sim_time = float(self.data.time)
            for logger in self.loggers:
                try:
                    logger.sample(sim_time)
                except Exception as e:
                    print(f"Error sampling {logger.get_logger_name()}: {e}")

            # 5. Record sensors
            sens = self.data.sensordata.copy() if hasattr(self.data, "sensordata") else np.zeros(0)
            with self._log_lock:
                self.sensor_log.append((time.time() - t0, sens))

            time.sleep(dt)

        print("Simulation loop exited (viewer closed).")
        self.running = False

    # --------------------------------------------------------------------
    # Headless simulation loop on main thread
    # --------------------------------------------------------------------

    def _run_loop_current_thread(self):
        dt = self.sim_dt
        t0 = time.time()

        print("Running headless simulation on main thread...")

        while self.running:
            # 1. Apply controls
            with self._controls_lock:
                if self.model.nu > 0:
                    self.data.ctrl[:] = self.controls

            # 2. Step simulation
            try:
                mujoco.mj_step(self.model, self.data)
            except Exception:
                try:
                    mujoco.mj_step1(self.model, self.data)
                    mujoco.mj_step2(self.model, self.data)
                except Exception as e:
                    print("mj_step failed:", e)

            # 3. Sample loggers
            sim_time = float(self.data.time)
            for logger in self.loggers:
                logger.sample(sim_time)

            # 4. Store sensors
            sens = self.data.sensordata.copy() if hasattr(self.data, "sensordata") else np.zeros(0)
            with self._log_lock:
                self.sensor_log.append((time.time() - t0, sens))

            time.sleep(dt)

        print("Headless loop ended.")

    # --------------------------------------------------------------------
    # Headless simulation loop (background thread)
    # --------------------------------------------------------------------

    def _run_loop_bg_thread(self):
        dt = self.sim_dt
        t0 = time.time()

        print("Background simulation thread running...")

        while self.running:
            # Controls
            with self._controls_lock:
                if self.model.nu > 0:
                    self.data.ctrl[:] = self.controls

            # MJ step
            try:
                mujoco.mj_step(self.model, self.data)
            except Exception:
                mujoco.mj_step1(self.model, self.data)
                mujoco.mj_step2(self.model, self.data)

            # Loggers
            sim_time = float(self.data.time)
            for logger in self.loggers:
                logger.sample(sim_time)

            # Sensors
            sens = self.data.sensordata.copy() if hasattr(self.data, "sensordata") else np.zeros(0)
            with self._log_lock:
                self.sensor_log.append((time.time() - t0, sens))

            time.sleep(dt)

        print("Background simulation thread finished.")

    # --------------------------------------------------------------------
    # Control API
    # --------------------------------------------------------------------

    def set_control(self, index: int, value: float):
        with self._controls_lock:
            self.controls[index] = value

    def set_controls(self, values: Sequence[float]):
        values = np.asarray(values, dtype=float)
        with self._controls_lock:
            self.controls[:] = values

    def zero_controls(self):
        with self._controls_lock:
            self.controls[:] = 0.0

    # --------------------------------------------------------------------
    # Sensors save
    # --------------------------------------------------------------------

    def save_sensors(self, path="sensors.csv"):
        with self._log_lock:
            if not self.sensor_log:
                print("No sensor data.")
                return
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                ncols = len(self.sensor_log[0][1])
                writer.writerow(["time"] + [f"s{i}" for i in range(ncols)])
                for t, row in self.sensor_log:
                    writer.writerow([f"{t:.6f}"] + [f"{v:.12g}" for v in row])

    # --------------------------------------------------------------------
    # Stop simulation
    # --------------------------------------------------------------------

    def stop(self):
        """Stop simulation cleanly."""
        self.running = False

        if self._thread is not None:
            print("Stopping background thread...")
            self._thread.join(timeout=2.0)
            self._thread = None

        if self.viewer is not None and hasattr(self.viewer, "close"):
            try:
                self.viewer.close()
            except Exception:
                pass
