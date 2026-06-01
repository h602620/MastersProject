import time
from pathlib import Path

import mujoco
import numpy as np


# -------------------------
# CONFIGURATION (edit here)
# -------------------------

try:
    EXECUTOR_DIR = Path(__file__).parent
except NameError:
    # __file__ is not defined in interactive environments (e.g., Jupyter notebooks)
    EXECUTOR_DIR = Path.cwd()


# Create runner (use only custom.xml from the executor's directory)
TIM_PATH = Path("/home/robotronics/Projects/cpproboticframework/modules/Actuators/Robot/config/CombinedRobot/TIMArm9DoF/scene_empty.xml")
MY_SCHENE_PATH = EXECUTOR_DIR / "my_scene.xml"

XML_PATH = TIM_PATH


DURATION_SECONDS = 5.0
SIM_DT = 0.002
USE_VIEWER = True
# -------------------------

def run_model(xml_path: Path, duration: float = DURATION_SECONDS, dt: float = SIM_DT, use_viewer: bool = USE_VIEWER):
    xml_path = xml_path.expanduser().resolve()
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    steps = int(max(1, duration / dt))
    t0 = time.time()

    if use_viewer:
        try:
            from mujoco.viewer import launch
            viewer = launch(model)
        except Exception:
            viewer = None
        if viewer is None:
            print("Viewer launch failed — running headless instead.")

    try:
        for i in range(steps):
            mujoco.mj_step(model, data)
            if i % max(1, int(1.0 / dt)) == 0:
                print(f"time={data.time:.3f}s step={i}/{steps}")
            time.sleep(dt)
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        elapsed = time.time() - t0
        print(f"Finished. Sim time={data.time:.3f}s real elapsed={elapsed:.3f}s")

if __name__ == "__main__":
    run_model(XML_PATH, duration=DURATION_SECONDS, dt=SIM_DT, use_viewer=USE_VIEWER)