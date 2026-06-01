import json
import numpy as np
import pandas as pd

def load_tracking_dataset(path):
    with open(path, "r") as f:
        data = json.load(f)

    rows = []

    for frame in data["frames"]:
        if frame["tracked_angle"] is None:
            continue

        rows.append({
            "time": frame["time_sec"],
            "tracked_angle_deg": frame["tracked_angle"],
        })

    df = pd.DataFrame(rows)

    # unwrap
    angles = np.unwrap(np.radians(df["tracked_angle_deg"].values))
    df["tracked_angle_unwrapped_deg"] = np.degrees(angles)

    return df