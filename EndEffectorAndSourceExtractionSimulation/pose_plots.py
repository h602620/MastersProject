import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from Constants.Dataframes import df_insertion_and_extraction_position

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent

REAL_CSV = SCRIPT_DIR / "Sensor_Data" / "Alejandros" / "2025-08-13_15-53-56.csv"
SIM_CSV  = SCRIPT_DIR / "SimulationData" / "2026-01-28_08-15-36" / "CERNFormatLog" / "2026-01-28_08-15-36.csv"

# Candidate time columns in order of preference
TIME_COL_CANDIDATES = ["TimeMilliseconds", "TimeMS", "Time", "time", "t", "SimTime", "TimeSeconds"]

# Pose columns to compare (real_column: sim_column or (sim_column, negate))
# If a column name maps to itself, you can just use "column": "column"
# To negate sim values, use tuple: "column": ("column", True)
POSE_COLS = {
    "Joint1Position": "Joint1Position",
}

# Angle columns to compare (in radians, real_column: sim_column or (sim_column, negate))
ANGLE_POSE_COLS = {
    "Joint6Position": "Joint6Position",
}

def find_time_col(df: pd.DataFrame) -> str | None:
    for c in TIME_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None

def to_seconds(df: pd.DataFrame, time_col: str) -> np.ndarray:
    t = df[time_col].to_numpy(dtype=float)
    # Heuristic: if values look like milliseconds, convert
    if np.nanmax(t) > 1_000:  # likely ms
        t = t / 1000.0
    return t

def align_by_time(t_ref, y_ref, t_sim, y_sim):
    # Interpolate sim onto ref timestamps
    return np.interp(t_ref, t_sim, y_sim)

def angle_difference(angle1, angle2):
    """
    Compute the shortest signed difference between two angles in radians.
    Result is in range [-π, π].
    """
    diff = angle1 - angle2
    # Wrap to [-π, π]
    return np.arctan2(np.sin(diff), np.cos(diff))

def main():
    # Load reference data (trajectory input)
    real_df = df_insertion_and_extraction_position.copy() 
    
    # Load simulation output CSV
    sim_df = pd.read_csv(SIM_CSV, engine="python", index_col=False)

    tcol_real = find_time_col(real_df)
    tcol_sim  = find_time_col(sim_df)

    if tcol_real is None or tcol_sim is None:
        raise ValueError("Could not find a time column in one of the CSVs.")

    # Get the first and last timestamps from simulation data
    sim_start_time = sim_df[tcol_sim].iloc[0]
    sim_end_time = sim_df[tcol_sim].iloc[-1]
    
    print(f"Reference data (df_insertion_and_extraction_position) time range: {sim_start_time} to {sim_end_time}")
    
    # Filter real data to match simulation time range
    real_df_filtered = real_df[
        (real_df[tcol_real] >= sim_start_time) & 
        (real_df[tcol_real] <= sim_end_time)
    ].copy()
    
    print(f"Real data filtered from {len(real_df)} to {len(real_df_filtered)} rows")
    
    t_real = to_seconds(real_df_filtered, tcol_real)
    t_sim  = to_seconds(sim_df, tcol_sim)

    # Normalize POSE_COLS and ANGLE_POSE_COLS to (sim_col, negate) tuples
    def normalize_mapping(mapping):
        normalized = {}
        for real_col, value in mapping.items():
            if isinstance(value, tuple):
                sim_col, negate = value
            else:
                sim_col, negate = value, False
            
            if real_col in real_df_filtered.columns and sim_col in sim_df.columns:
                normalized[real_col] = (sim_col, negate)
        return normalized

    shared_pose_cols = normalize_mapping(POSE_COLS)
    shared_angle_cols = normalize_mapping(ANGLE_POSE_COLS)
    
    all_cols = {**shared_pose_cols, **shared_angle_cols}
    if not all_cols:
        raise ValueError("No shared pose columns found between real and reference data.")

    # Plot differences
    n = len(all_cols)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.8 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, (real_col, (sim_col, negate)) in zip(axes, all_cols.items()):
        y_real = real_df_filtered[real_col].to_numpy(dtype=float)
        y_sim  = sim_df[sim_col].to_numpy(dtype=float)
        
        # Apply negation if specified
        if negate:
            y_sim = -y_sim

        # Interpolate sim to real timestamps
        y_sim_aligned = align_by_time(t_real, y_real, t_sim, y_sim)

        # Use angle difference for angular columns
        if real_col in shared_angle_cols:
            diff = angle_difference(y_real, y_sim_aligned)
            ylabel = f"{real_col} (rad)"
        else:
            diff = y_real - y_sim_aligned
            ylabel = real_col
        
        sim_label = f"-{sim_col}" if negate else sim_col
        label = f"{real_col} - {sim_label}" if real_col != sim_col else f"{real_col} (real - ref)"
        ax.plot(t_real, diff, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(loc="best", fontsize="small")

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Pose Differences: Real vs Reference (df_insertion_and_extraction_position)")
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out_path = Path(SIM_CSV).with_name("pose_differences_vs_reference.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()

if __name__ == "__main__":
    main()