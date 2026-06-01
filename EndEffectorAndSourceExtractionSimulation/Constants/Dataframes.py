import pandas as pd
import math
import sys
from pathlib import Path
from Constants.gravity_compensation_methods import get_all_segments_compensated

# Get the base directory (parent of Constants folder)
BASE_DIR = Path(__file__).parent.parent

# File paths
REAL_DATA_PATH = BASE_DIR / "Sensor_Data" / "Alejandros" / "2025-08-13_15-53-56.csv"

# Load dataframes
df_real = pd.read_csv(REAL_DATA_PATH, engine='python', index_col=False)
# Strip whitespace from column names
df_real.columns = df_real.columns.str.strip()

# Time constants
EXACT_INITIAL_SOURCE_CONTACT_TIME = 1115.280
EXACT_INSERTION_TIME = 1127.930

# Get segmented data
all_real_segments = get_all_segments_compensated(str(REAL_DATA_PATH))

# Export segments
df_insertion_and_extraction = all_real_segments['insertion_and_extraction']

# Transformation parameters
r_z_post_spring_correction = 0.08  # in rads
extraction_rotation = -df_real.loc[df_real['TimeSeconds'] == EXACT_INSERTION_TIME, 'Joint6Position'].values[0]
cad_offset = math.radians(30)
base_offset = math.radians(120)
angular_offset = cad_offset + extraction_rotation + r_z_post_spring_correction + base_offset
print("Angular offset (rads):", angular_offset)
real_collision_distance = df_real.loc[df_real['TimeSeconds'] == EXACT_INITIAL_SOURCE_CONTACT_TIME, 'PositionZ'].values[0]
simulation_collision_distance = -0.02926  # cm

# Create transformed dataframes for position control
df_insertion_and_extraction_position = df_insertion_and_extraction.copy()
df_insertion_and_extraction_position['PositionZ'] = -df_insertion_and_extraction_position['PositionZ'] + real_collision_distance + simulation_collision_distance
df_insertion_and_extraction_position['Joint6Position'] = df_insertion_and_extraction_position['Joint6Position'] + angular_offset

# Create transformed dataframes for force control
df_insertion_and_extraction_force = df_insertion_and_extraction.copy()
df_insertion_and_extraction_force['PositionZ'] = -df_insertion_and_extraction_force['PositionZ'] + real_collision_distance + simulation_collision_distance
df_insertion_and_extraction_force['Joint6PositionRaw'] = df_insertion_and_extraction_force['Joint6Position']
df_insertion_and_extraction_force['Joint6Position'] = df_insertion_and_extraction_force['Joint6Position'] + angular_offset
df_insertion_and_extraction_force['Joint6Torque'] = -df_insertion_and_extraction_force['Joint6Torque']

# used dataframe for plots
df_joint6Rotation = df_real[(df_real['TimeSeconds'] >= 278) & (df_real['TimeSeconds'] <= 300)].copy()

_time_col = "TimeSeconds" 

df_insertion_and_extraction_position_shorter = df_insertion_and_extraction_position[
    df_insertion_and_extraction_position[_time_col] <= 1235
].copy()

df_insertion_and_extraction_force_shorter = df_insertion_and_extraction_force[
    df_insertion_and_extraction_force[_time_col] <= 1235
].copy()

print(f"Shorter position df: {len(df_insertion_and_extraction_position_shorter)} rows, "
      f"time range: {df_insertion_and_extraction_position_shorter[_time_col].min():.1f} - "
      f"{df_insertion_and_extraction_position_shorter[_time_col].max():.1f}s")

print(f"Shorter force df: {len(df_insertion_and_extraction_force_shorter)} rows, "
      f"time range: {df_insertion_and_extraction_force_shorter[_time_col].min():.1f} - "
      f"{df_insertion_and_extraction_force_shorter[_time_col].max():.1f}s")

# ── Gravity compensation (stationary window 1010–1030s) ───────
_df_stationary = df_real[
    (df_real['TimeSeconds'] >= 1110) &
    (df_real['TimeSeconds'] <= 1115)
]

_mean_x = _df_stationary['ForceX'].mean()
_mean_y = _df_stationary['ForceY'].mean()
_mean_z = _df_stationary['ForceZ'].mean()

df_insertion_and_extraction_force_gc = df_insertion_and_extraction_force_shorter.copy()
df_insertion_and_extraction_force_gc['ForceX_g_compensated'] = df_insertion_and_extraction_force_gc['ForceX'] - _mean_x
df_insertion_and_extraction_force_gc['ForceY_g_compensated'] = df_insertion_and_extraction_force_gc['ForceY'] - _mean_y
df_insertion_and_extraction_force_gc['ForceZ_g_compensated'] = df_insertion_and_extraction_force_gc['ForceZ'] - _mean_z

# Export all for easy access
__all__ = [
    'df_real',
    'df_joint6Rotation',
    'df_insertion_and_extraction',
    'df_insertion_and_extraction_position',
    'df_insertion_and_extraction_force',
    'df_insertion_and_extraction_position_shorter',
    'df_insertion_and_extraction_force_shorter',
    'df_insertion_and_extraction_force_gc',
    'all_real_segments',
    'EXACT_INITIAL_SOURCE_CONTACT_TIME',
    'EXACT_INSERTION_TIME',
    'REAL_DATA_PATH',
    'angular_offset',
    'real_collision_distance',
    'simulation_collision_distance'
]
