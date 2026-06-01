import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R
from itertools import permutations


def compensate_gravity_sc(df, g_world_est):
    """Compensate gravity using sensor frame projection."""
    Fx, Fy, Fz = [], [], []

    for _, row in df.iterrows():
        yaw   = row.OrientationX
        pitch = row.OrientationY
        roll  = row.OrientationZ

        # same rotation model as world gravity estimation
        rot = R.from_euler("zxy", [yaw, roll, pitch])
        R_mat = rot.as_matrix()

        # project world gravity into TCP frame
        g_sensor = R_mat @ g_world_est

        F_raw = np.array([row.SensorForceX,
                          row.SensorForceY,
                          row.SensorForceZ])

        F_comp = F_raw - g_sensor

        Fx.append(F_comp[0])
        Fy.append(F_comp[1])
        Fz.append(F_comp[2])

    df = df.copy()
    df['SensorForceX_comp'] = Fx
    df['SensorForceY_comp'] = Fy
    df['SensorForceZ_comp'] = Fz
    return df


def estimate_world_offset(df_stationary, columns=['SensorForceX', 'SensorForceY', 'SensorForceZ']):
    """Estimate gravity offset from stationary data."""
    # Mean measured force in WORLD frame when there is only gravity + bias
    F_mean = df_stationary[columns].mean().values

    # Approximate mass from the Z-component (assuming Z points up in world)
    g = 9.81
    m_est = -F_mean[2] / g   # negative because gravity points -Z

    #print("Estimated WORLD offset (gravity + bias):", F_mean)
    #print("Estimated mass (kg):", m_est)

    return F_mean, m_est


def get_gravity_compensated_df(df_full, segment='insertion_and_extraction'):
    """
    Get gravity-compensated dataframe for a specific segment.
    Always includes both sensor frame and world frame compensation.
    
    Parameters:
    -----------
    df_full : pd.DataFrame
        Full dataframe with all time data
    segment : str
        Segment to extract: 'stationary', 'insertion_alignment', 'insertion', 
        'insertion_and_extraction', or 'full'
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with gravity-compensated force columns:
        - SensorForceX/Y/Z_gc (sensor frame)
        - ForceX/Y/Z_gc_worldframe (world frame)
        - OrientationX/Y/Z_unwrapped
    """
    # Get stationary segment for offset calculation
    df_stationary = df_full[(df_full['TimeSeconds'] <= 90)].copy()
    
    # Select requested segment
    if segment == 'stationary':
        df = df_stationary
    elif segment == 'insertion_alignment':
        df = df_full[(df_full['TimeSeconds'] >= 920) & (df_full['TimeSeconds'] <= 1110)].copy()
    elif segment == 'insertion':
        df = df_full[(df_full['TimeSeconds'] >= 1110) & (df_full['TimeSeconds'] <= 1230)].copy()
    elif segment == 'insertion_and_extraction':
        df = df_full[(df_full['TimeSeconds'] >= 1110) & (df_full['TimeSeconds'] <= 1270)].copy()
    elif segment == 'full':
        df = df_full.copy()
    else:
        raise ValueError(f"Unknown segment: {segment}. Use 'stationary', 'insertion_alignment', "
                        f"'insertion', 'insertion_and_extraction', or 'full'")
    
    # Calculate sensor frame compensation using per-frame orientation
    F_mean_stat = df_stationary[['SensorForceX', 'SensorForceY', 'SensorForceZ']].mean().values
    yaw_s   = df_stationary['OrientationX'].mean()
    pitch_s = df_stationary['OrientationY'].mean()
    roll_s  = df_stationary['OrientationZ'].mean()
    R_stat  = R.from_euler("zxy", [yaw_s, roll_s, pitch_s]).as_matrix()
    g_world_est = R_stat.T @ F_mean_stat  # back-project to world frame
    df_comp = compensate_gravity_sc(df, g_world_est)
    df['SensorForceX_gc'] = df_comp['SensorForceX_comp']
    df['SensorForceY_gc'] = df_comp['SensorForceY_comp']
    df['SensorForceZ_gc'] = df_comp['SensorForceZ_comp']
    # Calculate world frame offset and compensate
    offset_world, m_est_world = estimate_world_offset(df_stationary, 
                                                      columns=['ForceX', 'ForceY', 'ForceZ'])
    df['ForceX_gc'] = df['ForceX'] - offset_world[0]
    df['ForceY_gc'] = df['ForceY'] - offset_world[1]
    df['ForceZ_gc'] = df['ForceZ'] - offset_world[2]
    
    # Add unwrapped orientations
    df['OrientationX_unwrapped'] = np.unwrap(df['OrientationX'])
    df['OrientationY_unwrapped'] = np.unwrap(df['OrientationY'])
    df['OrientationZ_unwrapped'] = np.unwrap(df['OrientationZ'])
    
    return df


def get_all_segments_compensated(csv_path='Sensor_Data/Alejandros/2025-08-13_15-53-56.csv'):
    """
    Load data and return all segments with gravity compensation.
    
    Returns:
    --------
    dict
        Dictionary with keys: 'full', 'stationary', 'insertion_alignment', 
        'insertion', 'insertion_and_extraction'
    """
    df_full = pd.read_csv(csv_path, engine='python', index_col=False)
    # Strip whitespace from column names
    df_full.columns = df_full.columns.str.strip()
    
    segments = {
        'full': get_gravity_compensated_df(df_full, 'full'),
        'stationary': get_gravity_compensated_df(df_full, 'stationary'),
        'insertion_alignment': get_gravity_compensated_df(df_full, 'insertion_alignment'),
        'insertion': get_gravity_compensated_df(df_full, 'insertion'),
        'insertion_and_extraction': get_gravity_compensated_df(df_full, 'insertion_and_extraction')
    }
    
    return segments


