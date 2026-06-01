# Example code (place where you like, e.g. scripts/plotting.py)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def read_body_forces(body_name: str, folder: str = "csv/Body_data/Forces_world") -> pd.DataFrame:
    p = Path(folder) / f"{body_name}_forces.csv"
    df = pd.read_csv(p)
    # ensure numeric types
    df["time"] = df["time"].astype(float)
    for col in ["fx","fy","fz","norm"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def plot_body_force_timeseries(df: pd.DataFrame, body_name: str, out: str | None = None,
                               smooth: float | None = None) -> plt.Figure:
    fig, ax = plt.subplots(2,1, figsize=(10,6), sharex=True)
    ax0, ax1 = ax
    ax0.plot(df["time"], df["fx"], label="fx")
    ax0.plot(df["time"], df["fy"], label="fy")
    ax0.plot(df["time"], df["fz"], label="fz")
    ax0.set_ylabel("force (N)")
    ax0.legend()
    ax1.plot(df["time"], df["norm"], color="k", label="|F|")
    ax1.set_ylabel("norm (N)")
    ax1.set_xlabel("time (s)")
    ax1.legend()
    fig.suptitle(f"Body forces: {body_name}")
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig

def read_body_collisions(body_name: str, folder: str = "csv/Collisions/Collisions_World") -> pd.DataFrame:
    p = Path(folder) / f"{body_name}_collisions.csv"
    df = pd.read_csv(p)
    df["time"] = df["time"].astype(float)
    for col in ["fx","fy","fz","tx","ty","tz"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def overlay_collisions_on_forces(force_df: pd.DataFrame, coll_df: pd.DataFrame, body_name: str,
                                 out: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(1,1, figsize=(10,3))
    ax.plot(force_df["time"], force_df["norm"], label="|F|")
    # mark collision events
    ax.scatter(coll_df["time"], np.interp(coll_df["time"], force_df["time"], force_df["norm"].fillna(0)),
               c='r', s=20, label="collision")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("|F| (N)")
    ax.legend()
    fig.suptitle(f"{body_name} collisions over force norm")
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=150)
    return fig