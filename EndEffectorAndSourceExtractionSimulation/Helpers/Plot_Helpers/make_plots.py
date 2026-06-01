import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot_simulation_data(
    data_y, 
    data_x=None,
    use_real_time=False, 
    title="Simulation Data", 
    y_label="Value", 
    x_label=None, 
    switch_time=None, 
    annotations=None,
    figsize=(12, 6), 
    grid=True, 
    control_values=None,
    log_x=False,
    log_y=False,
    cutoff=None
):
    """
    Plot simulation data with customizable options.

    Parameters:
    -----------
    data_y : list, array, or dict
        The y-axis data to plot. Can be:
        - Single array for one line
        - Dictionary of {label: data_array} for multiple lines
    data_x : list or array, optional
        The x-axis data. If None, will use array indices
    use_real_time : bool, default=False
        If True, will use compute_time for x-axis, otherwise uses sim_time or timesteps
    title : str, default="Simulation Data"
        Title of the plot
    y_label : str, default="Value"
        Label for y-axis
    x_label : str, optional
        Label for x-axis. If None, will be auto-determined
    switch_time : float, optional
        Time at which control strategy switched, to mark with vertical line
    annotations : dict, optional
        Dictionary of annotations to add to plot {position: text}
    figsize : tuple, default=(12, 6)
        Figure size as (width, height)
    grid : bool, default=True
        Whether to display grid lines
    control_values : dict, optional
        Dictionary with control values to show in annotations
    log_x : bool, default=False
        If True, use logarithmic scale for x-axis
    log_y : bool, default=False
        If True, use logarithmic scale for y-axis
    cutoff : int, tuple, or slice, optional
        Cutoff to apply to data (index to start from, or (start, end) tuple)

    Returns:
    --------
    fig, ax : matplotlib Figure and Axes objects
    """
    # Check if data_y is a dictionary (multiple series)
    is_dict = isinstance(data_y, dict)
    
    if data_x is not None:
        data_x = np.array(data_x).flatten()  # Flatten in case it's a DataFrame column

    # Cutoff data if cutoff is provided
    if cutoff is not None:
        if isinstance(cutoff, tuple):
            start, end = cutoff
            if is_dict:
                data_y = {k: np.array(v).flatten()[start:end] for k, v in data_y.items()}
            else:
                data_y = np.array(data_y)[start:end]
            if data_x is not None:
                data_x = data_x[start:end]
        elif isinstance(cutoff, slice):
            if is_dict:
                data_y = {k: np.array(v).flatten()[cutoff] for k, v in data_y.items()}
            else:
                data_y = np.array(data_y)[cutoff]
            if data_x is not None:
                data_x = data_x[cutoff]
        else:
            if is_dict:
                data_y = {k: np.array(v).flatten()[cutoff:] for k, v in data_y.items()}
            else:
                data_y = np.array(data_y)[cutoff:]
            if data_x is not None:
                data_x = data_x[cutoff:]

    # Determine x-axis data
    if data_x is None:
        if is_dict:
            data_x = np.arange(len(next(iter(data_y.values()))))
        else:
            data_x = np.arange(len(data_y))
        default_x_label = "Sample Index"
    else:
        default_x_label = "Time"

    if x_label is None:
        x_label = default_x_label

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot the data
    if is_dict:
        colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
        for idx, (label, data) in enumerate(data_y.items()):
            color = colors[idx % len(colors)]
            data_array = np.array(data).flatten()
            ax.plot(data_x[:len(data_array)], data_array, label=label, linewidth=1.5, alpha=0.7, color=color)
        print(f"Plotting {len(data_y)} series with {len(data_x)} points each.")
    else:
        data_y = np.array(data_y).flatten()
        ax.plot(data_x[:len(data_y)], data_y, label=y_label, linewidth=1.5)
        print(f"Plotting data with {len(data_y)} points.")

    # Logarithmic axes if requested
    if log_x:
        ax.set_xscale('symlog', linthresh=1e-2)
    if log_y:
        ax.set_yscale('symlog', linthresh=1e-2)

    # Add vertical line for switch time if provided
    if switch_time is not None:
        if len(data_x) > 0:
            switch_idx = min(range(len(data_x)), key=lambda i: abs(data_x[i] - switch_time))
            switch_time_actual = data_x[switch_idx]
            ax.axvline(x=switch_time_actual, color='r', linestyle='--', 
                       label=f'Control switch at t={switch_time_actual:.2f}s')

    # Add annotations if provided
    if annotations:
        for pos, text in annotations.items():
            ax.text(pos[0], pos[1], text, bbox=dict(facecolor='white', alpha=0.7))

    # Add control strategy annotations if provided
    if control_values:
        if is_dict:
            y_min = min([min(np.array(v).flatten()) for v in data_y.values()])
        else:
            y_min = min(data_y)
        
        if 'before' in control_values:
            rot = control_values['before'].get('rotation', 0)
            lin = control_values['before'].get('linear', 0)
            ax.text(data_x[5], y_min+0.05, 
                   f"Initial control: {rot:.3f} rotation, {lin:.1f} linear", 
                   bbox=dict(facecolor='white', alpha=0.7))
        if 'after' in control_values and switch_time is not None:
            rot = control_values['after'].get('rotation', 0)
            lin = control_values['after'].get('linear', 0)
            ax.text(switch_time_actual+0.5, y_min+0.05, 
                   f"After switch: {rot:.1f} rotation, {lin:.1f} linear", 
                   bbox=dict(facecolor='white', alpha=0.7))

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    if grid:
        ax.grid(True, alpha=0.3)

    if switch_time is not None or annotations or is_dict or len(ax.get_lines()) > 1:
        ax.legend()

    return fig, ax