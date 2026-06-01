import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import List, Dict, Optional

def plot_all_error_trajectories(all_results: List[Dict], trial_count: int, n_trials: int, 
                                 fig: Optional[plt.Figure] = None, 
                                 axes: Optional[np.ndarray] = None) -> tuple:
    """
    Plot all position and rotation errors as separate trajectories.
    
    Parameters:
    -----------
    all_results : List[Dict]
        List of result dictionaries containing 'result' tuple and 'cost'.
        result tuple structure: (time, pos_errors, rot_errors, lin_traj, ref_pos, rot_traj, ...)
    trial_count : int
        Current trial number
    n_trials : int
        Total number of trials
    fig : Optional[plt.Figure]
        Existing figure to update (creates new if None)
    axes : Optional[np.ndarray]
        Existing axes to update (creates new if None)
        
    Returns:
    --------
    tuple : (fig, axes) for continued updates
    """
    if not all_results:
        return fig, axes
    
    # Filter valid results
    valid_results = [r for r in all_results if r['cost'] < float('inf')]
    if not valid_results:
        return fig, axes
    
    # Create/clear figure
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle('All Trial Error Trajectories', fontsize=14, fontweight='bold')
    
    for ax in axes:
        ax.clear()
    
    # Extract time from first result
    time = valid_results[0]['result'][0]
    
    # Find best result
    best_idx = np.argmin([r['cost'] for r in valid_results])
    
    # Create colormap for trials (early = light, late = dark)
    num_trials = len(valid_results)
    colors = cm.plasma(np.linspace(0.2, 1.0, num_trials))
    
    # === PLOT 1: Position Errors ===
    ax_pos = axes[0]
    
    for i, res in enumerate(valid_results):
        # Index 1 is position errors
        pos_errors = res['result'][1]
        
        # Styling
        alpha = 0.3 if i != best_idx else 1.0
        linewidth = 0.8 if i != best_idx else 2.5
        zorder = 1 if i != best_idx else 10
        
        ax_pos.plot(time, pos_errors * 1000, color=colors[i], 
                   alpha=alpha, linewidth=linewidth, zorder=zorder)
    
    # Highlight best
    best_pos_errors = valid_results[best_idx]['result'][1]
    ax_pos.plot(time, best_pos_errors * 1000, 'r-', linewidth=2.5, 
               label=f'Best (Cost {valid_results[best_idx]["cost"]:.1f})', zorder=11)
    
    ax_pos.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax_pos.set_ylabel('Position Error (mm)', fontsize=11, fontweight='bold')
    ax_pos.set_xlabel('Time (s)', fontsize=11)
    ax_pos.set_title(f'Linear Position Errors - All {num_trials} Trials', fontsize=12)
    ax_pos.legend(loc='best')
    ax_pos.grid(True, alpha=0.3)
    
    # === PLOT 2: Rotation Errors ===
    ax_rot = axes[1]
    
    for i, res in enumerate(valid_results):
        # Index 2 is rotation errors
        rot_errors = res['result'][2]
        
        # Styling
        alpha = 0.3 if i != best_idx else 1.0
        linewidth = 0.8 if i != best_idx else 2.5
        zorder = 1 if i != best_idx else 10
        
        ax_rot.plot(time, rot_errors * 1000, color=colors[i], 
                   alpha=alpha, linewidth=linewidth, zorder=zorder)
    
    # Highlight best
    best_rot_errors = valid_results[best_idx]['result'][2]
    ax_rot.plot(time, best_rot_errors * 1000, 'r-', linewidth=2.5, 
               label=f'Best (Cost {valid_results[best_idx]["cost"]:.1f})', zorder=11)
    
    ax_rot.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax_rot.set_ylabel('Rotation Error (mrad)', fontsize=11, fontweight='bold')
    ax_rot.set_xlabel('Time (s)', fontsize=11)
    ax_rot.set_title(f'Rotary Joint Errors - All {num_trials} Trials', fontsize=12)
    ax_rot.legend(loc='best')
    ax_rot.grid(True, alpha=0.3)
    
    # Add colorbar to show trial progression
    sm = plt.cm.ScalarMappable(cmap=cm.plasma, norm=plt.Normalize(vmin=0, vmax=num_trials))
    sm.set_array([])
    
    # Check if colorbar already exists, if not create it
    if len(fig.axes) == 2:  # Only position and rotation axes, no colorbar yet
        cbar = fig.colorbar(sm, ax=axes, orientation='vertical', pad=0.02, fraction=0.02)
        cbar.set_label('Trial Number', fontsize=10)
    
    # Update title with progress
    fig.suptitle(
        f'All Trial Error Trajectories: {trial_count}/{n_trials} trials ({trial_count/n_trials*100:.1f}%)',
        fontsize=14, fontweight='bold'
    )
    
    plt.tight_layout()
    
    return fig, axes


def plot_live_optimization_progress(best_result, all_results, trial_count, n_trials, best_cost,
                                     class_parameter_sets, fig=None, axes=None):
    """
    Update live visualization of optimization progress.
    
    Parameters:
    -----------
    best_result : tuple
        Best simulation result (time, pos_err, rot_err, lin_traj, ref_pos, rot_traj, ...)
    all_results : List[Dict]
        All trial results
    trial_count : int
        Current trial number
    n_trials : int
        Total trials
    best_cost : float
        Best cost achieved
    class_parameter_sets : List
        Parameter sets being optimized
    fig : Optional[plt.Figure]
        Existing figure to update
    axes : Optional[np.ndarray]
        Existing axes to update
        
    Returns:
    --------
    tuple : (fig, axes) for continued updates
    """
    if best_result is None:
        return fig, axes
    
    # Create figure if needed
    if fig is None or axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('GPU Optimization Progress', fontsize=14, fontweight='bold')
    
    try:
        # Extract data from best result
        time_history, pos_errors, rot_errors, lin_traj, ref_position_z, \
            rot_traj, ref_joint6, _, _ = best_result
        
        # Clear axes
        for ax in axes.flat:
            ax.clear()
        
        # Plot 1: Cost history
        ax = axes[0, 0]
        costs = [r['cost'] for r in all_results if r['cost'] < float('inf')]
        ax.plot(costs, 'b-', linewidth=1.5, alpha=0.7)
        ax.scatter([len(costs)-1], [best_cost], c='red', s=80, zorder=3, marker='*', label='Best')
        ax.set_ylabel('Cost')
        ax.set_title(f'Cost vs Trial')
        ax.grid(True, alpha=0.3)
        # Use log scale if cost varies significantly
        if len(costs) > 1 and max(costs) / (min(costs) + 1e-6) > 100:
            ax.set_yscale('log')
        
        # Plot 2: Linear position tracking
        ax = axes[0, 1]
        ax.plot(time_history, ref_position_z, 'b--', label='Ref', linewidth=2, alpha=0.6)
        ax.plot(time_history, lin_traj, 'r-', label='Sim', linewidth=1.5, alpha=0.8)
        ax.set_title(f'Best Trajectory')
        ax.legend(fontsize='small')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Error distribution
        ax = axes[1, 0]
        ax.plot(time_history, pos_errors * 1000, 'k-', linewidth=1)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Error (mm)')
        ax.set_title(f'Error Profile')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Parameter Evolution
        ax = axes[1, 1]
        if len(all_results) > 1:
            # Pick a few interesting parameters to plot
            param_keys = []
            for p_set in class_parameter_sets[:1]:
                 for p in p_set.parameters[:3]:
                    param_keys.append((p_set.class_name, p.name, 0))
            
            for cn, pn, idx in param_keys:
                values = []
                for r in all_results:
                    try:
                       val = r['params'][cn][pn][idx]
                       values.append(val)
                    except: pass
                if values:
                    ax.plot(values, label=f"{pn}", alpha=0.7)
            
            ax.set_xlabel('Trial')
            ax.set_title('Parameter Evolution')
            ax.legend(fontsize='x-small')
            ax.grid(True, alpha=0.3)
        
        # Update figure title
        fig.suptitle(f'Optimization: {trial_count}/{n_trials} | Best: {best_cost:.4f}', 
                     fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
    except Exception as e:
        print(f"Warning: Plot update failed: {e}")
    
    return fig, axes


def plot_all_gpu_trajectories(all_results: List[Dict], save_path: str = None):
    """
    Plot all simulation trajectories (linear position and rotation) from GPU optimization.
    
    Parameters:
    -----------
    all_results : List[Dict]
        List of result dictionaries with 'cost', 'params', and 'result' keys
    save_path : str, optional
        Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    for idx, result in enumerate(all_results):
        if result['cost'] == float('inf'):
            continue
        
        sim_result = result['result']
        time_history = sim_result[0]
        lin_traj = sim_result[3]
        rot_traj = sim_result[5]
        ref_pos = sim_result[4]
        ref_rot = sim_result[6]
        cost = result['cost']
        
        # Color based on cost (best = green, worst = red)
        color_intensity = min(1.0, cost / 1000.0)
        color = plt.cm.RdYlGn_r(color_intensity)
        
        # Highlight the best result (last valid one with lowest cost)
        is_best = (idx == len(all_results) - 1)
        alpha = 0.3 if not is_best else 1.0
        linewidth = 1.0 if not is_best else 2.5
        
        # Linear position
        ax1.plot(time_history, lin_traj, color=color, alpha=alpha, 
                linewidth=linewidth, label=f'Trial {idx+1} (cost={cost:.1f})')
        
        # Rotation
        ax2.plot(time_history, rot_traj, color=color, alpha=alpha, 
                linewidth=linewidth, label=f'Trial {idx+1} (cost={cost:.1f})')
    
    # Plot references
    if len(all_results) > 0 and all_results[0]['cost'] != float('inf'):
        time_history = all_results[0]['result'][0]
        ref_pos = all_results[0]['result'][4]
        ref_rot = all_results[0]['result'][6]
        
        ax1.plot(time_history, ref_pos, 'k--', linewidth=2, label='Reference', alpha=0.8)
        ax2.plot(time_history, ref_rot, 'k--', linewidth=2, label='Reference', alpha=0.8)
    
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Linear Position (m)', fontsize=12)
    ax1.set_title('Linear Joint Trajectories (All Trials)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=8, ncol=2)
    
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Rotation (rad)', fontsize=12)
    ax2.set_title('Rotary Joint Trajectories (All Trials)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=8, ncol=2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved GPU trajectory plot: {save_path}")
    
    return fig