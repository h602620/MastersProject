import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from typing import Optional, Dict, List  # *** ADD Dict HERE ***
from pathlib import Path
import collections.abc as collections
import pandas as pd
import matplotlib.cm as cm 
# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from Models.Optimization.OptimizationResult import OptimizationResult


def plot_combined_results(time_history,
                          rotation_errors,
                          position_errors,
                          rotation_simulation,
                          rotation_ref,
                          position_simulation,
                          position_ref,
                          save_path: Optional[str] = None,
                          show: bool = True) -> None:
    """
    Plot both tracking errors and trajectory comparison side-by-side.
    
    Parameters:
    -----------
    time_history : array-like
        Time values in seconds (CSV time)
    rotation_errors : array-like
        Rotation tracking errors (reference - actual) in radians
    position_errors : array-like
        Position tracking errors (reference - actual) in meters
    rotation_simulation : array-like
        Actual rotation values in radians
    rotation_ref : array-like
        Reference rotation values in radians
    position_simulation : array-like
        Actual position values in meters
    position_ref : array-like
        Reference position values in meters
    save_path : Optional[str]
        Path to save the plot (if None, not saved)
    show : bool
        Whether to display the plot
    """
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Left column: Trajectory comparison (ACTUAL VALUES)
    ax_rot_traj = fig.add_subplot(gs[0, 0])
    ax_pos_traj = fig.add_subplot(gs[1, 0])
    
    # Right column: Errors
    ax_rot_err = fig.add_subplot(gs[0, 1])
    ax_pos_err = fig.add_subplot(gs[1, 1])
    
    fig.suptitle('Optimization Results: Trajectory Tracking & Errors', fontsize=14, fontweight='bold')
    
    # === LEFT: Trajectory Comparison (ACTUAL ROTATION VALUES) ===
    # Rotation comparison - show actual radians, not errors
    ax_rot_traj.plot(time_history, rotation_ref, 'b--', linewidth=2, label='Reference', alpha=0.7)
    ax_rot_traj.plot(time_history, rotation_simulation, 'r-', linewidth=1.5, label='Simulated')
    ax_rot_traj.set_ylabel('Joint 6 Rotation (rad)', fontsize=10)
    ax_rot_traj.set_xlabel('Time (s)', fontsize=10)
    ax_rot_traj.legend(loc='best', fontsize=9)
    ax_rot_traj.grid(True, alpha=0.3)
    
    rot_rmse = np.sqrt(np.mean(np.array(rotation_errors)**2)) * 1000
    rot_max = np.abs(rotation_errors).max() * 1000
    ax_rot_traj.set_title(f'Rotation Tracking | RMSE: {rot_rmse:.3f} mrad | Max: {rot_max:.3f} mrad', fontsize=9)
    
    # Position comparison - show actual positions
    ax_pos_traj.plot(time_history, position_ref, 'b--', linewidth=2, label='Reference', alpha=0.7)
    ax_pos_traj.plot(time_history, position_simulation, 'r-', linewidth=1.5, label='Simulated')
    ax_pos_traj.set_ylabel('Linear Position Z (m)', fontsize=10)
    ax_pos_traj.set_xlabel('Time (s)', fontsize=10)
    ax_pos_traj.legend(loc='best', fontsize=9)
    ax_pos_traj.grid(True, alpha=0.3)
    
    pos_rmse = np.sqrt(np.mean(np.array(position_errors)**2)) * 1000
    pos_max = np.abs(position_errors).max() * 1000
    ax_pos_traj.set_title(f'Position Tracking | RMSE: {pos_rmse:.3f} mm | Max: {pos_max:.3f} mm', fontsize=9)
    
    # === RIGHT: Errors ===
    # Rotation error
    ax_rot_err.plot(time_history, np.array(rotation_errors) * 1000, 'b-', linewidth=1.5)
    ax_rot_err.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax_rot_err.set_ylabel('Rotation Error (mrad)', fontsize=10)
    ax_rot_err.set_xlabel('Time (s)', fontsize=10)
    ax_rot_err.grid(True, alpha=0.3)
    ax_rot_err.set_title(f'Rotation Error | RMSE: {rot_rmse:.3f} mrad', fontsize=9)
    
    # Position error
    ax_pos_err.plot(time_history, np.array(position_errors) * 1000, 'r-', linewidth=1.5)
    ax_pos_err.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax_pos_err.set_ylabel('Position Error (mm)', fontsize=10)
    ax_pos_err.set_xlabel('Time (s)', fontsize=10)
    ax_pos_err.grid(True, alpha=0.3)
    ax_pos_err.set_title(f'Position Error | RMSE: {pos_rmse:.3f} mm', fontsize=9)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Saved combined plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_optimization_results(self, result: OptimizationResult, save_path: Optional[str] = None):
    """
    Create visualization of optimization results as two separate figures:
    1. Cost convergence (Weighted RMSE over trials)
    2. Parameter evolution over trials
    Both are saved as SVG files.
    """
    iterations = np.arange(len(result.cost_history))
    costs = np.array(result.cost_history)

    # ── Figure 1: Cost convergence ────────────────────────────────────────────
    fig_cost, ax = plt.subplots(figsize=(12, 5))

    points = np.array([iterations, costs]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = np.linspace(0, 1, len(iterations) - 1)

    lc = LineCollection(segments, cmap='plasma', linewidths=3)
    lc.set_array(colors)
    ax.add_collection(lc)

    ax.scatter(iterations, costs, c=np.linspace(0, 1, len(iterations)),
               cmap='plasma', s=50, zorder=3, edgecolors='black', linewidths=1)

    ax.set_xlabel('Trial', fontsize=11, fontweight='bold')
    ax.set_ylabel('Cost (Weighted RMSE)', fontsize=11, fontweight='bold')
    ax.set_title('Cost Convergence (Optuna)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.autoscale()

    best_idx = np.argmin(costs)
    best_cost = costs[best_idx]
    ax.plot(best_idx, best_cost, 'r*', markersize=20, zorder=4)
    ax.annotate(f'Best: {best_cost:.4f}',
                xy=(best_idx, best_cost),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                fontweight='bold')

    fig_cost.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.12)

    if save_path:
        p = Path(save_path)
        cost_path = str(p.with_name(p.stem + '_cost').with_suffix('.svg'))
        fig_cost.savefig(cost_path, format='svg', bbox_inches='tight')
        print(f"    ✓ Saved: {cost_path}")

    plt.close(fig_cost)

    # ── Figure 2: Parameter evolution ────────────────────────────────────────
    total_params = sum(p.dimension for ps in self.class_parameter_sets for p in ps.parameters)
    n_rows = max(total_params, 1)
    fig_params, axes = plt.subplots(n_rows, 1, figsize=(12, 4 * n_rows))

    if n_rows == 1:
        axes = [axes]

    param_idx = 0
    for param_set in self.class_parameter_sets:
        for param in param_set.parameters:
            ax = axes[param_idx]

            param_values = []
            for params_dict in result.all_params:
                values = params_dict[param_set.class_name][param.name]
                param_values.append(values)

            param_values = np.array(param_values)

            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)

            for dim in range(param_values.shape[1]):
                label = f'{param.name}[{dim}]' if param_values.shape[1] > 1 else param.name
                ax.plot(iterations, param_values[:, dim],
                        marker='o', label=label, linewidth=2, markersize=4)

            ax.set_xlabel('Trial', fontsize=10)
            ax.set_ylabel('Parameter Value', fontsize=10)
            ax.set_title(f'{param_set.class_name}: {param.name}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best')

            for dim in range(param_values.shape[1]):
                ax.axhline(param.lower[dim], color='red', linestyle='--', alpha=0.3, linewidth=1)
                ax.axhline(param.upper[dim], color='red', linestyle='--', alpha=0.3, linewidth=1)

            param_idx += 1

    fig_params.subplots_adjust(left=0.1, right=0.95, top=0.97, bottom=0.05, hspace=0.4)

    if save_path:
        p = Path(save_path)
        params_path = str(p.with_name(p.stem + '_params').with_suffix('.svg'))
        fig_params.savefig(params_path, format='svg', bbox_inches='tight')
        print(f"    ✓ Saved: {params_path}")

    plt.close(fig_params)



def plot_cost_history(self, result: OptimizationResult, save_path: Optional[str] = None):
    """Plot cost convergence over trials as a standalone figure."""
    
    # Handle empty or single-trial case
    if len(result.cost_history) < 2:
        print("Warning: Not enough trials to plot cost history")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = np.arange(len(result.cost_history))
    costs = np.array(result.cost_history)
    
    # Only create line collection if we have enough points
    if len(iterations) > 1:
        # Create gradient color line
        points = np.array([iterations, costs]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        colors = np.linspace(0, 1, len(iterations) - 1)
        
        lc = LineCollection(segments, cmap='viridis', linewidths=3)
        lc.set_array(colors)
        ax.add_collection(lc)
    
    # Add scatter points
    scatter = ax.scatter(iterations, costs, 
                        c=np.linspace(0, 1, len(iterations)), 
                        cmap='viridis', s=50, zorder=3, 
                        edgecolors='black', linewidths=1)
    
    # Formatting
    ax.set_xlabel('Trial', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cost (Weighted RMSE)', fontsize=12, fontweight='bold')
    ax.set_title('Optimization Cost Convergence (CMA-ES)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Set y-axis to log scale only if costs vary significantly
    if np.max(costs) / np.min(costs) > 10:
        ax.set_yscale('log')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Trial Progress')
    
    # Annotate best cost
    best_idx = np.argmin(costs)
    best_cost = costs[best_idx]
    
    # Position annotation carefully
    y_range = np.max(costs) - np.min(costs)
    y_offset = y_range * 0.1 if y_range > 0 else best_cost * 0.1
    
    ax.annotate(f'Best: {best_cost:.4f}\n(Trial {best_idx})',
               xy=(best_idx, best_cost),
               xytext=(5, 10),
               textcoords='offset points',
               arrowprops=dict(arrowstyle='->', color='red', lw=2),
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    # Add statistics text box
    initial_cost = costs[0]
    final_cost = costs[-1]
    improvement = (initial_cost - final_cost) / initial_cost * 100 if initial_cost != 0 else 0
    
    stats_text = f'Initial: {initial_cost:.4f}\n'
    stats_text += f'Final: {final_cost:.4f}\n'
    stats_text += f'Best: {best_cost:.4f}\n'
    stats_text += f'Improvement: {improvement:.1f}%'
    
    ax.text(0.02, 0.98, stats_text,
           transform=ax.transAxes,
           fontsize=10,
           verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Set reasonable axis limits
    ax.set_xlim(-0.5, len(iterations) - 0.5)
    
    # Set y-limits with some padding
    y_min = np.min(costs)
    y_max = np.max(costs)
    y_padding = (y_max - y_min) * 0.1 if y_max > y_min else y_min * 0.1
    ax.set_ylim(y_min - y_padding, y_max + y_padding)
    
    fig.subplots_adjust(left=0.1, right=0.9, top=0.93, bottom=0.1)

    if save_path:
        p = Path(save_path)
        svg_path = str(p.with_suffix('.svg'))
        fig.savefig(svg_path, format='svg', bbox_inches='tight')
        print(f"    ✓ Saved: {svg_path}")

    plt.close(fig)  # Close figure after saving


def plot_all_trajectories(all_results: List[Dict], save_path: str = None):
    """
    Plots the trajectories of all simulations to visualize convergence.
    
    Parameters:
    -----------
    all_results : List[Dict]
        List of result dictionaries containing 'result' tuple.
        tuple structure: (time, pos_err, rot_err, lin_traj, ref_pos, rot_traj, ...)
    """
    print("Generating mass trajectory plot...")
    
    # Filter valid results
    valid_results = [r for r in all_results if r['cost'] < float('inf')]
    if not valid_results:
        print("No valid results to plot.")
        return

    # Extract time from first result
    time = valid_results[0]['result'][0]
    
    # Extract reference from first result (assuming index 4 is ref_position_z based on compute_trajectory_cost unpacking)
    ref_traj = valid_results[0]['result'][4] 
    
    # Find best result index
    best_idx = np.argmin([r['cost'] for r in valid_results])

    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create colors for trials (Early = Light Blue, Late = Dark Blue)
    num_trials = len(valid_results)
    colors = cm.winter(np.linspace(0.3, 1.0, num_trials))
    
    # Plot all trajectories
    for i, res in enumerate(valid_results):
        # Index 3 is lin_traj based on compute_trajectory_cost unpacking
        traj = res['result'][3] 
        
        # Plot styling
        alpha = 0.3 if i != best_idx else 1.0
        linewidth = 1.0 if i != best_idx else 2.5
        zorder = 1 if i != best_idx else 3
        
        ax.plot(time, traj, color=colors[i], alpha=alpha, linewidth=linewidth, zorder=zorder)

    # Plot Reference
    ax.plot(time, ref_traj, 'k--', linewidth=2.0, label='Reference', zorder=4)
    
    # Highlight Best
    best_traj = valid_results[best_idx]['result'][3]
    ax.plot(time, best_traj, 'r-', linewidth=2.5, label=f'Best Trial (Cost {valid_results[best_idx]["cost"]:.1f})', zorder=5)

    ax.set_title(f'Trajectory Convergence Over {num_trials} Trials', fontsize=14, fontweight='bold')
    ax.set_ylabel('Linear Position Z (m)')
    ax.set_xlabel('Time (s)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add colorbar to show trial progression
    sm = plt.cm.ScalarMappable(cmap=cm.winter, norm=plt.Normalize(vmin=0, vmax=num_trials))
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Trial Number (Progression)')

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  ✓ Saved all trajectories to: {save_path}")
    
    plt.show(block=False)


def update_live_plot(fig, axes, time_history, rotation_simulation, rotation_ref, 
                     position_simulation, position_ref, rotation_errors, position_errors):
    """
    Update live plot with current simulation data.
    
    Parameters:
    -----------
    fig : matplotlib.figure.Figure
        Figure object to update
    axes : list of matplotlib.axes.Axes
        List of 2 axes for rotation and position plots
    time_history : array-like
        Time values in seconds
    rotation_simulation : array-like
        Actual rotation values
    rotation_ref : array-like
        Reference rotation values
    position_simulation : array-like
        Actual position values
    position_ref : array-like
        Reference position values
    rotation_errors : array-like
        Rotation errors (ref - actual)
    position_errors : array-like
        Position errors (ref - actual)
    """
    # Calculate errors
    rot_errors_array = np.array(rotation_errors)
    pos_errors_array = np.array(position_errors)
    
    rot_rmse = np.sqrt(np.mean(rot_errors_array**2))
    pos_rmse = np.sqrt(np.mean(pos_errors_array**2))
    rot_max = np.abs(rot_errors_array).max() if len(rot_errors_array) > 0 else 0
    pos_max = np.abs(pos_errors_array).max() if len(pos_errors_array) > 0 else 0
    
    # Calculate weighted cost (same as cost function)
    current_cost = (pos_rmse + 10.0 * rot_rmse + 
                   0.1 * pos_max + 1.0 * rot_max)
    
    # Clear previous plots
    for ax in axes:
        ax.clear()
    
    # Plot rotation (Joint 6)
    axes[0].plot(time_history, rotation_ref, 'b--', linewidth=2, label='Reference', alpha=0.7)
    axes[0].plot(time_history, rotation_simulation, 'r-', linewidth=1.5, label='Simulated')
    axes[0].set_ylabel('Joint 6 Rotation (rad)', fontsize=11)
    axes[0].set_xlabel('Time (s)', fontsize=11)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(
        f'Rotation: RMSE={rot_rmse*1000:.3f} mrad, Max={rot_max*1000:.3f} mrad', 
        fontsize=10
    )
    
    # Plot position (Linear Z)
    axes[1].plot(time_history, position_ref, 'b--', linewidth=2, label='Reference', alpha=0.7)
    axes[1].plot(time_history, position_simulation, 'r-', linewidth=1.5, label='Simulated')
    axes[1].set_ylabel('Linear Position Z (m)', fontsize=11)
    axes[1].set_xlabel('Time (s)', fontsize=11)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title(
        f'Position: RMSE={pos_rmse*1000:.3f} mm, Max={pos_max*1000:.3f} mm', 
        fontsize=10
    )
    
    # Update overall figure title with weighted cost
    fig.suptitle(
        f'Real-time Tracking | Weighted Cost: {current_cost:.4f} | '
        f'Pos RMSE: {pos_rmse*1000:.2f}mm | Rot RMSE: {rot_rmse*1000:.2f}mrad',
        fontsize=12, fontweight='bold'
    )
    
    plt.tight_layout()
    plt.pause(0.001)  # Small pause to update the plot


def plot_joint6_trajectory(time_history,
                           rotation_simulation,
                           show: bool = True,
                           block: bool = True) -> None:
    """
    Plot Joint 6 trajectory (reference vs simulated) to show full change.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(time_history, rotation_simulation, 'r-', linewidth=1.5, label='Simulated')
    ax.set_title('Joint 6 Rotation Trajectory', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Joint 6 Rotation (rad)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
   
    if show:
        plt.show(block=block)
    else:
        plt.close(fig)


def plot_cost_breakdown(pos_rmse, rot_rmse, pos_max, rot_max, total_cost,
                       pos_rmse_weight: float,
                       rot_rmse_weight: float,
                       pos_max_weight: float,
                       rot_max_weight: float,
                       save_path: Optional[str] = None,
                       show: bool = True) -> None:
    """
    Plot breakdown of cost components and their contributions.
    
    Parameters:
    -----------
    pos_rmse : float
        Position RMSE error (meters)
    rot_rmse : float
        Rotation RMSE error (radians)
    pos_max : float
        Maximum position error (meters)
    rot_max : float
        Maximum rotation error (radians)
    total_cost : float
        Total weighted cost
    pos_rmse_weight : float
        Weight for position RMSE in cost function
    rot_rmse_weight : float
        Weight for rotation RMSE in cost function
    pos_max_weight : float
        Weight for position max error in cost function
    rot_max_weight : float
        Weight for rotation max error in cost function
    save_path : Optional[str]
        Path to save the plot
    show : bool
        Whether to display the plot
    """
    # Calculate individual cost components using provided weights
    pos_rmse_cost = pos_rmse * pos_rmse_weight
    rot_rmse_cost = rot_rmse_weight * rot_rmse
    pos_max_cost = pos_max_weight * pos_max
    rot_max_cost = rot_max_weight * rot_max
    
    components = {
        f'Position RMSE\n(×{pos_rmse_weight})': pos_rmse_cost,
        f'Rotation RMSE\n(×{rot_rmse_weight})': rot_rmse_cost,
        f'Position Max\n(×{pos_max_weight})': pos_max_cost,
        f'Rotation Max\n(×{rot_max_weight})': rot_max_cost
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left plot: Absolute cost values
    labels = list(components.keys())
    values = list(components.values())
    colors = ['#FF6B6B', '#4ECDC4', '#FFE66D', '#95E1D3']
    
    bars = ax1.bar(labels, values, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Cost Contribution', fontsize=12, fontweight='bold')
    ax1.set_title('Cost Components (Absolute Values)', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Right plot: Percentage contributions
    percentages = [v / total_cost * 100 for v in values]
    
    wedges, texts, autotexts = ax2.pie(percentages, labels=labels, colors=colors,
                                        autopct='%1.1f%%', startangle=90,
                                        textprops={'fontsize': 10, 'fontweight': 'bold'},
                                        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5})
    
    ax2.set_title('Cost Distribution (%)', fontsize=13, fontweight='bold')
    
    # Add total cost as text box
    textstr = f'Total Weighted Cost: {total_cost:.4f}'
    fig.text(0.5, 0.02, textstr, ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Saved cost breakdown to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_gain_schedule(time_history,
                       rotation_gains,
                       position_gains,
                       rotation_enabled,
                       position_enabled,
                       save_path: Optional[str] = None,
                       show: bool = True) -> None:
    """
    Plot PID gain schedules over time with enabled/disabled regions.
    
    Parameters:
    -----------
    time_history : array-like
        Time values in seconds
    rotation_gains : dict
        Dictionary with keys 'kp', 'ki', 'kd' containing arrays of rotation gains
    position_gains : dict
        Dictionary with keys 'kp', 'ki', 'kd' containing arrays of position gains
    rotation_enabled : array-like
        Boolean array indicating when rotation control is active
    position_enabled : array-like
        Boolean array indicating when position control is active
    save_path : Optional[str]
        Path to save the plot
    show : bool
        Whether to display the plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # === ROTATION GAINS ===
    # Plot disabled regions as gray background
    for i in range(len(time_history) - 1):
        if not rotation_enabled[i]:
            ax1.axvspan(time_history[i], time_history[i+1], 
                       alpha=0.3, color='gray', zorder=0)
    
    # Plot gain values
    ax1.plot(time_history, rotation_gains['kp'], 'r-', linewidth=2, label='Kp (Proportional)', marker='o', markersize=3)
    ax1.plot(time_history, rotation_gains['ki'], 'g-', linewidth=2, label='Ki (Integral)', marker='s', markersize=3)
    ax1.plot(time_history, rotation_gains['kd'], 'b-', linewidth=2, label='Kd (Derivative)', marker='^', markersize=3)
    
    ax1.set_ylabel('Gain Value', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
    ax1.set_title('Rotation Control Gains (Joint 6) - Gray regions = Control Disabled', 
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add text annotation for disabled regions
    disabled_pct = (1 - np.sum(rotation_enabled) / len(rotation_enabled)) * 100
    ax1.text(0.02, 0.98, f'Control disabled: {disabled_pct:.1f}% of time',
            transform=ax1.transAxes, fontsize=10, fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # === POSITION GAINS ===
    # Plot disabled regions as gray background
    for i in range(len(time_history) - 1):
        if not position_enabled[i]:
            ax2.axvspan(time_history[i], time_history[i+1], 
                       alpha=0.3, color='gray', zorder=0)
    
    # Plot gain values
    ax2.plot(time_history, position_gains['kp'], 'r-', linewidth=2, label='Kp (Proportional)', marker='o', markersize=3)
    ax2.plot(time_history, position_gains['ki'], 'g-', linewidth=2, label='Ki (Integral)', marker='s', markersize=3)
    ax2.plot(time_history, position_gains['kd'], 'b-', linewidth=2, label='Kd (Derivative)', marker='^', markersize=3)
    
    ax2.set_ylabel('Gain Value', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
    ax2.set_title('Position Control Gains (Linear Z) - Gray regions = Control Disabled', 
                  fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Add text annotation for disabled regions
    disabled_pct = (1 - np.sum(position_enabled) / len(position_enabled)) * 100
    ax2.text(0.02, 0.98, f'Control disabled: {disabled_pct:.1f}% of time',
            transform=ax2.transAxes, fontsize=10, fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Saved gain schedule to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_cost_weights_impact(cost_weights: Dict[str, float],
                             sample_errors: Dict[str, float],
                             save_path: Optional[str] = None,
                             show: bool = True) -> None:
    """
    Visualize how cost weights affect the total cost calculation.
    
    Parameters:
    -----------
    cost_weights : Dict[str, float]
        Dictionary of weight names and values: {'pos_rmse': 2000.0, ...}
    sample_errors : Dict[str, float]
        Sample error values: {'pos_rmse': 0.001, 'rot_rmse': 0.05, ...}
    save_path : Optional[str]
        Path to save the plot
    show : bool
        Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Calculate weighted contributions
    weighted_contributions = {
        key: cost_weights[key] * sample_errors[key]
        for key in cost_weights.keys()
    }
    total_cost = sum(weighted_contributions.values())
    
    # === Top Left: Weight Values ===
    ax = axes[0, 0]
    weights_list = list(cost_weights.values())
    labels = ['Pos RMSE', 'Rot RMSE', 'Pos Max', 'Rot Max']
    colors = ['#FF6B6B', '#4ECDC4', '#FFE66D', '#95E1D3']
    
    bars = ax.bar(labels, weights_list, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Weight Value', fontsize=12, fontweight='bold')
    ax.set_title('Cost Function Weights', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, weights_list):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # === Top Right: Sample Errors ===
    ax = axes[0, 1]
    errors_list = list(sample_errors.values())
    
    bars = ax.bar(labels, errors_list, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Error Value', fontsize=12, fontweight='bold')
    ax.set_title('Sample Error Magnitudes', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, errors_list):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # === Bottom Left: Weighted Contributions ===
    ax = axes[1, 0]
    contributions_list = list(weighted_contributions.values())
    
    bars = ax.bar(labels, contributions_list, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Weighted Cost', fontsize=12, fontweight='bold')
    ax.set_title('Weighted Cost Components (Weight × Error)', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, contributions_list):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # === Bottom Right: Percentage Pie Chart ===
    ax = axes[1, 1]
    percentages = [v / total_cost * 100 for v in contributions_list]
    
    wedges, texts, autotexts = ax.pie(
        percentages, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 10, 'fontweight': 'bold'},
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5}
    )
    
    ax.set_title('Cost Distribution by Component', fontsize=13, fontweight='bold')
    
    # Add total cost annotation
    textstr = f'Total Cost: {total_cost:.4f}\n\nHigher percentage = More influence on optimization'
    fig.text(0.5, 0.02, textstr, ha='center', fontsize=11, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 Saved cost weights impact plot to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_controller_usage(time_history,
                          rotation_enabled,
                          position_enabled,
                          rotation_gains,
                          position_gains,
                          save_path: Optional[str] = None,
                          show: bool = False):
    """
    Plot when the adaptive controller is active and how gains evolve.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Active/Inactive flags
    axes[0].plot(time_history, rotation_enabled.astype(int), label="Rot Controller Active", linewidth=1.5)
    axes[0].plot(time_history, position_enabled.astype(int), label="Pos Controller Active", linewidth=1.5)
    axes[0].set_ylabel("Active (1/0)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Gains
    axes[1].plot(time_history, rotation_gains['kp'], label="Rot Kp", linewidth=1.5)
    axes[1].plot(time_history, rotation_gains['kd'], label="Rot Kd", linewidth=1.5)
    axes[1].plot(time_history, position_gains['kp'], label="Pos Kp", linewidth=1.5)
    axes[1].plot(time_history, position_gains['kd'], label="Pos Kd", linewidth=1.5)
    axes[1].set_ylabel("Gains")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(ncol=2)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

def plot_joint_trajectories(df,
                            columns: Dict[str, list],
                            time_col: str,
                            save_path: Optional[str] = None,
                            show: bool = True) -> None:
    """
    Plot trajectories for specified dataframe columns.

    Parameters:
    -----------
    df : pd.DataFrame
        Source dataframe
    columns : Dict[str, list]
        Mapping of subplot title -> list of column names to plot
        Example: {"Revolute Joint": ["Joint6Position"], "Linear Joint": ["LinearPositionZ"]}
    time_col : str
        Time column name
    save_path : Optional[str]
        Path to save the plot
    show : bool
        Whether to display the plot
    """
    if time_col not in df.columns:
        raise KeyError(f"Time column not found: {time_col}")

    n_rows = len(columns)
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3.5 * n_rows), sharex=True)

    if n_rows == 1:
        axes = [axes]

    for ax, (title, cols) in zip(axes, columns.items()):
        for col in cols:
            if col not in df.columns:
                raise KeyError(f"Column not found: {col}")
            ax.plot(df[time_col], df[col], linewidth=1.5, label=col)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Saved joint trajectories to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_live_simulation(time_history,
                        linear_pos_history,
                        rotary_pos_history,
                        sensor_force_history,
                        sensor_torque_history,
                        fig=None,
                        axes=None) -> tuple:
    """
    Update or create live simulation plots for joint states and sensor data.
    
    Parameters:
    -----------
    time_history : list or array
        Time values in seconds
    linear_pos_history : list or array
        Linear joint position history
    rotary_pos_history : list or array
        Rotary joint position history
    sensor_force_history : list or array
        Force sensor Y-axis readings
    sensor_torque_history : list or array
        Torque sensor Y-axis readings
    fig : matplotlib.figure.Figure, optional
        Existing figure to update (creates new if None)
    axes : list of matplotlib.axes.Axes, optional
        Existing axes to update (creates new if None)
    
    Returns:
    --------
    fig, axes : tuple
        The figure and axes objects for continued updating
    """
    import numpy as np
    
    # Create figure and axes if not provided
    if fig is None or axes is None:
        plt.ion()
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        fig.suptitle('Live Simulation: Joint States & Sensor Data')
    
    if len(time_history) < 2:
        return fig, axes
    
    # Clear all axes
    for ax in axes:
        ax.clear()
    
    # Plot 1: Linear joint position
    axes[0].plot(time_history, linear_pos_history, 'b-', label='Linear Position', linewidth=1.5)
    axes[0].set_ylabel('Linear Position (m)', fontsize=10)
    axes[0].set_title(f'Linear Joint Position (Current: {linear_pos_history[-1]:.4f} m)', fontsize=10)
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Rotary joint position
    axes[1].plot(time_history, rotary_pos_history, 'r-', label='Rotary Position', linewidth=1.5)
    axes[1].set_ylabel('Rotary Position (rad)', fontsize=10)
    rotary_deg = rotary_pos_history[-1] * 180 / np.pi
    axes[1].set_title(f'Rotary Joint Position (Current: {rotary_pos_history[-1]:.4f} rad = {rotary_deg:.2f}°)', fontsize=10)
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Sensor data (force and torque)
    if len(sensor_force_history) > 0 and any(sensor_force_history):
        axes[2].plot(time_history, sensor_force_history, 'g-', label='Force Y', linewidth=1.5)
        axes[2].plot(time_history, sensor_torque_history, 'm-', label='Torque Y', linewidth=1.5)
        axes[2].set_ylabel('Force (N) / Torque (Nm)', fontsize=10)
        axes[2].set_xlabel('Time (s)', fontsize=10)
        axes[2].set_title(f'Sensor Data (Force: {sensor_force_history[-1]:.2f} N, Torque: {sensor_torque_history[-1]:.3f} Nm)', fontsize=10)
        axes[2].legend(loc='best')
    else:
        axes[2].text(0.5, 0.5, 'No sensors available', 
                    ha='center', va='center', transform=axes[2].transAxes, fontsize=12)
        axes[2].set_xlabel('Time (s)', fontsize=10)
    
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.pause(0.001)
    
    return fig, axes

def plot_best_trajectory_comparison(sim_result: tuple, 
                                    best_cost: float,
                                    save_path: Optional[str] = None,
                                    show: bool = True) -> None:
    """
    Plot best trajectory comparison: simulated vs reference.
    
    Parameters:
    -----------
    sim_result : tuple
        Simulation result tuple: (time, pos_errors, rot_errors, lin_traj, ref_pos, rot_traj, ref_rot, gain, ctrl)
    best_cost : float
        Best cost achieved
    save_path : Optional[str]
        Path to save the plot
    show : bool
        Whether to display the plot
    """
    # Unpack simulation result
    time_history, pos_errors, rot_errors, lin_traj, ref_position_z, \
        rot_traj, ref_joint6, gain_data, control_data = sim_result
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Linear Position
    ax1.plot(time_history, lin_traj, 'b-', linewidth=2, label='Simulated', alpha=0.8)
    ax1.plot(time_history, ref_position_z, 'r--', linewidth=2, label='Reference', alpha=0.8)
    ax1.fill_between(time_history, lin_traj, ref_position_z, alpha=0.2, color='gray')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Linear Position (m)', fontsize=12)
    ax1.set_title(f'Best Trajectory - Linear Joint (Cost: {best_cost:.2f})', 
                 fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Add error statistics as text
    pos_rmse = np.sqrt(np.mean(pos_errors**2))
    pos_max = np.max(np.abs(pos_errors))
    textstr = f'RMSE: {pos_rmse*1000:.3f} mm\nMax Error: {pos_max*1000:.3f} mm'
    ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 2: Rotation
    ax2.plot(time_history, rot_traj, 'b-', linewidth=2, label='Simulated', alpha=0.8)
    ax2.plot(time_history, ref_joint6, 'r--', linewidth=2, label='Reference', alpha=0.8)
    ax2.fill_between(time_history, rot_traj, ref_joint6, alpha=0.2, color='gray')
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Rotation (rad)', fontsize=12)
    ax2.set_title('Best Trajectory - Rotary Joint', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # Add error statistics as text
    rot_rmse = np.sqrt(np.mean(rot_errors**2))
    rot_max = np.max(np.abs(rot_errors))
    textstr = f'RMSE: {rot_rmse*1000:.3f} mrad\nMax Error: {rot_max*1000:.3f} mrad'
    ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


