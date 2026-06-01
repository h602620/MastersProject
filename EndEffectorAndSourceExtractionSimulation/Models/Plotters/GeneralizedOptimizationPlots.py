"""
Generalized trajectory plotting system for optimization results.
Provides flexible, reusable plotting functions with consistent styling.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class PlotStyle(Enum):
    """Predefined plot styles."""
    COMPARISON = "comparison"
    ERROR = "error"
    CONTROL = "control"
    COMBINED = "combined"


@dataclass
class TrajectoryData:
    """Container for trajectory data."""
    time: np.ndarray
    simulated: np.ndarray
    reference: np.ndarray
    name: str
    units: str = ""
    
    @property
    def error(self) -> np.ndarray:
        """Calculate error (reference - simulated)."""
        return self.reference - self.simulated
    
    @property
    def rmse(self) -> float:
        """Calculate RMSE."""
        return np.sqrt(np.mean(self.error**2))
    
    @property
    def max_error(self) -> float:
        """Calculate maximum absolute error."""
        return np.max(np.abs(self.error))


@dataclass
class ParameterEvolution:
    """Container for parameter evolution data."""
    trial_numbers: np.ndarray
    parameter_values: np.ndarray  # Shape: (n_trials, n_dimensions)
    parameter_name: str
    class_name: str
    costs: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    units: str = ""


class TrajectoryPlotter:
    """Generalized trajectory plotting system."""
    
    # Default color scheme
    COLORS = {
        'simulated': '#2E86AB',
        'reference': '#A23B72',
        'error': '#F18F01',
        'fill': '#CCCCCC'
    }
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 150):
        """
        Initialize plotter.
        
        Parameters:
        -----------
        figsize : Tuple[int, int]
            Figure size (width, height)
        dpi : int
            Resolution for saved figures
        """
        self.figsize = figsize
        self.dpi = dpi
        self.fig = None
        self.axes = None
    
    def plot_trajectory_comparison(self,
                                   trajectory: TrajectoryData,
                                   save_path: Optional[str] = None,
                                   show: bool = False,
                                   title: Optional[str] = None) -> plt.Figure:
        """
        Plot simulated vs reference trajectory.
        
        Parameters:
        -----------
        trajectory : TrajectoryData
            Trajectory data to plot
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
        title : Optional[str]
            Custom title (uses trajectory name if None)
            
        Returns:
        --------
        fig : plt.Figure
            Figure object
        """
        fig, ax = plt.subplots(1, 1, figsize=(self.figsize[0], self.figsize[1]//2))
        
        # Plot trajectories
        ax.plot(trajectory.time, trajectory.simulated, 
               color=self.COLORS['simulated'], linewidth=2.5, 
               label='Simulated', alpha=0.8)
        ax.plot(trajectory.time, trajectory.reference, 
               color=self.COLORS['reference'], linewidth=2.5, 
               linestyle='--', label='Reference', alpha=0.8)
        
        # Fill between
        ax.fill_between(trajectory.time, trajectory.simulated, trajectory.reference,
                       color=self.COLORS['fill'], alpha=0.3)
        
        # Formatting
        ax.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ylabel = f'{trajectory.name}'
        if trajectory.units:
            ylabel += f' ({trajectory.units})'
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        
        if title is None:
            title = f'{trajectory.name} - Trajectory Comparison'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add statistics box
        stats_text = f'RMSE: {trajectory.rmse*1000:.3f} m{trajectory.units}\n'
        stats_text += f'Max Error: {trajectory.max_error*1000:.3f} m{trajectory.units}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
        
        plt.tight_layout()
        self._save_and_show(fig, save_path, show)
        return fig
    
    def plot_error(self,
                  trajectory: TrajectoryData,
                  save_path: Optional[str] = None,
                  show: bool = False,
                  title: Optional[str] = None) -> plt.Figure:
        """
        Plot tracking error over time.
        
        Parameters:
        -----------
        trajectory : TrajectoryData
            Trajectory data to plot
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
        title : Optional[str]
            Custom title
            
        Returns:
        --------
        fig : plt.Figure
            Figure object
        """
        fig, ax = plt.subplots(1, 1, figsize=(self.figsize[0], self.figsize[1]//2))
        
        error = trajectory.error * 1000  # Convert to mm/mrad
        
        # Plot error
        ax.plot(trajectory.time, error, 
               color=self.COLORS['error'], linewidth=2, alpha=0.8)
        ax.fill_between(trajectory.time, 0, error,
                       color=self.COLORS['error'], alpha=0.2)
        
        # Zero line
        ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # Formatting
        ax.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ylabel = f'{trajectory.name} Error'
        if trajectory.units:
            ylabel += f' (m{trajectory.units})'
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        
        if title is None:
            title = f'{trajectory.name} - Tracking Error'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        rmse = trajectory.rmse * 1000
        max_err = trajectory.max_error * 1000
        mean_err = np.mean(np.abs(error))
        
        stats_text = f'RMSE: {rmse:.3f} m{trajectory.units}\n'
        stats_text += f'Max: {max_err:.3f} m{trajectory.units}\n'
        stats_text += f'Mean: {mean_err:.3f} m{trajectory.units}'
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        self._save_and_show(fig, save_path, show)
        return fig
    
    def plot_multi_trajectory(self,
                             trajectories: List[TrajectoryData],
                             save_path: Optional[str] = None,
                             show: bool = False,
                             title: str = "Multi-Joint Trajectories") -> plt.Figure:
        """
        Plot multiple trajectories in subplots.
        
        Parameters:
        -----------
        trajectories : List[TrajectoryData]
            List of trajectory data to plot
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
        title : str
            Overall figure title
            
        Returns:
        --------
        fig : plt.Figure
            Figure object
        """
        n_traj = len(trajectories)
        fig, axes = plt.subplots(n_traj, 1, figsize=(self.figsize[0], self.figsize[1]))
        
        if n_traj == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        for ax, traj in zip(axes, trajectories):
            # Plot trajectories
            ax.plot(traj.time, traj.simulated, 
                   color=self.COLORS['simulated'], linewidth=2,
                   label='Simulated', alpha=0.8)
            ax.plot(traj.time, traj.reference,
                   color=self.COLORS['reference'], linewidth=2,
                   linestyle='--', label='Reference', alpha=0.8)
            
            # Fill between
            ax.fill_between(traj.time, traj.simulated, traj.reference,
                           color=self.COLORS['fill'], alpha=0.3)
            
            # Formatting
            ylabel = f'{traj.name}'
            if traj.units:
                ylabel += f' ({traj.units})'
            ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
            ax.legend(loc='best', fontsize=9)
            ax.grid(True, alpha=0.3)
            
            # Add RMSE
            rmse_text = f'RMSE: {traj.rmse*1000:.3f} m{traj.units}'
            ax.text(0.98, 0.98, rmse_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
        
        axes[-1].set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        self._save_and_show(fig, save_path, show)
        return fig
    
    def plot_combined_analysis(self,
                              trajectories: List[TrajectoryData],
                              save_path: Optional[str] = None,
                              show: bool = False) -> plt.Figure:
        """
        Create comprehensive analysis plot with trajectories and errors.
        
        Parameters:
        -----------
        trajectories : List[TrajectoryData]
            List of trajectory data
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
            
        Returns:
        --------
        fig : plt.Figure
            Figure object
        """
        n_traj = len(trajectories)
        fig, axes = plt.subplots(n_traj, 2, figsize=self.figsize)
        
        if n_traj == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('Trajectory Analysis', fontsize=16, fontweight='bold')
        
        for i, traj in enumerate(trajectories):
            # Left column: Trajectory comparison
            ax_traj = axes[i, 0]
            ax_traj.plot(traj.time, traj.simulated,
                        color=self.COLORS['simulated'], linewidth=2,
                        label='Simulated', alpha=0.8)
            ax_traj.plot(traj.time, traj.reference,
                        color=self.COLORS['reference'], linewidth=2,
                        linestyle='--', label='Reference', alpha=0.8)
            ax_traj.fill_between(traj.time, traj.simulated, traj.reference,
                                color=self.COLORS['fill'], alpha=0.3)
            
            ylabel = f'{traj.name}'
            if traj.units:
                ylabel += f' ({traj.units})'
            ax_traj.set_ylabel(ylabel, fontsize=11, fontweight='bold')
            ax_traj.legend(loc='best', fontsize=9)
            ax_traj.grid(True, alpha=0.3)
            ax_traj.set_title('Trajectory', fontsize=12)
            
            # Right column: Error
            ax_err = axes[i, 1]
            error = traj.error * 1000
            ax_err.plot(traj.time, error,
                       color=self.COLORS['error'], linewidth=2, alpha=0.8)
            ax_err.fill_between(traj.time, 0, error,
                               color=self.COLORS['error'], alpha=0.2)
            ax_err.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax_err.set_ylabel(f'Error (m{traj.units})', fontsize=11, fontweight='bold')
            ax_err.grid(True, alpha=0.3)
            ax_err.set_title('Tracking Error', fontsize=12)
            
            # Add statistics
            stats_text = f'RMSE: {traj.rmse*1000:.3f}\nMax: {traj.max_error*1000:.3f}'
            ax_err.text(0.98, 0.98, stats_text, transform=ax_err.transAxes,
                       fontsize=9, verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        axes[-1, 0].set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        axes[-1, 1].set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        self._save_and_show(fig, save_path, show)
        return fig
    
    def _save_and_show(self, fig: plt.Figure, save_path: Optional[str], show: bool):
        """Helper to save and/or show figure."""
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)


class ParameterEvolutionPlotter:
    """Plots parameter evolution and cost correlation."""
    
    COLORS = {
        'param': '#2E86AB',
        'cost': '#F18F01',
        'scatter': '#A23B72',
        'bounds': '#E63946'
    }
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 150):
        self.figsize = figsize
        self.dpi = dpi
    
    def plot_optimization_overview(self,
                                   param_evolutions: List[ParameterEvolution],
                                   costs: np.ndarray,
                                   save_path: Optional[str] = None,
                                   show: bool = False) -> plt.Figure:
        """
        Create comprehensive optimization overview with cost and all parameters.
        """
        n_params = len(param_evolutions)
        n_rows = n_params + 1  # +1 for cost plot
        
        fig, axes = plt.subplots(n_rows, 1, figsize=(self.figsize[0], 4 * n_rows))
        
        if n_rows == 1:
            axes = [axes]
        
        trials = np.arange(len(costs))
        
        # ===== Plot 1: Cost History =====
        ax_cost = axes[0]
        
        # Create gradient line for cost
        if len(trials) > 1:
            points = np.array([trials, costs]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            colors_gradient = np.linspace(0, 1, len(trials) - 1)
            
            lc = LineCollection(segments, cmap='plasma', linewidths=3)
            lc.set_array(colors_gradient)
            ax_cost.add_collection(lc)
        
        # Scatter points
        scatter = ax_cost.scatter(trials, costs, 
                                 c=np.linspace(0, 1, len(trials)), 
                                 cmap='plasma', s=50, zorder=3, 
                                 edgecolors='black', linewidths=1)
        
        ax_cost.set_xlabel('Trial', fontsize=11, fontweight='bold')
        ax_cost.set_ylabel('Cost (Weighted RMSE)', fontsize=11, fontweight='bold')
        ax_cost.set_title('Cost Convergence', fontsize=12, fontweight='bold')
        ax_cost.grid(True, alpha=0.3)
        
        if np.max(costs) / np.min(costs) > 10:
            ax_cost.set_yscale('log')
        
        ax_cost.set_xlim(-0.5, len(trials) - 0.5)
        
        # Annotate best
        best_idx = np.argmin(costs)
        best_cost = costs[best_idx]
        ax_cost.plot(best_idx, best_cost, 'r*', markersize=20, zorder=4)
        ax_cost.annotate(f'Best: {best_cost:.4f}', 
                        xy=(best_idx, best_cost),
                        xytext=(10, 10), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                        fontweight='bold')
        
        # ===== Plot 2-N: Parameter Evolution =====
        for idx, param_evo in enumerate(param_evolutions):
            ax = axes[idx + 1]
            
            param_values = param_evo.parameter_values
            
            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)
            
            n_dims = param_values.shape[1]
            for dim in range(n_dims):
                label = f'{param_evo.parameter_name}[{dim}]' if n_dims > 1 else param_evo.parameter_name
                ax.plot(trials, param_values[:, dim], 
                       marker='o', label=label, linewidth=2, markersize=4)
            
            # Add bounds
            if param_evo.lower_bounds is not None and param_evo.upper_bounds is not None:
                for dim in range(n_dims):
                    ax.axhline(param_evo.lower_bounds[dim], 
                             color=self.COLORS['bounds'], linestyle='--', 
                             alpha=0.3, linewidth=1)
                    ax.axhline(param_evo.upper_bounds[dim], 
                             color=self.COLORS['bounds'], linestyle='--', 
                             alpha=0.3, linewidth=1)
            
            ax.set_xlabel('Trial', fontsize=10)
            ylabel = 'Parameter Value'
            if param_evo.units:
                ylabel += f' ({param_evo.units})'
            ax.set_ylabel(ylabel, fontsize=10)
            
            title = f'{param_evo.class_name}: {param_evo.parameter_name}'
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
            ax.set_xlim(-0.5, len(trials) - 0.5)
        
        fig.subplots_adjust(left=0.1, right=0.95, top=0.97, bottom=0.05, hspace=0.4)
        
        self._save_and_show(fig, save_path, show)
        return fig
    
    def plot_parameter_vs_cost_grid(self,
                                   param_evolutions: List[ParameterEvolution],
                                   save_path: Optional[str] = None,
                                   show: bool = False) -> plt.Figure:
        """Grid of parameter values vs cost (dual y-axes)."""
        n_params = len(param_evolutions)
        n_cols = 2
        n_rows = (n_params + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=self.figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('Parameter Evolution vs Cost', fontsize=16, fontweight='bold')
        
        for idx, param_evo in enumerate(param_evolutions):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            trials = param_evo.trial_numbers
            costs = param_evo.costs
            param_values = param_evo.parameter_values
            
            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)
            
            ax_twin = ax.twinx()
            
            n_dims = param_values.shape[1]
            for dim in range(n_dims):
                label = f'[{dim}]' if n_dims > 1 else param_evo.parameter_name
                ax.plot(trials, param_values[:, dim], 
                       color=self.COLORS['param'], linewidth=2, 
                       marker='o', markersize=3, label=label, alpha=0.8)
            
            ax_twin.plot(trials, costs, color=self.COLORS['cost'],
                        linewidth=2, marker='s', markersize=3, alpha=0.7)
            
            best_idx = np.argmin(costs)
            ax_twin.scatter([trials[best_idx]], [costs[best_idx]],
                          color='red', s=100, marker='*', zorder=5)
            
            param_label = param_evo.parameter_name
            if param_evo.units:
                param_label += f' ({param_evo.units})'
            ax.set_ylabel(param_label, fontsize=9, color=self.COLORS['param'])
            ax_twin.set_ylabel('Cost', fontsize=9, color=self.COLORS['cost'])
            ax.set_xlabel('Trial', fontsize=9)
            
            ax.tick_params(axis='y', labelsize=8, labelcolor=self.COLORS['param'])
            ax_twin.tick_params(axis='y', labelsize=8, labelcolor=self.COLORS['cost'])
            ax.grid(True, alpha=0.3)
            
            if n_dims > 1:
                ax.legend(fontsize=8, loc='upper left')
            
            title = f'{param_evo.class_name}.{param_evo.parameter_name}'
            ax.set_title(title, fontsize=10, fontweight='bold')
        
        for idx in range(n_params, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            fig.delaxes(axes[row, col])
        
        plt.tight_layout()
        self._save_and_show(fig, save_path, show)
        return fig

    def plot_cost_overview(self,
                           costs: np.ndarray,
                           save_path: Optional[str] = None,
                           show: bool = False) -> plt.Figure:
        """Standalone cost convergence plot."""
        fig, ax = plt.subplots(figsize=(self.figsize[0], 4))

        trials = np.arange(len(costs))

        if len(trials) > 1:
            points = np.array([trials, costs]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            colors_gradient = np.linspace(0, 1, len(trials) - 1)
            lc = LineCollection(segments, cmap='plasma', linewidths=3)
            lc.set_array(colors_gradient)
            ax.add_collection(lc)

        ax.scatter(trials, costs, c=np.linspace(0, 1, len(trials)),
                   cmap='plasma', s=50, zorder=3, edgecolors='black', linewidths=1)

        ax.set_xlabel('Trial', fontsize=11, fontweight='bold')
        ax.set_ylabel('Cost (Weighted RMSE)', fontsize=11, fontweight='bold')
        ax.set_title('Cost Convergence', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        if np.max(costs) / np.min(costs) > 10:
            ax.set_yscale('log')

        ax.set_xlim(-0.5, len(trials) - 0.5)

        best_idx = np.argmin(costs)
        best_cost = costs[best_idx]
        ax.plot(best_idx, best_cost, 'r*', markersize=20, zorder=4)
        ax.annotate(f'Best: {best_cost:.4f}',
                    xy=(best_idx, best_cost),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                    fontweight='bold')

        fig.subplots_adjust(left=0.1, right=0.95, top=0.92, bottom=0.12)
        self._save_and_show(fig, save_path, show)
        return fig

    def plot_parameter_evolution_only(self,
                                      param_evolutions: List[ParameterEvolution],
                                      save_path: Optional[str] = None,
                                      show: bool = False) -> plt.Figure:
        """Parameter evolution plots without the cost subplot."""
        n_params = len(param_evolutions)

        fig, axes = plt.subplots(n_params, 1, figsize=(self.figsize[0], 4 * n_params))

        if n_params == 1:
            axes = [axes]

        for idx, param_evo in enumerate(param_evolutions):
            ax = axes[idx]
            trials = param_evo.trial_numbers
            param_values = param_evo.parameter_values

            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)

            n_dims = param_values.shape[1]
            for dim in range(n_dims):
                label = f'{param_evo.parameter_name}[{dim}]' if n_dims > 1 else param_evo.parameter_name
                ax.plot(trials, param_values[:, dim],
                        marker='o', label=label, linewidth=2, markersize=4)

            if param_evo.lower_bounds is not None and param_evo.upper_bounds is not None:
                for dim in range(n_dims):
                    ax.axhline(param_evo.lower_bounds[dim],
                               color=self.COLORS['bounds'], linestyle='--', alpha=0.3, linewidth=1)
                    ax.axhline(param_evo.upper_bounds[dim],
                               color=self.COLORS['bounds'], linestyle='--', alpha=0.3, linewidth=1)

            ax.set_xlabel('Trial', fontsize=10)
            ylabel = 'Parameter Value'
            if param_evo.units:
                ylabel += f' ({param_evo.units})'
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f'{param_evo.class_name}: {param_evo.parameter_name}',
                         fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=9)
            ax.set_xlim(-0.5, len(trials) - 0.5)

        fig.subplots_adjust(left=0.1, right=0.95, top=0.97, bottom=0.05, hspace=0.4)
        self._save_and_show(fig, save_path, show)
        return fig

    def _save_and_show(self, fig: plt.Figure, save_path: Optional[str], show: bool):
        """Helper to save and/or show figure."""
        if save_path:
            fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close(fig)


# Convenience functions
def quick_trajectory_plot(time: np.ndarray,
                         simulated: np.ndarray,
                         reference: np.ndarray,
                         name: str,
                         units: str = "",
                         save_path: Optional[str] = None) -> plt.Figure:
    """Quick trajectory comparison plot."""
    traj = TrajectoryData(time, simulated, reference, name, units)
    plotter = TrajectoryPlotter()
    return plotter.plot_trajectory_comparison(traj, save_path=save_path)


def quick_multi_plot(time: np.ndarray,
                     data_dict: Dict[str, Tuple[np.ndarray, np.ndarray, str]],
                     save_path: Optional[str] = None) -> plt.Figure:
    """
    Quick multi-trajectory plot.
    
    Parameters:
    -----------
    time : np.ndarray
        Time array
    data_dict : Dict[str, Tuple[simulated, reference, units]]
        Dictionary mapping names to (simulated, reference, units) tuples
    save_path : Optional[str]
        Path to save figure
    """
    trajectories = [
        TrajectoryData(time, sim, ref, name, units)
        for name, (sim, ref, units) in data_dict.items()
    ]
    plotter = TrajectoryPlotter()
    return plotter.plot_multi_trajectory(trajectories, save_path=save_path)


# Convenience function
def plot_optimization_parameter_evolution(result,
                                         class_parameter_sets: List,
                                         save_folder: Optional[str] = None,
                                         show: bool = False) -> None:
    """
    Create all parameter evolution plots from optimization result.
    
    Parameters:
    -----------
    result : OptimizationResult
        Optimization result object with cost_history and param_history
    class_parameter_sets : List[ClassParameterSet]
        Parameter set definitions with parameters list
    save_folder : Optional[str]
        Folder to save plots
    show : bool
        Whether to display plots
    """
    if save_folder:
        Path(save_folder).mkdir(parents=True, exist_ok=True)
    
    param_evolutions = []
    trial_numbers = np.arange(len(result.cost_history))
    costs = np.array(result.cost_history)

    # ── use all_params (not param_history) ───────────────────
    param_history = result.all_params   # ← fix here
    
    for param_set in class_parameter_sets:
        for param in param_set.parameters:
            param_values = []
            for trial_params in param_history:
                values = trial_params[param_set.class_name][param.name]
                if hasattr(values, '__len__'):
                    param_values.append(np.atleast_1d(values))
                else:
                    param_values.append(np.array([values]))
            
            param_values = np.array(param_values)
            
            param_evo = ParameterEvolution(
                trial_numbers=trial_numbers,
                parameter_values=param_values,
                parameter_name=param.name,
                class_name=param_set.class_name,
                costs=costs,
                lower_bounds=np.atleast_1d(param.lower),
                upper_bounds=np.atleast_1d(param.upper),
                units=getattr(param, 'units', '')
            )
            param_evolutions.append(param_evo)
    
    plotter = ParameterEvolutionPlotter()

    if save_folder:
        save_path = str(Path(save_folder) / "cost_convergence.svg")
    else:
        save_path = None
    plotter.plot_cost_overview(costs, save_path=save_path, show=show)

    if save_folder:
        save_path = str(Path(save_folder) / "parameter_evolution.svg")
    else:
        save_path = None
    plotter.plot_parameter_evolution_only(param_evolutions,
                                          save_path=save_path, show=show)

    if save_folder:
        save_path = str(Path(save_folder) / "parameters_vs_cost_grid.svg")
    else:
        save_path = None
    plotter.plot_parameter_vs_cost_grid(param_evolutions,
                                        save_path=save_path, show=show)

    print(f"\n✓ Generated parameter evolution plots for {len(param_evolutions)} parameters")