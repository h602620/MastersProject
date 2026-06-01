from pathlib import Path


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
        Similar to the original plot_optimization_results but generalized.
        
        Parameters:
        -----------
        param_evolutions : List[ParameterEvolution]
            List of parameter evolution data
        costs : np.ndarray
            Cost history
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
            
        Returns:
        --------
        fig : plt.Figure
            Figure object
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
        
        # Formatting
        ax_cost.set_xlabel('Trial', fontsize=11, fontweight='bold')
        ax_cost.set_ylabel('Cost (Weighted RMSE)', fontsize=11, fontweight='bold')
        ax_cost.set_title('Cost Convergence', fontsize=12, fontweight='bold')
        ax_cost.grid(True, alpha=0.3)
        
        # Set y-scale to log if cost varies significantly
        if np.max(costs) / np.min(costs) > 10:
            ax_cost.set_yscale('log')
        
        # Set reasonable x-limits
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
            
            # Ensure 2D array
            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)
            
            # Plot each dimension
            n_dims = param_values.shape[1]
            for dim in range(n_dims):
                label = f'{param_evo.parameter_name}[{dim}]' if n_dims > 1 else param_evo.parameter_name
                ax.plot(trials, param_values[:, dim], 
                       marker='o', label=label, linewidth=2, markersize=4)
            
            # Add bounds as horizontal lines
            if param_evo.lower_bounds is not None and param_evo.upper_bounds is not None:
                for dim in range(n_dims):
                    ax.axhline(param_evo.lower_bounds[dim], 
                             color=self.COLORS['bounds'], linestyle='--', 
                             alpha=0.3, linewidth=1)
                    ax.axhline(param_evo.upper_bounds[dim], 
                             color=self.COLORS['bounds'], linestyle='--', 
                             alpha=0.3, linewidth=1)
            
            # Formatting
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
        
        # Adjust spacing
        fig.subplots_adjust(left=0.1, right=0.95, top=0.97, bottom=0.05, hspace=0.4)
        
        self._save_and_show(fig, save_path, show)
        return fig
    
    def plot_parameter_vs_cost_grid(self,
                                   param_evolutions: List[ParameterEvolution],
                                   save_path: Optional[str] = None,
                                   show: bool = False) -> plt.Figure:
        """
        Grid of parameter values vs cost (dual y-axes).
        
        Parameters:
        -----------
        param_evolutions : List[ParameterEvolution]
            List of parameter evolution data
        save_path : Optional[str]
            Path to save figure
        show : bool
            Whether to display figure
        """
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
            
            # Ensure 2D
            if param_values.ndim == 1:
                param_values = param_values.reshape(-1, 1)
            
            # Create twin axis for cost
            ax_twin = ax.twinx()
            
            # Plot parameters on primary axis
            n_dims = param_values.shape[1]
            for dim in range(n_dims):
                label = f'[{dim}]' if n_dims > 1 else param_evo.parameter_name
                ax.plot(trials, param_values[:, dim], 
                       color=self.COLORS['param'], linewidth=2, 
                       marker='o', markersize=3, label=label, alpha=0.8)
            
            # Plot cost on secondary axis
            ax_twin.plot(trials, costs, color=self.COLORS['cost'],
                        linewidth=2, marker='s', markersize=3, alpha=0.7)
            
            # Mark best trial
            best_idx = np.argmin(costs)
            ax_twin.scatter([trials[best_idx]], [costs[best_idx]],
                          color='red', s=100, marker='*', zorder=5)
            
            # Labels
            param_label = param_evo.parameter_name
            if param_evo.units:
                param_label += f' ({param_evo.units})'
            ax.set_ylabel(param_label, fontsize=9, color=self.COLORS['param'])
            ax_twin.set_ylabel('Cost', fontsize=9, color=self.COLORS['cost'])
            ax.set_xlabel('Trial', fontsize=9)
            
            # Styling
            ax.tick_params(axis='y', labelsize=8, labelcolor=self.COLORS['param'])
            ax_twin.tick_params(axis='y', labelsize=8, labelcolor=self.COLORS['cost'])
            ax.grid(True, alpha=0.3)
            
            if n_dims > 1:
                ax.legend(fontsize=8, loc='upper left')
            
            title = f'{param_evo.class_name}.{param_evo.parameter_name}'
            ax.set_title(title, fontsize=10, fontweight='bold')
        
        # Hide unused subplots
        for idx in range(n_params, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            fig.delaxes(axes[row, col])
        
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
    
    # Extract parameter evolutions
    param_evolutions = []
    trial_numbers = np.arange(len(result.cost_history))
    costs = np.array(result.cost_history)
    
    for param_set in class_parameter_sets:
        for param in param_set.parameters:
            # Extract values for this parameter across all trials
            param_values = []
            for trial_params in result.param_history:
                values = trial_params[param_set.class_name][param.name]
                param_values.append(values)
            
            param_values = np.array(param_values)
            
            param_evo = ParameterEvolution(
                trial_numbers=trial_numbers,
                parameter_values=param_values,
                parameter_name=param.name,
                class_name=param_set.class_name,
                costs=costs,
                lower_bounds=param.lower,
                upper_bounds=param.upper,
                units=getattr(param, 'units', '')
            )
            param_evolutions.append(param_evo)
    
    # Create plotter
    plotter = ParameterEvolutionPlotter()
    
    # 1. Overview plot (like original plot_optimization_results)
    if save_folder:
        save_path = str(Path(save_folder) / "optimization_overview.png")
    else:
        save_path = None
    plotter.plot_optimization_overview(param_evolutions, costs, 
                                      save_path=save_path, show=show)
    
    # 2. Grid plot with dual y-axes
    if save_folder:
        save_path = str(Path(save_folder) / "parameters_vs_cost_grid.png")
    else:
        save_path = None
    plotter.plot_parameter_vs_cost_grid(param_evolutions, 
                                       save_path=save_path, show=show)
    
    print(f"\n✓ Generated {len(param_evolutions)} parameter evolution plots")