import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import multiprocessing as mp
import os
import matplotlib
import matplotlib.pyplot as plt
import traceback
import optuna
import json
sys.path.append(str(Path(__file__).parent.parent.parent))

from Models.Optimization.ContactParameterSet import ClassParameterSet
from Models.Optimization.OptimizationResult import OptimizationResult
from Models.Optimization.SimulationStabilityChecker import SimulationStabilityChecker
from Models.Optimization.ModelLoader import ModelLoader
from Models.Optimization.SimulationRunner import SimulationRunner
from Models.Optimization.OptunaOptimizer import OptunaOptimizer
from Models.Optimization.ParallelOptimizer import ParallelOptimizer
from Models.Plotters.OptimizationPlots import (
    plot_combined_results,
    plot_cost_breakdown,
    plot_gain_schedule,
    plot_controller_usage,
    plot_optimization_results
)
import optuna

class ContactParameterOptimizer:
    """
    Main optimizer class - now uses modular sub-components.
    """
    
    def __init__(self,
                 xml_path: str,
                 trajectory_df,
                 actuator_mapping: Dict[str, str],
                 class_parameter_sets: List[ClassParameterSet],
                 stability_checker: Optional[SimulationStabilityChecker] = None,
                 enable_live_plot: bool = False,
                 enable_viewer: bool = False,
                 viewer_interval: int = 10,
                 cost_weights: Optional[Dict[str, float]] = None,
                 save_trial_plots: bool = True,
                 plots_output_dir: str = "optimization_plots",
                 stepsize: float = 0.001,
                 enable_pruning: bool = True,
                 pruning_warmup: int = 10,
                 pruning_interval: int = 1):
        """
        Initialize optimizer.
        
        Parameters:
        -----------
        xml_path : str
            Path to MuJoCo XML file
        trajectory_df : pd.DataFrame
            Trajectory data
        actuator_mapping : Dict[str, str]
            Maps actuator names to DataFrame columns
        class_parameter_sets : List[ClassParameterSet]
            Parameter sets to optimize
        stability_checker : SimulationStabilityChecker
            Stability checker instance
        enable_live_plot : bool
            Show live matplotlib plot
        enable_viewer : bool
            Show MuJoCo viewer
        viewer_interval : int
            Viewer update interval
        cost_weights : Dict[str, float]
            Cost function weights
        save_trial_plots : bool
            Save plots for each trial
        plots_output_dir : str
            Directory to save plots
        stepsize : float
            Simulation step size (seconds)
        enable_pruning : bool
            Enable pruning of trials
        pruning_warmup : int
            Number of warmup steps
        pruning_interval : int
            Interval steps for pruning
        """
        self.xml_path = xml_path
        self.trajectory_df = trajectory_df
        self.actuator_mapping = actuator_mapping
        self.class_parameter_sets = class_parameter_sets
        self.enable_live_plot = enable_live_plot
        self.enable_viewer = enable_viewer
        self.viewer_interval = viewer_interval
        self.stepsize = stepsize
        self.enable_pruning = enable_pruning
        self.pruning_warmup = pruning_warmup
        self.pruning_interval = pruning_interval
        
        # Cost weights
        self.cost_weights = cost_weights or {
            'pos_rmse': 1000.0,
            'rot_rmse': 100.0,
            'pos_max': 100.0,
            'rot_max': 10.0,
        }
        
        # Create sub-components
        self.model_loader = ModelLoader(xml_path, class_parameter_sets)
        
        self.stability_checker = stability_checker or SimulationStabilityChecker()
        
        self.simulation_runner = SimulationRunner(
            model_loader=self.model_loader,
            trajectory_df=trajectory_df,
            actuator_mapping=actuator_mapping,
            stability_checker=self.stability_checker,
            enable_live_plot=enable_live_plot,
            enable_viewer=enable_viewer,
            viewer_interval=viewer_interval
        )
        
        # Tracking
        self.best_cost = float('inf')
        self.best_params = {}
        self.cost_history = []
        self.param_history = []
        self.instability_stats = {
            'numerical': 0,
            'velocity': 0,
            'acceleration': 0,
            'contact': 0,
            'energy': 0,
            'total_unstable': 0,
            'total_evaluations': 0,
            'incomplete_trajectory': 0
        }
        
        # Plot saving configuration
        self.save_trial_plots = save_trial_plots
        self.plots_output_dir = plots_output_dir
        
        if self.save_trial_plots:
            os.makedirs(self.plots_output_dir, exist_ok=True)
            print(f"  • Saving trial plots to: {self.plots_output_dir}/")
    
    def optimize(self, n_trials: int = 100, sampler: str = 'cmaes', verbose: bool = True) -> OptimizationResult:
        """
        Run Optuna optimization.
        
        Parameters:
        -----------
        n_trials : int
            Number of optimization trials
        sampler : str
            'random', 'tpe', or 'cmaes'
        verbose : bool
            Print progress
            
        Returns:
        --------
        OptimizationResult
            Optimization results
        """
        optuna_opt = OptunaOptimizer(
            objective_function=self._objective,
            class_parameter_sets=self.class_parameter_sets
        )
        
        study = optuna_opt.optimize(n_trials, sampler, verbose)
        
        # Process results
        return self._process_optuna_results(study, verbose)
    
    def optimize_parallel(self, n_trials: int = 100, n_workers: int = None, verbose: bool = True):
        """
        Run parallel random search.
        
        Parameters:
        -----------
        n_trials : int
            Number of trials
        n_workers : int
            Number of parallel workers
        verbose : bool
            Print progress
            
        Returns:
        --------
        OptimizationResult
            Optimization results
        """
        parallel_opt = ParallelOptimizer(
            xml_path=self.xml_path,
            trajectory_df=self.trajectory_df,
            actuator_mapping=self.actuator_mapping,
            class_parameter_sets=self.class_parameter_sets,
            cost_weights=self.cost_weights,
            min_required_steps=self._get_min_required_steps(),
            stability_checker_kwargs={
                'max_velocity':     self.stability_checker.max_velocity,
                'max_acceleration': self.stability_checker.max_acceleration,
                'max_penetration':  self.stability_checker.max_penetration,
                'max_contact_force':self.stability_checker.max_contact_force,
                'max_kinetic_energy':self.stability_checker.max_kinetic_energy,
            }
        )

        results, param_sets = parallel_opt.optimize(n_trials, n_workers, verbose)
        return self._process_parallel_results(results, param_sets, verbose)

    def _objective(self, trial) -> float:
        """Objective function for Optuna."""
        self.instability_stats['total_evaluations'] += 1
        
        try:
            # Create parameters from trial
            optuna_opt = OptunaOptimizer(None, self.class_parameter_sets)
            param_values = optuna_opt.create_trial_params(trial)
            
            # Run simulation
            results = self.simulation_runner.run(param_values)
            
            # Unpack results
            (time_history, pos_errors, rot_errors, pos_actual, pos_ref,
             rot_actual, rot_ref, gain_data, control_data,
             source_rot_y, source_rot_y_errors) = results   # ← unpack index 10

            # Check if trajectory completed
            min_required_steps = self._get_min_required_steps()
            if len(pos_errors) < min_required_steps:
                self.instability_stats['incomplete_trajectory'] += 1
                return 1e6
            
            # Compute cost
            cost = self._compute_cost(pos_errors, rot_errors, control_data,
                                      source_errors=source_rot_y_errors)   # ← pass errors

            # Report and prune if needed
            if self.enable_pruning:
                trial.report(cost, step=trial.number)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        
            if self.save_trial_plots:
                trial_idx = trial.number if hasattr(trial, "number") else len(self.cost_history)
                self._save_plots_inline(
                    trial_idx=trial_idx,
                    cost=cost,
                    time_history=time_history,
                    pos_errors=pos_errors,
                    rot_errors=rot_errors,
                    pos_actual=pos_actual,
                    pos_ref=pos_ref,
                    rot_actual=rot_actual,
                    rot_ref=rot_ref,
                    gain_data=gain_data,
                    control_data=control_data,
                    param_values=param_values,
                    prefix="[Optuna]"
                )
            
            # Update best
            if cost < self.best_cost:
                self.best_cost = cost
                self.best_params = param_values.copy()
            
            # Track history
            self.cost_history.append(cost)
            self.param_history.append(param_values.copy())
            
            return cost
            
        except optuna.TrialPruned:
            # Let Optuna handle pruned trials
            raise

        except RuntimeError as e:
            # Simulation instability
            error_str = str(e)
            if 'Velocity' in error_str:
                self.instability_stats['velocity'] += 1
            elif 'Acceleration' in error_str:
                self.instability_stats['acceleration'] += 1
            elif 'Contact' in error_str or 'Penetration' in error_str:
                self.instability_stats['contact'] += 1
            elif 'Energy' in error_str or 'Kinetic' in error_str:
                self.instability_stats['energy'] += 1
            else:
                self.instability_stats['numerical'] += 1
            
            self.instability_stats['total_unstable'] += 1
            return 1e6
            
        except Exception as e:
            print(f"⚠️  Trial failed with unexpected error: {e}")
            self.instability_stats['numerical'] += 1
            self.instability_stats['total_unstable'] += 1
            return 1e6
    
    def _evaluate_single_trial(self, args: Tuple[int, Dict]) -> Tuple:
        """Evaluate single trial for parallel optimization."""
        trial_idx, param_values = args
        
        try:
            # Run simulation
            results = self.simulation_runner.run(param_values)
            
            # Unpack results
            (time_history, pos_errors, rot_errors, pos_actual, pos_ref,
             rot_actual, rot_ref, gain_data, control_data) = results
            
            # Check completion
            min_required_steps = self._get_min_required_steps()
            if len(pos_errors) < min_required_steps:
                return (trial_idx, 1e6, param_values, 'incomplete', f'only_{len(pos_errors)}_steps', None)
            
            # Compute cost
            cost = self._compute_cost(pos_errors, rot_errors, control_data)
            
            # *** CRITICAL: Return plot data instead of saving plots ***
            # Workers should NEVER call matplotlib - it causes silent failures
            plot_data = None
            if self.save_trial_plots:
                plot_data = {
                    'time_history': time_history,
                    'pos_errors': pos_errors,
                    'rot_errors': rot_errors,
                    'pos_actual': pos_actual,
                    'pos_ref': pos_ref,
                    'rot_actual': rot_actual,
                    'rot_ref': rot_ref,
                    'gain_data': gain_data,
                    'control_data': control_data
                }
            
            return (trial_idx, cost, param_values, 'success', 'completed', plot_data)
            
        except RuntimeError as e:
            # Simulation instability
            error_str = str(e)
            error_type = 'unknown'
            
            if 'Velocity' in error_str:
                error_type = 'velocity'
            elif 'Acceleration' in error_str:
                error_type = 'acceleration'
            elif 'Contact' in error_str or 'Penetration' in error_str:
                error_type = 'contact'
            elif 'Energy' in error_str or 'Kinetic' in error_str:
                error_type = 'energy'
            else:
                error_type = 'numerical'
            
            return (trial_idx, 1e6, param_values, f'unstable_{error_type}', error_str[:100], None)
            
        except Exception as e:
            error_type = type(e).__name__
            error_msg = str(e)[:200]
            
            return (trial_idx, 1e6, param_values, f'error_{error_type}', error_msg, None)
    
    def _save_plots_inline(self, trial_idx, cost, time_history, pos_errors, rot_errors,
                       pos_actual, pos_ref, rot_actual, rot_ref, gain_data,
                       control_data, param_values, prefix=""):

        # Create trial subdirectory
        trial_dir = os.path.join(self.plots_output_dir, f"trial_{trial_idx:04d}")
        os.makedirs(trial_dir, exist_ok=True)
        
        # 1. Combined results plot only
        plot_combined_results(
            time_history=time_history,
            rotation_errors=rot_errors,
            position_errors=pos_errors,
            rotation_simulation=rot_actual,
            rotation_ref=rot_ref,
            position_simulation=pos_actual,
            position_ref=pos_ref,
            save_path=os.path.join(trial_dir, f"trial_{trial_idx:04d}_tracking.png"),
            show=False
        )
        
        # ── cost breakdown removed ──

        # 2. Controller usage plot removed (no adaptive controller)
        
        # 3. Save parameters to text file
        cost_components = self._compute_cost_components(pos_errors, rot_errors, control_data)
        params_file = os.path.join(trial_dir, f"trial_{trial_idx:04d}_params.txt")
        with open(params_file, 'w') as f:
            f.write(f"Trial {trial_idx} - Cost: {cost:.6f}\n")
            f.write("="*60 + "\n\n")
            f.write("Cost Components:\n")
            f.write("-"*60 + "\n")
            f.write(f"Position RMSE:    {cost_components['pos_rmse']*1000:.4f} mm\n")
            f.write(f"Rotation RMSE:    {cost_components['rot_rmse']*1000:.4f} mrad\n")
            f.write(f"Position Max:     {cost_components['pos_max']*1000:.4f} mm\n")
            f.write(f"Rotation Max:     {cost_components['rot_max']*1000:.4f} mrad\n\n")
            f.write("Parameters:\n")
            f.write("="*60 + "\n")
            for class_name, params in param_values.items():
                f.write(f"\n{class_name}:\n")
                f.write("-"*60 + "\n")
                for param_name, values in params.items():
                    if isinstance(values, np.ndarray):
                        val_str = ', '.join([f"{v:.6f}" for v in values])
                    else:
                        val_str = f"{values:.6f}"
                    f.write(f"  {param_name:30s}: {val_str}\n")
        
        plt.close('all')
        print(f"    💾 {prefix} Saved trial {trial_idx} → {trial_dir}/")
            
    def _compute_cost_components(self, pos_errors, rot_errors, control_data=None,
                                  source_errors=None) -> Dict[str, float]:
        components = {
            'pos_rmse':    np.sqrt(np.mean(pos_errors**2)),
            'rot_rmse':    np.sqrt(np.mean(rot_errors**2)),
            'pos_max':     np.max(np.abs(pos_errors)),
            'rot_max':     np.max(np.abs(rot_errors)),
            'source_rmse': np.sqrt(np.mean(source_errors**2)) if source_errors is not None and len(source_errors) > 0 else 0.0,
            'source_max':  np.max(np.abs(source_errors))       if source_errors is not None and len(source_errors) > 0 else 0.0,
        }
        return components

    def _compute_cost(self, pos_errors, rot_errors, control_data=None,
                      source_errors=None) -> float:
        components = self._compute_cost_components(pos_errors, rot_errors, control_data, source_errors)
        cost = 0.0
        for key, value in components.items():
            if key in self.cost_weights:
                cost += self.cost_weights[key] * value
        return cost
    
    def _process_optuna_results(self, study, verbose: bool) -> OptimizationResult:
        """Process Optuna study results."""
        if verbose:
            print("\n" + "="*60)
            print("OPTIMIZATION COMPLETE")
            print("="*60)
            print("\nFinal Results:")
            
            completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            
            if len(completed_trials) == 0:
                print("⚠️  NO SUCCESSFUL TRIALS - All simulations failed!")
                print("\nInstability statistics:")
                for error_type, count in self.instability_stats.items():
                    if count > 0:
                        print(f"  • {error_type}: {count}")
                
                return OptimizationResult(
                    best_params={},
                    best_cost=float('inf'),
                    cost_history=[],
                    all_params=[],
                    instability_stats=self.instability_stats.copy()
                )
            
            print(f"  Best cost: {study.best_value:.6f}")
            print(f"  Successful trials: {len(completed_trials)}/{len(study.trials)}")
            print(f"  Best parameters:")
            for key, value in study.best_params.items():
                print(f"    • {key}: {value:.6f}")
        
        return OptimizationResult(
            best_params=self.best_params,
            best_cost=self.best_cost,
            cost_history=self.cost_history,
            all_params=self.param_history,
            instability_stats=self.instability_stats.copy()
        )
    
    def _process_parallel_results(self, results, param_sets, verbose=True):
        """Process parallel optimization results."""
        cost_history  = []
        param_history = []

        best_cost   = float('inf')
        best_params = None
        n_success   = 0

        # results is List[Tuple[trial_idx, cost, param_values, status, message, plot_data]]
        for result_tuple in results:
            trial_idx, cost, param_values, status, message, plot_data = result_tuple

            if cost is None or not np.isfinite(float(cost)):
                continue

            cost = float(cost)
            n_success += 1
            cost_history.append(cost)
            param_history.append(param_values)

            if cost < best_cost:
                best_cost   = cost
                best_params = param_values

            # Save plots in main process (workers returned data instead of saving)
            if self.save_trial_plots and plot_data is not None and status == 'success':
                self._save_plots_inline(
                    trial_idx=trial_idx,
                    cost=cost,
                    time_history=plot_data['time_history'],
                    pos_errors=plot_data['pos_errors'],
                    rot_errors=plot_data['rot_errors'],
                    pos_actual=plot_data['pos_actual'],
                    pos_ref=plot_data['pos_ref'],
                    rot_actual=plot_data['rot_actual'],
                    rot_ref=plot_data['rot_ref'],
                    gain_data=plot_data['gain_data'],
                    control_data=plot_data['control_data'],
                    param_values=param_values,
                    prefix="[Worker]"
                )

        if verbose:
            print(f"\n{'='*60}")
            print("PARALLEL OPTIMIZATION COMPLETE")
            print(f"{'='*60}")
            print(f"Successful trials: {n_success}/{len(results)}")

        if n_success == 0:
            print("Optimization failed")
            return None

        result = OptimizationResult(
            best_params=best_params,
            best_cost=best_cost,
            cost_history=cost_history,
            all_params=param_history,
            instability_stats=self.instability_stats.copy()
        )

        return result

    def save_optimized_xml(self, output_path: str):
        """Save XML with optimized parameters."""
        self.model_loader.save_optimized_xml(output_path, self.best_params, self.best_cost)
    
    def plot_optimization_results(self, result: OptimizationResult, save_path: Optional[str] = None):
        """Plot optimization results."""
        plot_optimization_results(self, result, save_path)

    def _get_min_required_steps(self) -> int:
        """
        Calculate minimum required simulation steps based on trajectory duration and stepsize.
        
        Returns:
        --------
        int
            Minimum number of steps for a complete trajectory
        """
        trajectory_duration = (self.trajectory_df['TimeSeconds'].iloc[-1] - 
                          self.trajectory_df['TimeSeconds'].iloc[0])
        min_required_steps = int(trajectory_duration / self.stepsize)
        return min_required_steps


