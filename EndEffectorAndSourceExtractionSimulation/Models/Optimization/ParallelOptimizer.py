import numpy as np
import multiprocessing as mp
from typing import Callable, List, Tuple, Dict
from Models.Optimization.ContactParameterSet import ClassParameterSet
import cma
def _worker_run_trial(args):
    """
    Top-level picklable worker function.
    Reconstructs SimulationRunner inside each worker process.
    """
    trial_idx, param_values, worker_config = args
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent.parent))
        
        from Models.Optimization.ModelLoader import ModelLoader
        from Models.Optimization.SimulationRunner import SimulationRunner
        from Models.Optimization.SimulationStabilityChecker import SimulationStabilityChecker
        
        # Reconstruct components inside worker
        model_loader = ModelLoader(
            xml_path=worker_config['xml_path'],
            class_parameter_sets=worker_config['class_parameter_sets']
        )
        
        stability_checker = SimulationStabilityChecker(
            **worker_config['stability_checker_kwargs']
        )
        
        simulation_runner = SimulationRunner(
            model_loader=model_loader,
            trajectory_df=worker_config['trajectory_df'],
            actuator_mapping=worker_config['actuator_mapping'],
            stability_checker=stability_checker,
            enable_live_plot=False,
            enable_viewer=False,
        )
        
        results = simulation_runner.run(param_values)
        
        (time_history, pos_errors, rot_errors, pos_actual, pos_ref,
         rot_actual, rot_ref, gain_data, control_data,
         source_rot_y, source_rot_y_errors) = results
        
        # Compute cost
        weights = worker_config['cost_weights']
        pos_rmse    = float(np.sqrt(np.mean(pos_errors**2)))
        rot_rmse    = float(np.sqrt(np.mean(rot_errors**2)))
        pos_max     = float(np.max(np.abs(pos_errors)))
        rot_max     = float(np.max(np.abs(rot_errors)))
        source_rmse = float(np.sqrt(np.mean(source_rot_y_errors**2))) if len(source_rot_y_errors) > 0 else 0.0
        source_max  = float(np.max(np.abs(source_rot_y_errors)))      if len(source_rot_y_errors) > 0 else 0.0
        
        cost = (weights.get('pos_rmse',    0) * pos_rmse    +
                weights.get('rot_rmse',    0) * rot_rmse    +
                weights.get('pos_max',     0) * pos_max     +
                weights.get('rot_max',     0) * rot_max     +
                weights.get('source_rmse', 0) * source_rmse +
                weights.get('source_max',  0) * source_max)
        
        # Check min steps
        min_steps = worker_config['min_required_steps']
        if len(pos_errors) < min_steps:
            return (trial_idx, 1e7, param_values, 'incomplete', f'only_{len(pos_errors)}_steps', None)
        
        return (trial_idx, cost, param_values, 'success', 'completed', None)
    
    except Exception as e:
        return (trial_idx, 1e7, param_values, f'error_{type(e).__name__}', str(e)[:200], None)


class ParallelOptimizer:
    """Handles parallel CMA-ES optimization (falls back to random search if cma not installed)."""

    def __init__(self,
                 evaluation_function: Callable,
                 class_parameter_sets: List[ClassParameterSet]):
        """
        Initialize parallel optimizer.
        
        Parameters:
        -----------
        evaluation_function : Callable
            Function that evaluates a single trial: (trial_idx, params) -> result
        class_parameter_sets : List[ClassParameterSet]
            Parameter sets defining search space
        """
        self.evaluation_function = evaluation_function
        self.class_parameter_sets = class_parameter_sets
    
    def generate_random_params(self, n_trials: int) -> List[Tuple[int, Dict]]:
        """
        Generate random parameter sets for parallel evaluation.
        
        Parameters:
        -----------
        n_trials : int
            Number of random trials to generate
            
        Returns:
        --------
        List[Tuple[int, Dict]]
            List of (trial_idx, param_dict) tuples
        """
        param_sets = []
        
        for trial_idx in range(n_trials):
            # Create random parameters for this trial
            param_values = {}
            
            for param_set in self.class_parameter_sets:
                class_name = param_set.class_name
                param_values[class_name] = {}
                
                for param in param_set.parameters:
                    # Generate random values within bounds
                    if param.dimension == 1:
                        value = np.random.uniform(param.lower[0], param.upper[0])
                        param_values[class_name][param.name] = np.array([value])
                    else:
                        values = np.random.uniform(param.lower, param.upper)
                        param_values[class_name][param.name] = values
            
            param_sets.append((trial_idx, param_values))
        
        return param_sets
    
    def _get_flat_bounds_and_initial(self):
        """Return (lower, upper, initial) as flat numpy arrays and a key list for unflattening."""
        lower, upper, initial, keys = [], [], [], []
        for ps in self.class_parameter_sets:
            for p in ps.parameters:
                for i in range(p.dimension):
                    lower.append(p.lower[i])
                    upper.append(p.upper[i])
                    initial.append(p.initial[i] if len(p.initial) > i else
                                   (p.lower[i] + p.upper[i]) / 2.0)
                    keys.append((ps.class_name, p.name, i, p.dimension))
        return np.array(lower), np.array(upper), np.array(initial), keys

    def _unflatten_params(self, flat: np.ndarray, keys) -> Dict:
        param_values = {}
        # collect per-(class, name)
        collected: Dict[Tuple, List] = {}
        for idx, (cls, name, i, dim) in enumerate(keys):
            collected.setdefault((cls, name, dim), []).append(float(flat[idx]))
        for (cls, name, dim), vals in collected.items():
            param_values.setdefault(cls, {})[name] = np.array(vals)
        return param_values

    def optimize(self, n_trials: int = 100, n_workers: int = None, verbose: bool = True):
        import multiprocessing as mp
        import numpy as np

        if n_workers is None:
            n_workers = mp.cpu_count() - 1

        lower, upper, initial, keys = self._get_flat_bounds_and_initial()
        n_dim = len(lower)
        span  = upper - lower

        # CMA-ES population size: at least n_workers, never less than CMA default
        popsize = max(n_workers, 4 + int(3 * np.log(max(n_dim, 1))))

        worker_config = {
            'xml_path':                 self.xml_path,
            'class_parameter_sets':     self.class_parameter_sets,
            'trajectory_df':            self.trajectory_df,
            'actuator_mapping':         self.actuator_mapping,
            'cost_weights':             self.cost_weights,
            'min_required_steps':       self.min_required_steps,
            'stability_checker_kwargs': self.stability_checker_kwargs,
        }

        try:
           

            # Work in normalised [0,1] space so sigma is meaningful
            x0_norm    = np.clip((initial - lower) / (span + 1e-12), 0.0, 1.0)
            sigma0     = 0.3   # covers ~60 % of the unit range initially

            es = cma.CMAEvolutionStrategy(
                x0_norm,
                sigma0,
                {
                    'bounds':   [0.0, 1.0],
                    'popsize':  popsize,
                    'maxiter':  max(1, n_trials // popsize),
                    'verbose':  1 if verbose else -9,
                    'tolx':     1e-4,
                    'tolfun':   1e-4,
                }
            )

            print(f"\n{'='*60}")
            print("PARALLEL CMA-ES OPTIMIZATION")
            print(f"{'='*60}")
            print(f"  • Trials:   {n_trials}  (≈ {max(1, n_trials // popsize)} generations × {popsize})")
            print(f"  • Workers:  {n_workers}")
            print(f"  • Dims:     {n_dim}")

            all_results, all_param_sets = [], []
            trial_idx = 0

            while not es.stop() and trial_idx < n_trials:
                solutions_norm = es.ask()   # list of popsize vectors in [0,1]

                # Unscale to original bounds
                solutions = [lower + s * span for s in solutions_norm]
                batch_params = [self._unflatten_params(sol, keys) for sol in solutions]

                work_items = [
                    (trial_idx + i, params, worker_config)
                    for i, params in enumerate(batch_params)
                ]

                with mp.Pool(processes=n_workers) as pool:
                    batch_results = list(pool.map(_worker_run_trial, work_items))

                costs = [r[1] for r in batch_results]   # 1e6 for failed trials
                es.tell(solutions_norm, costs)

                if verbose:
                    best_gen = min(costs)
                    print(f"  Gen {es.result.iterations:3d} | "
                          f"best this gen: {best_gen:.2f} | "
                          f"sigma: {es.sigma:.4f} | "
                          f"trials: {trial_idx + len(batch_params)}/{n_trials}")

                all_results.extend(batch_results)
                all_param_sets.extend(
                    [(trial_idx + i, p) for i, p in enumerate(batch_params)]
                )
                trial_idx += len(batch_params)

            print(f"\n✓ CMA-ES finished after {trial_idx} evaluations")
            return all_results, all_param_sets

        except ImportError:
            print("⚠  'cma' package not found — falling back to random search.")
            print("   Install with: pip install cma")
            print(f"\n{'='*60}")
            print("PARALLEL RANDOM SEARCH OPTIMIZATION")
            print(f"{'='*60}")
            print(f"  • Trials:  {n_trials}")
            print(f"  • Workers: {n_workers}")

            param_sets = self.generate_random_params(n_trials)
            work_items = [(i, p, worker_config) for i, p in param_sets]

            results = []
            with mp.Pool(processes=n_workers) as pool:
                for i, result in enumerate(pool.imap(_worker_run_trial, work_items)):
                    results.append(result)
                    if verbose and (i + 1) % max(1, n_trials // 10) == 0:
                        print(f"  Progress: {i+1}/{n_trials} ({(i+1)/n_trials*100:.0f}%)")

            return results, param_sets
    
    def __init__(self,
                 xml_path: str,
                 trajectory_df,
                 actuator_mapping: Dict,
                 class_parameter_sets: List,
                 cost_weights: Dict,
                 min_required_steps: int,
                 stability_checker_kwargs: Dict):
        """Store only picklable data — no MuJoCo/matplotlib objects."""
        self.xml_path                 = xml_path
        self.trajectory_df            = trajectory_df
        self.actuator_mapping         = actuator_mapping
        self.class_parameter_sets     = class_parameter_sets
        self.cost_weights             = cost_weights
        self.min_required_steps       = min_required_steps
        self.stability_checker_kwargs = stability_checker_kwargs
