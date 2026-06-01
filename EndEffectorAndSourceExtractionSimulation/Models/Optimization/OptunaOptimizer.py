import optuna
import numpy as np
from typing import Dict, List, Optional
from Models.Optimization.ContactParameterSet import ClassParameterSet


class OptunaOptimizer:
    """Handles Optuna-based optimization (Random / TPE / CMA-ES with warm start)."""

    def __init__(self, objective_function, class_parameter_sets: List[ClassParameterSet]):
        self.objective_function = objective_function
        self.class_parameter_sets = class_parameter_sets

    # ------------------------------------------------------------------
    # PARAMETER HANDLING
    # ------------------------------------------------------------------

    def create_trial_params(self, trial: optuna.Trial) -> Dict[str, Dict[str, np.ndarray]]:
        """Create hierarchical parameter dictionary from Optuna trial."""
        param_values = {}

        for param_set in self.class_parameter_sets:
            class_name = param_set.class_name
            param_values[class_name] = {}

            for param in param_set.parameters:
                if param.dimension == 1:
                    value = trial.suggest_float(
                        f"{class_name}.{param.name}",
                        param.lower[0],
                        param.upper[0]
                    )
                    param_values[class_name][param.name] = np.array([value])
                else:
                    values = []
                    for i in range(param.dimension):
                        value = trial.suggest_float(
                            f"{class_name}.{param.name}[{i}]",
                            param.lower[i],
                            param.upper[i]
                        )
                        values.append(value)
                    param_values[class_name][param.name] = np.array(values)

        return param_values

    # ------------------------------------------------------------------
    # CMA-ES HELPERS
    # ------------------------------------------------------------------

    def _flatten_params(self, params: Dict[str, Dict[str, np.ndarray]]) -> np.ndarray:
        """
        Flatten hierarchical params into a 1D vector for CMA-ES.
        ORDER MUST MATCH create_trial_params().
        """
        flat = []

        for param_set in self.class_parameter_sets:
            class_name = param_set.class_name
            class_params = params[class_name]

            for param in param_set.parameters:
                values = class_params[param.name]
                if isinstance(values, np.ndarray):
                    flat.extend(values.tolist())
                else:
                    flat.append(float(values))

        return np.array(flat, dtype=float)

    def _get_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return flattened lower and upper bounds."""
        lower, upper = [], []

        for param_set in self.class_parameter_sets:
            for param in param_set.parameters:
                lower.extend(param.lower)
                upper.extend(param.upper)

        return np.array(lower, dtype=float), np.array(upper, dtype=float)

    # ------------------------------------------------------------------
    # OPTIMIZATION
    # ------------------------------------------------------------------

    def optimize(
        self,
        n_trials: int = 100,
        sampler: str = "cmaes",
        verbose: bool = True,
        initial_params: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    ) -> optuna.Study:
        """
        Run Optuna optimization.

        Parameters
        ----------
        n_trials : int
            Number of evaluations
        sampler : str
            'random', 'tpe', or 'cmaes'
        verbose : bool
            Print progress
        initial_params : dict or None
            Warm-start parameters for CMA-ES
        """

        # -----------------------------
        # Sampler selection
        # -----------------------------

        if sampler == "random":
            sampler_obj = optuna.samplers.RandomSampler()

        elif sampler == "tpe":
            sampler_obj = optuna.samplers.TPESampler()

        elif sampler == "cmaes":
            if initial_params is not None:
                x0 = self._flatten_params(initial_params)
                lower, upper = self._get_bounds()

                # Conservative initial step size
                sigma0 = 0.2 * np.mean(upper - lower)

                sampler_obj = optuna.samplers.CmaEsSampler(
                    x0=x0,
                    sigma0=sigma0
                )

                if verbose:
                    print("✓ CMA-ES warm-start enabled")
                    print(f"  • Dimensions : {len(x0)}")
                    print(f"  • Sigma₀     : {sigma0:.6f}")

            else:
                sampler_obj = optuna.samplers.CmaEsSampler()

        else:
            raise ValueError(f"Unknown sampler: {sampler}")

        # -----------------------------
        # Create study
        # -----------------------------

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler_obj,
            study_name="contact_parameter_optimization"
        )

        if verbose:
            print(f"Starting optimization:")
            print(f"  • Sampler : {sampler}")
            print(f"  • Trials  : {n_trials}")

        # -----------------------------
        # Run optimization
        # -----------------------------

        if initial_params is not None:
            study.enqueue_trial(initial_params)

        study.optimize(
            self.objective_function,
            n_trials=n_trials,
            show_progress_bar=verbose
        )

        return study
