import json
import numpy as np
from pathlib import Path
from typing import Dict, List

class OptimizationResult:
    """Container for optimization results."""
    
    def __init__(self,
                 best_params: Dict[str, dict],
                 best_cost: float,
                 cost_history: List[float],
                 all_params: List[Dict[str, dict]],
                 instability_stats: Dict[str, int]):
        self.best_params = best_params
        self.best_cost = best_cost
        self.cost_history = cost_history
        self.all_params = all_params
        self.instability_stats = instability_stats

    @property
    def param_history(self):
        """Alias for all_params — used by GeneralizedOptimizationPlots."""
        return self.all_params
    
    
    def save_to_json(self, filepath: str):
        """Save results to JSON file."""
        # Convert numpy arrays to lists for JSON serialization
        best_params_serializable = {}
        for class_name, params in self.best_params.items():
            best_params_serializable[class_name] = {}
            for param_name, value in params.items():
                if isinstance(value, np.ndarray):
                    best_params_serializable[class_name][param_name] = value.tolist()
                else:
                    best_params_serializable[class_name][param_name] = float(value)
        
        # *** FIX: Handle empty cost_history ***
        if len(self.cost_history) > 0:
            best_trial_index = int(np.argmin(self.cost_history))
            cost_statistics = {
                'min': float(np.min(self.cost_history)),
                'max': float(np.max(self.cost_history)),
                'mean': float(np.mean(self.cost_history)),
                'std': float(np.std(self.cost_history)),
                'median': float(np.median(self.cost_history))
            }
        else:
            best_trial_index = -1
            cost_statistics = {
                'min': float('inf'),
                'max': float('inf'),
                'mean': float('inf'),
                'std': 0.0,
                'median': float('inf')
            }
        
        result_dict = {
            'best_cost': float(self.best_cost),
            'best_trial_index': best_trial_index,
            'best_params': best_params_serializable,
            'cost_history': [float(c) for c in self.cost_history],
            'n_trials': len(self.cost_history),
            'cost_statistics': cost_statistics,
            'instability_stats': {k: int(v) for k, v in self.instability_stats.items()},
            'success_rate': self._compute_success_rate()
        }
        
        with open(filepath, 'w') as f:
            json.dump(result_dict, f, indent=2)
        
        print(f"✓ Saved optimization results to {filepath}")
    
    def _compute_success_rate(self) -> float:
        """Compute fraction of successful trials."""
        if self.instability_stats.get('total_evaluations', 0) == 0:
            return 0.0
        
        total_unstable = self.instability_stats.get('total_unstable', 0)
        total_evals = self.instability_stats.get('total_evaluations', 0)
        
        return float(total_evals - total_unstable) / total_evals
    
    @classmethod
    def load_from_json(cls, filepath: str) -> 'OptimizationResult':
        """Load results from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Convert lists back to numpy arrays
        best_params = {}
        for class_name, params in data['best_params'].items():
            best_params[class_name] = {}
            for param_name, value in params.items():
                if isinstance(value, list):
                    best_params[class_name][param_name] = np.array(value)
                else:
                    best_params[class_name][param_name] = value
        
        return cls(
            best_params=best_params,
            best_cost=data['best_cost'],
            cost_history=data['cost_history'],
            all_params=[],  # Not saved to JSON
            instability_stats=data['instability_stats']
        )

    def save_param_evolution_json(self, filepath: str):
        """Save full parameter evolution (all trials) to a JSON file."""
        def _serialize(val):
            if isinstance(val, np.ndarray):
                return val.tolist()
            return float(val)

        trials = []
        for i, (cost, params) in enumerate(zip(self.cost_history, self.all_params)):
            serialized_params = {
                cls: {name: _serialize(v) for name, v in p.items()}
                for cls, p in params.items()
            }
            trials.append({
                'trial': i,
                'cost': float(cost),
                'params': serialized_params,
            })

        data = {
            'n_trials': len(trials),
            'best_cost': float(self.best_cost),
            'best_trial': int(np.argmin(self.cost_history)) if self.cost_history else -1,
            'trials': trials,
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"✓ Saved parameter evolution ({len(trials)} trials) to {filepath}")
