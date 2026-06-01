import mujoco
import mujoco.viewer
import numpy as np
import sys
from pathlib import Path
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
import tempfile
import os
from OptimizationHelpers.VisualizationHelpers import initialize_viewer, initialize_live_plots
from OptimizationPlots.LivePlotHelper import update_live_plots
from OptimizationHelpers.XMLGenerationHelpers import create_model_with_friction
from OptimizationHelpers.ControlHelpers import configure_force_control
# Add parent directories to path for imports
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from CERNTrajectoryPlanner import CERNTrajectoryPlanner
from Constants.Dataframes import df_insertion_and_extraction_force_shorter, df_joint6Rotation

# Configuration
USE_FORCE_CONTROL = True
USE_DIRECT_FORCE = True
EXECUTOR_DIR = Path(__file__).parent
N_OPTIMIZATION_CALLS = 20          # Total number of function evaluations
N_INITIAL_RANDOM_POINTS = 5        # Random samples before GP kicks in
ACQUISITION_FUNCTION = 'EI'        # Expected Improvement (can be 'EI', 'LCB', 'PI')

class ContactParameterOptimizer:
    def __init__(self, model_path='custom.xml', trajectory_df=None, use_viewer=False,
                 enabled_actuators=None, disabled_actuators=None, joint_mappings=None,
                 friction_component='spin'):  # Changed default to 'spin'
        self.model_path = model_path
        self.trajectory_df = trajectory_df
        self.optimization_history = []
        self.use_viewer = use_viewer
        self.friction_component = friction_component  # Store which component to optimize
        
        # Store actuator and joint configurations with defaults
        self.enabled_actuators = enabled_actuators or [
            ('EE_Rotary_Force_Actuator', 'Joint6Torque'),
            ('EE_Linear_Force_Actuator', 'ForceZ')
        ]
        self.disabled_actuators = disabled_actuators or [
            'EE_Linear_Actuator',
            'EE_Rotary_Actuator'
        ]
        self.joint_mappings = joint_mappings or {
            'rotary': ('EE_Rotary_Joint', 'Joint6Position'),
            'linear': ('EE_Linear_Joint', 'PositionZ')
        }
        
    def run_simulation(self, friction_value, verbose=False):
        """
        Run simulation with specified friction and return Joint6 tracking error.
        
        Args:
            friction_value: Friction coefficient to test
            verbose: Print progress if True
            
        Returns:
            rms_error: Root mean square error for Joint6 position tracking
        """
        # Create model with modified friction (now passes friction_component)
        model, temp_path = create_model_with_friction(self.model_path, friction_value, self.friction_component)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)

        # Initialize viewer if requested
        viewer = None
        if self.use_viewer:
            viewer = initialize_viewer(model, data)

        # Setup live plotting if viewer is enabled
        fig = None
        axes = None
        sensors_available = False
        sensor_force_id = None
        sensor_torque_id = None
        time_history = []
        joint6_error_history = []
        position_z_error_history = []
        sensor_force_history = []
        sensor_torque_history = []
        
        if self.use_viewer:
            fig, axes, sensors_available, sensor_force_id, sensor_torque_id = initialize_live_plots(model, friction_value)
        
        # Configure force control using stored configurations
        actuator_mapping = configure_force_control(model, self.enabled_actuators, self.disabled_actuators)
        
        # Initialize simulation
        mujoco.mj_resetData(model, data)
        
        # Set initial positions using joint mappings
        joint_ids = {}
        for joint_type, (joint_name, initial_column) in self.joint_mappings.items():
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            joint_ids[joint_type] = joint_id
            initial_value = self.trajectory_df.iloc[0][initial_column]
            data.qpos[joint_id] = initial_value
            data.qvel[joint_id] = 0
        
        mujoco.mj_forward(model, data)
        
        # Create executor
        executor = CERNTrajectoryPlanner(
            model=model,
            data=data,
            trajectory_df=self.trajectory_df,
            actuator_column_mapping=actuator_mapping,
            time_scale=1.0,
            realtime=False
        )
        executor.reset()
        
        # Run simulation and collect errors
        joint6_errors = []
        viewer_sync_interval = 100
        plot_update_interval = 100
        last_printed_progress = -1
        
        # Get the primary joint for error tracking (typically rotary)
        primary_joint_id = joint_ids.get('rotary', joint_ids[list(joint_ids.keys())[0]])
        primary_joint_column = self.joint_mappings.get('rotary', list(self.joint_mappings.values())[0])[1]
        
        # Get secondary joint for position tracking
        secondary_joint_id = joint_ids.get('linear', joint_ids[list(joint_ids.keys())[-1]])
        secondary_joint_column = self.joint_mappings.get('linear', list(self.joint_mappings.values())[-1])[1]
        
        while True:
            mujoco.mj_step(model, data)
            still_running = executor.step(realtime=False)
            
            # Update viewer if active
            if viewer is not None and viewer.is_running() and executor.current_step % viewer_sync_interval == 0:
                viewer.sync()
            
            if not still_running:
                break
            
            # Calculate error
            current_time_csv = self.trajectory_df['TimeSeconds'].iloc[0] + (executor.current_step * model.opt.timestep)
            time_diffs = np.abs(self.trajectory_df['TimeSeconds'] - current_time_csv)
            closest_idx = time_diffs.argmin()
            
            ref_primary = self.trajectory_df.iloc[closest_idx][primary_joint_column]
            ref_secondary = self.trajectory_df.iloc[closest_idx][secondary_joint_column]
            actual_primary = data.qpos[primary_joint_id]
            actual_secondary = data.qpos[secondary_joint_id]
            
            primary_error = ref_primary - actual_primary
            secondary_error = ref_secondary - actual_secondary
            
            joint6_errors.append(primary_error)
            
            # Collect data for live plotting
            if self.use_viewer:
                time_history.append(data.time)
                joint6_error_history.append(primary_error)
                position_z_error_history.append(secondary_error)
                
                # Update plots periodically
                if executor.current_step % plot_update_interval == 0 and len(time_history) > 0:
                    update_live_plots(
                        axes,
                        time_history,
                        joint6_error_history,
                        position_z_error_history,
                        sensor_force_history,
                        sensor_torque_history
                    )
            
            # Print progress if verbose
            if verbose:
                progress = executor.get_progress()
                current_progress_bucket = int(progress * 100)
                if current_progress_bucket != last_printed_progress and current_progress_bucket % 10 == 0:
                    print(f"  Progress: {progress*100:.1f}% | Sim time: {data.time:.3f}s | Step {executor.current_step}/{executor.total_steps}")
                    last_printed_progress = current_progress_bucket
        
        # Close viewer and plots if open
        if viewer is not None:
            viewer.close()
        
        if fig is not None:
            plt.ioff()
            plt.close(fig)
        
        # Clean up temporary file
        try:
            os.unlink(temp_path)
        except:
            pass
        
        # Calculate RMS error
        rms_error = np.sqrt(np.mean(np.array(joint6_errors)**2))
        
        if verbose:
            print(f"  RMS Error: {rms_error:.6f} rad ({rms_error*180/np.pi:.3f}°)")
            if len(joint6_errors) > 0:
                print(f"  Max Error: {np.max(np.abs(joint6_errors)):.6f} rad ({np.max(np.abs(joint6_errors))*180/np.pi:.2f}°)")
                print(f"  Mean Error: {np.mean(np.abs(joint6_errors)):.6f} rad ({np.mean(np.abs(joint6_errors))*180/np.pi:.2f}°)")
        
        return rms_error
    
    def objective_function(self, friction_value):
        """
        Objective function for optimization (to be minimized).
        """
        friction_value = friction_value[0]  # scipy passes array
        
        print(f"\n{'='*60}")
        print(f"Testing Source {self.friction_component} friction = {friction_value:.6f}")
        
        rms_error = self.run_simulation(friction_value, verbose=True)
        
        # Store history
        self.optimization_history.append({
            'friction': friction_value,
            'rms_error': rms_error
        })
        
        print(f"Current best: {self.friction_component} friction={min(self.optimization_history, key=lambda x: x['rms_error'])['friction']:.6f}, "
              f"error={min(self.optimization_history, key=lambda x: x['rms_error'])['rms_error']:.6f} rad")
        
        return rms_error
    
    def optimize(self, initial_friction=1.35, friction_bounds=(0.1, 3.0)):
        """
        Run optimization to find best friction value.
        
        Args:
            initial_friction: Starting friction value (default: 1.35 from XML)
            friction_bounds: (min, max) bounds for friction
            
        Returns:
            result: scipy optimization result
        """
        print(f"\n{'#'*60}")
        print(f"STARTING SOURCE FRICTION OPTIMIZATION")
        print(f"Initial friction: {initial_friction:.6f}")
        print(f"Bounds: {friction_bounds}")
        print(f"Method: L-BFGS-B (gradient-based with numerical gradients)")
        print(f"{'#'*60}\n")
        
        # Run optimization with gradient-based method
        result = minimize(
            self.objective_function,
            x0=[initial_friction],
            method='L-BFGS-B',  # Gradient-based optimizer with bounds
            bounds=[friction_bounds],
            options={
                'maxiter': 20,
                'ftol': 1e-6,  # Function tolerance
                'gtol': 1e-5,  # Gradient tolerance
                'eps': 0.05,   # Step size for numerical gradient (5% of value)
                'disp': True
            }
        )
        
        print(f"\n{'#'*60}")
        print(f"OPTIMIZATION COMPLETE")
        print(f"{'#'*60}")
        print(f"Optimal friction: {result.x[0]:.6f}")
        print(f"Final RMS error: {result.fun:.6f} rad ({result.fun*180/np.pi:.3f}°)")
        print(f"Iterations: {len(self.optimization_history)}")
        print(f"Function evaluations: {result.nfev}")
        print(f"Gradient evaluations: {result.njev if hasattr(result, 'njev') else 'N/A'}")
        
        return result
    
    def update_xml_with_optimal_friction(self, friction_value):
        """
        Update the original XML file with the optimal friction value.
        
        Args:
            friction_value: Optimal friction value to set
        """
        # Map component names to indices
        component_index = {
            'slide': 0,
            'spin': 1,
            'roll': 2
        }
        idx = component_index[self.friction_component]
        
        # Read the original XML
        tree = ET.parse(self.model_path)
        root = tree.getroot()
        
        # Find and update Source_collision_class and Source_cylinder_class
        updated_classes = []
        for default_elem in root.findall('.//default'):
            class_name = default_elem.get('class')
            
            if class_name in ['Source_collision_class', 'Source_cylinder_class']:
                geom_elem = default_elem.find('geom')
                if geom_elem is not None:
                    old_friction = geom_elem.get('friction', '1.35 0.3 0.05')
                    friction_parts = old_friction.split()
                    
                    # Update the specified component
                    old_value = friction_parts[idx]
                    friction_parts[idx] = f"{friction_value:.6f}"
                    new_friction = ' '.join(friction_parts)
                    
                    geom_elem.set('friction', new_friction)
                    updated_classes.append(class_name)
                    print(f"  Updated {class_name} {self.friction_component}: {old_value} → {friction_value:.6f}")
                    print(f"    Full friction: {old_friction} → {new_friction}")
        
        # Save backup
        backup_path = Path(self.model_path).with_suffix('.xml.backup')
        tree_backup = ET.parse(self.model_path)
        tree_backup.write(backup_path, encoding='utf-8', xml_declaration=True)
        print(f"\nBackup saved to: {backup_path}")
        
        # Write updated XML
        tree.write(self.model_path, encoding='utf-8', xml_declaration=True)
        print(f"Updated XML saved to: {self.model_path}")
        print(f"Classes updated: {', '.join(updated_classes)}")
    
    def plot_optimization_history(self):
        """Plot the optimization progress."""
        if not self.optimization_history:
            print("No optimization history to plot")
            return
        
        frictions = [h['friction'] for h in self.optimization_history]
        errors = [h['rms_error'] for h in self.optimization_history]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Error vs iteration
        ax1.plot(errors, 'b.-', linewidth=2, markersize=8)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('RMS Error (rad)')
        ax1.set_title('Optimization Progress')
        ax1.grid(True, alpha=0.3)
        
        # Mark best point
        best_idx = np.argmin(errors)
        ax1.plot(best_idx, errors[best_idx], 'r*', markersize=15, label='Best')
        ax1.legend()
        
        # Plot 2: Error vs friction (scatter)
        sc = ax2.scatter(frictions, errors, c=range(len(frictions)), cmap='viridis', s=100, alpha=0.6)
        ax2.set_xlabel('Source Friction Coefficient')
        ax2.set_ylabel('RMS Error (rad)')
        ax2.set_title('Error Landscape')
        ax2.grid(True, alpha=0.3)
        
        # Mark best point
        ax2.plot(frictions[best_idx], errors[best_idx], 'r*', markersize=15, label='Best')
        ax2.legend()
        
        plt.colorbar(sc, ax=ax2, label='Iteration')
        
        plt.tight_layout()
        save_path = EXECUTOR_DIR / 'optimization_history.png'
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
        plt.show()


if __name__ == "__main__":
    # Configuration - Toggle these to enable/disable features
    ENABLE_VIEWER_DURING_OPTIMIZATION = True  
    ENABLE_VIEWER_FOR_FINAL = True             
    
    # Load trajectory data
    df = df_joint6Rotation.copy()
    
    # Create optimizer with spin friction component
    optimizer = ContactParameterOptimizer(
        model_path='custom.xml',
        trajectory_df=df,
        use_viewer=ENABLE_VIEWER_DURING_OPTIMIZATION,
        friction_component='spin',  # Optimize spin friction instead of slide
        enabled_actuators=[
            ('EE_Rotary_Force_Actuator', 'Joint6Torque'),
            ('EE_Linear_Force_Actuator', 'ForceZ')
        ],
        disabled_actuators=[
            'EE_Linear_Actuator',
            'EE_Rotary_Actuator'
        ],
        joint_mappings={
            'rotary': ('EE_Rotary_Joint', 'Joint6Position'),
            'linear': ('EE_Linear_Joint', 'PositionZ')
        }
    )
    
    # Run optimization with appropriate bounds for spin friction
    result = optimizer.optimize(
        initial_friction=1.35,  # Current spin friction value in XML
        friction_bounds=(0.01, 5.0)  # Typical range for spin friction
    )
    
    # Plot results
    optimizer.plot_optimization_history()
    
    # Run final simulation with optimal friction and visualize
    print(f"\n{'='*60}")
    print(f"Running final simulation with optimal friction...")
    print(f"{'='*60}\n")
    
    # Enable viewer for final run if requested
    if ENABLE_VIEWER_FOR_FINAL and not optimizer.use_viewer:
        optimizer.use_viewer = True
        print("Viewer enabled for final simulation\n")
    
    optimal_friction = result.x[0]
    final_error = optimizer.run_simulation(optimal_friction, verbose=True)
    
    print(f"\n{'='*60}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Optimal Source spin friction: {optimal_friction:.6f}")
    print(f"Final RMS error: {final_error:.6f} rad ({final_error*180/np.pi:.3f}°)")
    
    # Ask user if they want to update the XML file
    print(f"\n{'='*60}")
    response = input("Update custom.xml with optimal friction? (yes/no): ").strip().lower()
    if response in ['yes', 'y']:
        optimizer.update_xml_with_optimal_friction(optimal_friction)
        print("\n✓ XML file updated successfully!")
    else:
        print("\nXML file not modified. You can manually update Source_collision_class and Source_cylinder_class")
        print(f"to friction=\"{optimal_friction:.6f} 0.3 0.05\"")