import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from Constants.Dataframes import df_insertion_and_extraction_force
from Models.Optimization.ContactParameterOptimizer import ContactParameterOptimizer, ClassParameterSet
from Models.Optimization.ContactParameter import ContactParameter
from Models.Optimization.SimulationStabilityChecker import SimulationStabilityChecker

print("="*60)
print("TESTING SINGLE SIMULATION")
print("="*60)

# Use minimal trajectory
df = df_insertion_and_extraction_force.head(100).copy()
print(f"\nTrajectory points: {len(df)}")
print(f"Duration: {(df['TimeSeconds'].iloc[-1] - df['TimeSeconds'].iloc[0]):.3f}s")

actuator_mapping = {
    'EE_Rotary_Force_Actuator': 'Joint6Torque',
    'EE_Linear_Force_Actuator': 'ForceZ'
}

# Very relaxed stability checker
stability_checker = SimulationStabilityChecker(
    max_velocity=1000.0,
    max_acceleration=1e7,
    max_penetration=0.1,
    max_contact_force=1e6,
    max_kinetic_energy=5000.0
)

# Minimal parameter set
class_parameter_sets = [
    ClassParameterSet(
        class_name="Aluminum_6062_collision_class",
        parameters=[
            ContactParameter(
                name='friction',
                xml_attribute='friction',
                target_names=['Aluminum_6062_collision_class'],
                element_type='geom',
                lower=[0.5, 0.5, 0.1],
                upper=[1.0, 1.0, 0.4],
                initial=[0.75, 0.85, 0.37],
                description="Friction"
            ),
        ]
    ),
]

# Create optimizer
optimizer = ContactParameterOptimizer(
    xml_path=r'EndEffectorAndSourceExtractionSimulation\custom.xml',
    trajectory_df=df,
    actuator_mapping=actuator_mapping,
    class_parameter_sets=class_parameter_sets,
    use_force_control=True,
    stability_checker=stability_checker,
    enable_live_plot=False,
    enable_viewer=False,
    viewer_interval=1000000,
    cost_weights={
        'pos_rmse': 1000.0,
        'rot_rmse': 100.0,
        'pos_max': 100.0,
        'rot_max': 10.0
    }
)

print("\n" + "="*60)
print("RUNNING TEST SIMULATION")
print("="*60)

# Test with default parameters
test_params = {
    'Aluminum_6062_collision_class': {
        'friction': np.array([0.75, 0.85, 0.37])
    }
}

try:
    print("\nLoading model...")
    model = optimizer.model_loader.load_with_params(test_params)
    print(f"✓ Model loaded successfully")
    print(f"  • Timestep: {model.opt.timestep}")
    print(f"  • Joints: {model.njnt}")
    print(f"  • Actuators: {model.nu}")
    
    print("\nRunning simulation...")
    results = optimizer.simulation_runner.run(test_params)
    
    time_history, pos_errors, rot_errors, pos_actual, pos_ref, rot_actual, rot_ref, gain_data = results
    
    print(f"\n✓ SIMULATION SUCCEEDED!")
    print(f"  • Steps completed: {len(time_history)}")
    print(f"  • Duration: {time_history[-1]:.3f}s")
    print(f"  • Position RMSE: {np.sqrt(np.mean(pos_errors**2))*1000:.3f}mm")
    print(f"  • Rotation RMSE: {np.sqrt(np.mean(rot_errors**2))*180/np.pi:.3f}°")
    
except Exception as e:
    print(f"\n❌ SIMULATION FAILED!")
    print(f"Error: {e}")
    
    import traceback
    print("\nFull traceback:")
    traceback.print_exc()
    
    print("\n" + "="*60)
    print("DEBUGGING INFO")
    print("="*60)
    
    # Check if it's a missing module
    if "No module" in str(e):
        print("Missing module - check imports")
    
    # Check if it's an XML issue
    elif "XML" in str(e) or "parse" in str(e).lower():
        print("XML parsing issue - check XML file")
    
    # Check if it's a trajectory issue
    elif "KeyError" in str(e) or "column" in str(e).lower():
        print("DataFrame issue - check column names")
        print(f"Available columns: {df.columns.tolist()}")
    
    # Check if it's a stability issue
    elif "RuntimeError" in str(e.__class__.__name__):
        print("Simulation instability detected")
        print("Try relaxing stability thresholds")

print("\n" + "="*60)