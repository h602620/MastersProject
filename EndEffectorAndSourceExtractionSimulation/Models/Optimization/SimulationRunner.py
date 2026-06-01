import sys
import numpy as np
import mujoco
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import deque

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from Models.Optimization.OptimizationHelpers import get_joint_addresses
from Models.Optimization.ContactParameterSet import ClassParameterSet
from Models.Optimization.SimulationStabilityChecker import SimulationStabilityChecker
from Models.Optimization.ModelLoader import ModelLoader
from CERNTrajectoryPlanner import CERNTrajectoryPlanner

class SimulationRunner:
    """Runs MuJoCo simulations with given parameters."""
    
    def __init__(self,
                 model_loader: ModelLoader,
                 trajectory_df,
                 actuator_mapping: Dict[str, str],
                 stability_checker: SimulationStabilityChecker,
                 enable_live_plot: bool = False,
                 enable_viewer: bool = False,
                 viewer_interval: int = 10):
        self.model_loader = model_loader
        self.trajectory_df = trajectory_df
        self.actuator_mapping = actuator_mapping
        self.stability_checker = stability_checker
        self.enable_live_plot = enable_live_plot
        self.enable_viewer = enable_viewer
        self.viewer_interval = viewer_interval
    
    def run(self, param_values: Dict[str, dict]) -> Tuple:
        model = self.model_loader.load_with_params(param_values)
        data  = mujoco.MjData(model)

        self._setup_initial_conditions(model, data)

        executor = CERNTrajectoryPlanner(
            model=model,
            data=data,
            trajectory_df=self.trajectory_df,
            actuator_column_mapping=self.actuator_mapping,   # ← correct kwarg
            time_scale=1.0,
            realtime=False
        )

        # ── Viewer ────────────────────────────────────────────
        viewer = None
        if self.enable_viewer:
            import mujoco.viewer as mujoco_viewer
            viewer = mujoco_viewer.launch_passive(model, data)

        # ── Live plotter ──────────────────────────────────────
        live_plotter = None
        if self.enable_live_plot:
            from Models.Plot import Plot, Series
            from Models.Plotters.LivePlotter import LivePlotter
            live_plotter = LivePlotter(
                plots=[
                    Plot(label='Joint6 GT',       ylabel='Position (rad)', color='b',       linestyle='-',
                         title='Joint6: GT vs Simulated',
                         extra_series=[Series('Joint6 Sim',    color='r',       linestyle='--')]),
                    Plot(label='Linear GT',        ylabel='Position (m)',   color='b',       linestyle='-',
                         title='Linear: GT vs Simulated',
                         extra_series=[Series('Linear Sim',    color='r',       linestyle='--')]),
                    Plot(label='Joint6 Torque GT', ylabel='Torque (Nm)',    color='#9b59b6', linestyle='-',
                         title='Joint6 Torque: GT vs Applied',
                         extra_series=[Series('Torque Applied',color='#e74c3c', linestyle='--')]),
                    Plot(label='ForceZ GT',        ylabel='Force (N)',      color='#3498db', linestyle='-',
                         title='Force Z: GT vs Applied',
                         extra_series=[Series('ForceZ Applied',color='#e74c3c', linestyle='--')]),
                    Plot(label='Source RotY GT',   ylabel='Rotation (deg)', color='#9b59b6', linestyle='-',
                         title='Source Rotation Y: Tracked vs Simulated',
                         extra_series=[Series('Source RotY Sim', color='#2ecc71', linestyle='--')]),
                ],
                cols=2,
                title='Preview Simulation — Forces & Positions',
                update_interval=100,
            )

        rotary_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,    'EE_Rotary_Joint')
        linear_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,    'EE_Linear_Joint')
        rot_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
        lin_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')

        try:
            results = self._simulation_loop(
                model, data, executor, viewer,
                live_plotter=live_plotter,
                rotary_id=rotary_id, linear_id=linear_id,
                rot_act_id=rot_act_id, lin_act_id=lin_act_id,
            )
        finally:
            if viewer is not None:
                viewer.close()
            if live_plotter is not None:
                live_plotter.finalize()

        return results
    
    def _setup_initial_conditions(self, model, data):
        """Setup initial joint positions and velocities."""
        mujoco.mj_resetData(model, data)

        # ── Use the same columns the simulation loop tracks ───
        initial_joint6  = self.trajectory_df.iloc[0]['Joint6Position']
        initial_linear  = self.trajectory_df.iloc[0]['PositionX_aligned']  # ← was PositionZ

        rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr = get_joint_addresses(model)

        data.qpos[rot_qpos_adr] = initial_joint6
        data.qpos[lin_qpos_adr] = initial_linear   # ← was initial_positionz
        data.qvel[rot_dof_adr]  = 0.0
        data.qvel[lin_dof_adr]  = 0.0

        mujoco.mj_forward(model, data)

        print(f"  Initial conditions:")
        print(f"    Joint6Position  : {np.rad2deg(initial_joint6):.3f}°  ({initial_joint6:.6f} rad)")
        print(f"    Linear Position : {initial_linear*1000:.3f} mm  ({initial_linear:.6f} m)")
    
    def _simulation_loop(self, model, data, executor, viewer,
                         live_plotter=None,
                         rotary_id=-1, linear_id=-1,
                         rot_act_id=-1, lin_act_id=-1) -> Tuple:

        rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr = get_joint_addresses(model)
        rot_force_act_id = rot_act_id if rot_act_id >= 0 else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Rotary_Force_Actuator')
        lin_force_act_id = lin_act_id if lin_act_id >= 0 else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'EE_Linear_Force_Actuator')
        source_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            'Source_group'
        )

        _prev_rot_y = None
        _rot_y_unwrapped = 0.0
        _rot_y_initial = None
        _ee_joint6_initial = None
        
        # Data collection arrays
        time_history = []
        position_errors = []
        rotation_errors = []
        position_simulation = []
        position_ref_list = []
        rotation_simulation = []
        rotation_ref_list = []
        control_rot_list = []  # *** ADD ***
        control_lin_list = []  # *** ADD ***
        source_rot_y        = []
        source_rot_y_errors = []   # ← NEW
        
        step_count = 0
        
        # *** FIXED: Calculate max steps based on trajectory duration and timestep ***
        trajectory_duration = (self.trajectory_df['TimeSeconds'].iloc[-1] - 
                              self.trajectory_df['TimeSeconds'].iloc[0]) 
        total_duration = trajectory_duration 
        max_steps = int(total_duration / model.opt.timestep) + 1
        
        # For live plotting
        plot_update_interval = 100
        
        while step_count < max_steps:
            # Step trajectory planner
            if not executor.step(realtime=False):
                break
            
            # Get current trajectory row
            traj_idx = executor.current_index
            if traj_idx >= len(self.trajectory_df):
                break
            
            row = self.trajectory_df.iloc[traj_idx]
            
            # Get reference values
            ref_joint6     = row['Joint6Position']
            ref_position_z = -row['PositionX_aligned']   # ← was PositionZ
            
            # Get current state
            curr_rot_pos = data.qpos[rot_qpos_adr]
            curr_lin_pos = data.qpos[lin_qpos_adr]
            
            # Step simulation
            mujoco.mj_step(model, data)
            step_count += 1
            

                        # ── Source tracking ───────────────────────────────
            if source_body_id != -1:
                xmat = data.xmat[source_body_id].reshape(3, 3)
                rot_y_raw = np.degrees(
                    np.arctan2(-xmat[2,0], np.sqrt(xmat[2,1]**2 + xmat[2,2]**2))
                )
                if _prev_rot_y is None:
                    _rot_y_unwrapped = rot_y_raw
                else:
                    diff = (rot_y_raw - _prev_rot_y + 180) % 360 - 180
                    _rot_y_unwrapped += diff
                _prev_rot_y = rot_y_raw
                if _rot_y_initial is None:
                    _rot_y_initial = _rot_y_unwrapped
                if _ee_joint6_initial is None:
                    _ee_joint6_initial = data.qpos[rot_qpos_adr]

                sim_source_rot_world = _rot_y_unwrapped - _rot_y_initial
                sim_ee_delta_deg = np.degrees(data.qpos[rot_qpos_adr] - _ee_joint6_initial)
                sim_source_rot = sim_source_rot_world - sim_ee_delta_deg  # EE-frame adjusted
            else:
                sim_source_rot = 0.0

            source_rot_y.append(sim_source_rot)

            # ── Source error vs ground truth (EE-frame adjusted) ──
            gt_source_rot = float(row.get('Source_RotY_rel_EE', row.get('Source_RotY', 0.0)))
            source_rot_y_errors.append(gt_source_rot - sim_source_rot)

            # Check stability
            is_stable, failure_reason = self.stability_checker.is_stable(model, data)
            if not is_stable:
                raise RuntimeError(failure_reason)
            
            # Collect data
            current_time = data.time
            rot_error = ref_joint6 - curr_rot_pos
            pos_error = ref_position_z - curr_lin_pos
            
            time_history.append(current_time)
            rotation_errors.append(rot_error)
            position_errors.append(pos_error)
            rotation_simulation.append(curr_rot_pos)
            rotation_ref_list.append(ref_joint6)
            position_simulation.append(curr_lin_pos)
            position_ref_list.append(ref_position_z)
            
            # *** ADD: Track control outputs ***
            control_rot_list.append(data.actuator_force[rot_force_act_id])
            control_lin_list.append(data.actuator_force[lin_force_act_id])
            
            # Update viewer
            if viewer is not None and step_count % self.viewer_interval == 0:
                viewer.sync()

            # Update live plotter
            if live_plotter is not None and step_count % 20 == 0:
                t   = data.time

                live_plotter.append(0, t, float(row['Joint6Position']))
                live_plotter.append(0, t, data.qpos[rot_qpos_adr],           series_index=1)

                live_plotter.append(1, t, float(-row['PositionX_aligned']))
                live_plotter.append(1, t, data.qpos[lin_qpos_adr],           series_index=1)

                live_plotter.append(2, t, float(row.get('joint_6_gc', 0.0))) # ← safe get
                live_plotter.append(2, t, data.ctrl[rot_force_act_id],       series_index=1)

                live_plotter.append(3, t, float(row.get('ForceZ', 0.0)))
                live_plotter.append(3, t, data.ctrl[lin_force_act_id],       series_index=1)

                gt_source_rot = float(row.get('Source_RotY_rel_EE', row.get('Source_RotY', 0.0)))
                sim_source_rot = source_rot_y[-1] if source_rot_y else 0.0
                live_plotter.append(4, t, gt_source_rot)                          # ← index 4 (not 5)
                live_plotter.append(4, t, sim_source_rot,                series_index=1)

                live_plotter.render(step_count)



        # *** FIXED: Package results properly ***
        results = self._package_results(
            time_history, position_errors, rotation_errors,
            position_simulation, position_ref_list,
            rotation_simulation, rotation_ref_list,
            control_rot_list, control_lin_list,
            source_rot_y, source_rot_y_errors,
        )   
        
        return results
        
    def _package_results(self, time_history, position_errors, rotation_errors,
                        position_simulation, position_ref_list,
                        rotation_simulation, rotation_ref_list,
                        control_rot_list, control_lin_list,
                        source_rot_y, source_rot_y_errors) -> Tuple:
        """Package results into numpy arrays."""
        # Convert to numpy arrays
        time_history = np.array(time_history)
        position_errors = np.array(position_errors)
        rotation_errors = np.array(rotation_errors)
        position_simulation = np.array(position_simulation)
        position_ref_list = np.array(position_ref_list)
        source_rot_y = np.array(source_rot_y)
        rotation_simulation = np.array(rotation_simulation)
        rotation_ref_list = np.array(rotation_ref_list)
        
        # *** FIXED: Use correct key names ***
        control_data = {
            'rot_control': np.array(control_rot_list),
            'lin_control': np.array(control_lin_list)
        }
        
        n_steps = len(time_history)
        gain_data = {}
        
        return (
            time_history,
            position_errors,
            rotation_errors,
            position_simulation,
            position_ref_list,
            rotation_simulation,
            rotation_ref_list,
            gain_data,
            control_data,
            source_rot_y,
            np.array(source_rot_y_errors),   # ← index 10
        )
    
    def _update_live_plot(self, fig, axes, time_history, rotation_simulation, rotation_ref,
                         position_simulation, position_ref, rotation_errors, position_errors):
        """Update live matplotlib plot."""
        try:
            from Models.Plotters.OptimizationPlots import update_live_plot
            update_live_plot(
                fig, axes, time_history, rotation_simulation, rotation_ref,
                position_simulation, position_ref, rotation_errors, position_errors
            )
        except Exception as e:
            # Don't fail simulation if plotting fails
            print(f"Warning: Live plot update failed: {e}")

