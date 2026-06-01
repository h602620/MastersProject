"""
Standalone XML exporter for optimization results.
Exports optimized parameters to a new XML file while preserving structure.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from lxml import etree
from datetime import datetime

from Models.Optimization.ContactParameterSet import ClassParameterSet


class OptimizationXMLExporter:
    """
    Export optimized parameters to XML file while preserving original structure.
    """
    
    @staticmethod
    def export_to_xml(
        original_xml_path: str,
        output_xml_path: str,
        best_params: Dict[str, dict],
        class_parameter_sets: List[ClassParameterSet],
        optimization_metadata: Optional[Dict] = None
    ) -> None:
        """
        Export optimized parameters to a new XML file.
        
        Parameters:
        -----------
        original_xml_path : str
            Path to the original XML file
        output_xml_path : str
            Path where the optimized XML file will be saved
        best_params : Dict[str, dict]
            Dictionary of optimized parameters by class name
        class_parameter_sets : List[ClassParameterSet]
            List of parameter sets that define the structure
        optimization_metadata : Optional[Dict]
            Optional metadata about the optimization (cost, trials, etc.)
        """
        # Load original XML with exact parsing
        parser = etree.XMLParser(remove_blank_text=False, remove_comments=False)
        tree = etree.parse(original_xml_path, parser)
        root = tree.getroot()
        
        print(f"\n{'='*60}")
        print(f"EXPORTING OPTIMIZED XML")
        print(f"{'='*60}")
        print(f"Source: {original_xml_path}")
        print(f"Output: {output_xml_path}")
        print(f"\nApplying optimized parameters:")
        
        # Define virtual classes that don't modify XML defaults
        virtual_classes = {'joint_dynamics', 'force_controller'}
        
        # Apply contact/material parameters to XML defaults
        for param_set in class_parameter_sets:
            class_name = param_set.class_name
            
            # Skip virtual classes for default section
            if class_name in virtual_classes:
                print(f"\n  {class_name} (virtual - will be applied to joints/controller):")
                if class_name in best_params:
                    for param_name, value in best_params[class_name].items():
                        if isinstance(value, np.ndarray):
                            print(f"    • {param_name}: {value.tolist()}")
                        else:
                            print(f"    • {param_name}: {value}")
                continue
            
            # Apply parameters to default classes
            if class_name in best_params:
                print(f"\n  {class_name}:")
                
                # Find the default element for this class
                default_elem = root.find(f".//default[@class='{class_name}']")
                if default_elem is None:
                    print(f"    ⚠ Warning: Class '{class_name}' not found in XML")
                    continue
                
                # Find or create geom child
                geom_elem = default_elem.find('geom')
                if geom_elem is None:
                    geom_elem = etree.SubElement(default_elem, 'geom')
                
                # Apply each parameter
                for param in param_set.parameters:
                    if param.name in best_params[class_name]:
                        value = best_params[class_name][param.name]
                        
                        # Format the value string
                        if isinstance(value, np.ndarray):
                            if len(value) == 1:
                                value_str = f"{value[0]:.6f}"
                            else:
                                value_str = " ".join([f"{v:.6f}" for v in value])
                        else:
                            value_str = f"{value:.6f}"
                        
                        # Set the attribute
                        geom_elem.set(param.xml_attribute, value_str)
                        print(f"    • {param.name}: {value_str}")
        
        # Apply joint dynamics parameters to actual joints
        if 'joint_dynamics' in best_params:
            print(f"\n  Applying joint_dynamics to worldbody:")
            
            # Find EE_Rotary_Joint and EE_Linear_Joint
            rotary_joint = root.find(".//joint[@name='EE_Rotary_Joint']")
            linear_joint = root.find(".//joint[@name='EE_Linear_Joint']")
            
            joint_params = best_params['joint_dynamics']
            
            if rotary_joint is not None:
                if 'rotary_joint_damping' in joint_params:
                    damping_val = joint_params['rotary_joint_damping']
                    if isinstance(damping_val, np.ndarray):
                        damping_val = damping_val[0]
                    rotary_joint.set('damping', f"{damping_val:.6f}")
                    print(f"    ✓ EE_Rotary_Joint damping: {damping_val:.6f}")
                
                if 'rotary_joint_friction' in joint_params:
                    friction_val = joint_params['rotary_joint_friction']
                    if isinstance(friction_val, np.ndarray):
                        friction_val = friction_val[0]
                    rotary_joint.set('frictionloss', f"{friction_val:.6f}")
                    print(f"    ✓ EE_Rotary_Joint frictionloss: {friction_val:.6f}")
            else:
                print(f"    ⚠ Warning: EE_Rotary_Joint not found")
            
            if linear_joint is not None:
                if 'linear_joint_damping' in joint_params:
                    damping_val = joint_params['linear_joint_damping']
                    if isinstance(damping_val, np.ndarray):
                        damping_val = damping_val[0]
                    linear_joint.set('damping', f"{damping_val:.6f}")
                    print(f"    ✓ EE_Linear_Joint damping: {damping_val:.6f}")
                
                if 'linear_joint_friction' in joint_params:
                    friction_val = joint_params['linear_joint_friction']
                    if isinstance(friction_val, np.ndarray):
                        friction_val = friction_val[0]
                    linear_joint.set('frictionloss', f"{friction_val:.6f}")
                    print(f"    ✓ EE_Linear_Joint frictionloss: {friction_val:.6f}")
            else:
                print(f"    ⚠ Warning: EE_Linear_Joint not found")
        
        # Add optimization metadata as XML comment at the top
        if optimization_metadata:
            comment_text = OptimizationXMLExporter._create_metadata_comment(
                best_params, optimization_metadata
            )
            comment = etree.Comment(comment_text)
            root.insert(0, comment)
        
        # Write with original formatting preserved
        tree.write(
            output_xml_path,
            encoding='utf-8',
            xml_declaration=True,
            pretty_print=True
        )
        
        print(f"\n✓ Optimized XML saved to: {output_xml_path}")
        print(f"{'='*60}\n")
    
    @staticmethod
    def _create_metadata_comment(best_params: Dict[str, dict], metadata: Dict) -> str:
        """
        Create a formatted comment with optimization metadata.
        
        Parameters:
        -----------
        best_params : Dict[str, dict]
            Dictionary of optimized parameters
        metadata : Dict
            Optimization metadata (cost, trials, stability_checker, etc.)
        
        Returns:
        --------
        str
            Formatted comment text
        """
        force_controller_params = best_params.get('force_controller', {})
        stability_checker = metadata.get('stability_checker')
        
        comment_lines = [
            "",
            "="*60,
            "OPTIMIZED PARAMETERS",
            "="*60,
            f"Generated by: ContactParameterOptimizer",
            f"Optimization Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"Best Cost: {metadata.get('best_cost', 'N/A'):.6f}",
            f"Total Trials: {metadata.get('total_trials', 'N/A')}",
            f"Unstable Simulations: {metadata.get('total_unstable', 0)} ({metadata.get('instability_rate', 0):.1f}%)",
            f"Control Mode: {metadata.get('control_mode', 'Unknown')}",
            "",
            "FORCE CONTROLLER GAINS (Apply in control code):",
            f"  Rotary Kp:  {OptimizationXMLExporter._get_param_value(force_controller_params, 'rotary_kp'):.6f}",
            f"  Rotary Kd:  {OptimizationXMLExporter._get_param_value(force_controller_params, 'rotary_kd'):.6f}",
            f"  Linear Kp:  {OptimizationXMLExporter._get_param_value(force_controller_params, 'linear_kp'):.6f}",
            f"  Linear Kd:  {OptimizationXMLExporter._get_param_value(force_controller_params, 'linear_kd'):.6f}",
            ""
        ]
        
        # Add stability checker info if available
        if stability_checker:
            comment_lines.extend([
                "STABILITY THRESHOLDS USED:",
                f"  Max Velocity: {stability_checker.max_velocity}",
                f"  Max Acceleration: {stability_checker.max_acceleration:.2e}",
                f"  Max Penetration: {stability_checker.max_penetration*1000:.3f} mm",
                f"  Max Contact Force: {stability_checker.max_contact_force:.2e} N",
                f"  Max Kinetic Energy: {stability_checker.max_kinetic_energy} J",
            ])
        
        comment_lines.append("="*60)
        
        return "\n".join(comment_lines)
    
    @staticmethod
    def _get_param_value(params: Dict, key: str, default: float = 0.0) -> float:
        """
        Safely extract parameter value from dictionary.
        
        Parameters:
        -----------
        params : Dict
            Parameter dictionary
        key : str
            Parameter key
        default : float
            Default value if key not found
        
        Returns:
        --------
        float
            Parameter value
        """
        value = params.get(key, [default])
        if isinstance(value, np.ndarray):
            return value[0]
        elif isinstance(value, list):
            return value[0] if value else default
        return value