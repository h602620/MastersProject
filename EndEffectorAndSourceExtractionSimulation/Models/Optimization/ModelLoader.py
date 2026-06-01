import sys
import os
import tempfile
import mujoco
import numpy as np
import shutil
from pathlib import Path
from typing import Dict, List
from lxml import etree

sys.path.append(str(Path(__file__).parent.parent.parent))

from Models.Optimization.ContactParameterSet import ClassParameterSet

class ModelLoader:
    """Handles loading and modifying MuJoCo XML models."""
    
    def __init__(self, xml_path: str, class_parameter_sets):
        import xml.etree.ElementTree as ET
        
        self.xml_path = xml_path
        self.class_parameter_sets = class_parameter_sets
 
        self.base_tree = ET.parse(xml_path)
        self.ET = ET
        
        print(f"✓ XML file found: {Path(xml_path).resolve()}")
        print(f"  Working directory: {Path.cwd()}")
        
        # Verify classes exist in XML
        self._verify_classes()
    
    def _verify_classes(self):
        """Verify that specified classes exist in the XML."""
        tree = etree.parse(self.xml_path)
        root = tree.getroot()
        
        # Define classes that don't need to exist in XML
        virtual_classes = {'joint_dynamics', 'force_controller', 'position_actuators', 'contact_friction'}
        
        available_classes = [d.get('class') for d in root.findall('.//default[@class]')]
        
        for param_set in self.class_parameter_sets:
            # Skip virtual classes
            if param_set.class_name in virtual_classes:
                print(f"✓ Virtual class: {param_set.class_name} ({len(param_set.parameters)} parameters)")
                continue
            
            if param_set.class_name not in available_classes:
                print(f"⚠️  Warning: Class '{param_set.class_name}' not found in XML")
                print(f"   Available classes: {available_classes}")
            else:
                print(f"✓ Found class: {param_set.class_name} ({len(param_set.parameters)} parameters)")
    
    def load_with_params(self, param_values: Dict) -> object:
        """Load MuJoCo model with given parameters applied."""
        import copy

        tree = copy.deepcopy(self.base_tree)
        root = tree.getroot()

        for class_params in self.class_parameter_sets:
            class_name = class_params.class_name
            if class_name not in param_values:
                continue
            for param in class_params.parameters:
                values = param_values[class_name].get(param.name)
                if values is None:
                    continue
                for target_name in param.target_names:
                    elements = self._find_elements(root, param.element_type, target_name)
                    for elem in elements:
                        values_arr = np.atleast_1d(values)
                        if len(values_arr) == 1:
                            elem.set(param.xml_attribute, str(float(values_arr[0])))
                        else:
                            elem.set(param.xml_attribute, ' '.join(str(float(v)) for v in values_arr))

        xml_string = self.ET.tostring(root, encoding='unicode')  # ← use self.ET (stdlib)
        return mujoco.MjModel.from_xml_string(xml_string)

    def _apply_joint_dynamics(self, model: mujoco.MjModel, joint_params: Dict[str, np.ndarray]):
        """
        Apply joint dynamics parameters directly to model.
        
        Parameters:
        -----------
        model : mujoco.MjModel
            MuJoCo model
        joint_params : Dict[str, np.ndarray]
            Joint parameter values
        """
        from Models.Optimization.OptimizationHelpers import get_joint_addresses
        
        # Get joint indices
        rot_qpos_adr, lin_qpos_adr, rot_dof_adr, lin_dof_adr = get_joint_addresses(model)
        
        # Apply rotary joint parameters
        if 'rotary_joint_damping' in joint_params:
            val = joint_params['rotary_joint_damping']
            model.dof_damping[rot_dof_adr] = val[0] if isinstance(val, np.ndarray) else val
        
        if 'rotary_joint_friction' in joint_params:
            val = joint_params['rotary_joint_friction']
            model.dof_frictionloss[rot_dof_adr] = val[0] if isinstance(val, np.ndarray) else val
        
        # Apply linear joint parameters
        if 'linear_joint_damping' in joint_params:
            val = joint_params['linear_joint_damping']
            model.dof_damping[lin_dof_adr] = val[0] if isinstance(val, np.ndarray) else val
        
        if 'linear_joint_friction' in joint_params:
            val = joint_params['linear_joint_friction']
            model.dof_frictionloss[lin_dof_adr] = val[0] if isinstance(val, np.ndarray) else val
    
    def _find_elements(self, root, element_type: str, target_name: str):
        """Find XML elements by type and name attribute.
        
        If element_type starts with 'default_', finds the child element of that
        tag inside a <default class="target_name"> block.
        E.g. element_type='default_geom' finds the <geom> inside <default class="target_name">.
        """
        elements = []

        # Special case: target a child element inside a <default class="..."> block
        if element_type.startswith('default_'):
            child_tag = element_type[len('default_'):]  # e.g. 'geom', 'joint'
            for default_elem in root.iter('default'):
                if default_elem.get('class') == target_name:
                    for child in default_elem:
                        if child.tag == child_tag:
                            elements.append(child)
            return elements

        # Standard search by element type and name attribute
        for elem in root.iter(element_type):
            if elem.get('name') == target_name:
                elements.append(elem)
        
        return elements

    def save_optimized_xml(self, output_path: str, best_params: Dict, best_cost: float):
        """Save optimized XML to file — called ONCE after optimization."""
        import copy

        tree = copy.deepcopy(self.base_tree)
        root = tree.getroot()

        for class_name, params in best_params.items():
            param_set = next((ps for ps in self.class_parameter_sets
                              if ps.class_name == class_name), None)
            if param_set is None:
                continue

            for param in param_set.parameters:
                if param.name not in params:
                    continue

                values    = np.atleast_1d(params[param.name])
                value_str = ' '.join([f"{v:.8f}" for v in values])

                for target_name in param.target_names:
                    elements = self._find_elements(root, param.element_type, target_name)
                    for element in elements:
                        element.set(param.xml_attribute, value_str)

        # ── use stdlib ET (self.ET) to write — avoids lxml encoding issue ──
        xml_string = self.ET.tostring(root, encoding='unicode')
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(xml_string)

        print(f"✓ Saved optimized XML: {output_path}  (best cost: {best_cost:.4f})")