from Models.LinearPositionActuator import LinearPositionActuator
from Models.JointDef import JointDef
from Models.PositionActuator import PositionActuator
from Models.ForceActuator import ForceActuator  # Add this import
import xml.etree.ElementTree as ET
import numpy as np
from typing import Tuple, Optional



def build_EE_joint_defs(class_name: str) -> Tuple[JointDef, JointDef]:
    """Create JointDef objects for EE linear and rotary joints."""
    linear_name = f"{class_name}_Linear_Joint"
    rotary_name = f"{class_name}_Rotary_Joint"

    # JointDef requires joint_id and center. Use deterministic ids and origin center.
    # If you need unique ids across classes, replace the fixed ids with a generator or mapping.
    linear_joint = JointDef(
        0,                      # joint_id
        linear_name,            # name
        -0.06,                  # min_value (was -0.006, multiplied by 10)
        0.15,                   # max_value (was 0.015, multiplied by 10)
        (0.0, 0.0, 0.0),        # center
        axis=(0, 1, 0)
    )

    rotary_joint = JointDef(
        1,                      # joint_id
        rotary_name,            # name
        (2 * -np.pi),           # min_value
        (2 * np.pi),            # max_value
        (0.0, 0.0, 0.0),        # center
        axis=(0, 1, 0)
    )

    return linear_joint, rotary_joint


def add_EE_joints_via_models(parent_body: ET.Element, class_name: str) -> Tuple[str, str]:
    """Add EE joints to parent_body using JointDef. Returns (linear_joint_name, rotary_joint_name)."""
    linear_joint_def, rotary_joint_def = build_EE_joint_defs(class_name)

    joint_defs = [
        (linear_joint_def, dict(joint_type='slide', pos=(0.0, 0.0, 0.0), damping=2.0,  frictionloss=3.0,)),
        (rotary_joint_def, dict(joint_type='hinge',  pos=(0.0, 0.0, 0.0), damping=1.5, frictionloss=0.8)),
    ]
    for jd, kwargs in joint_defs:
        if hasattr(jd, "add_to_body"):
            jd.add_to_body(parent_body, **kwargs)
        else:
            raise RuntimeError(f"JointDef '{getattr(jd, 'name', repr(jd))}' must implement add_to_body() to be added to a body")

    return linear_joint_def.name, rotary_joint_def.name


def add_EE_position_actuators_via_models(actuator_elem: ET.Element, class_name: str) -> int:
    """Create and add actuators for EE using LinearPositionActuator / PositionActuator models.
       Returns number of actuators added."""
    actuators = [
        LinearPositionActuator(
            name=f"{class_name}_Linear_Actuator",
            joint=f"{class_name}_Linear_Joint",
            kp=1000.0,           # was 15.0, multiplied by 10
            timeconst=0.02,
            dampratio=1.0,
            ctrllimited=True,
            ctrlrange=(-0.06, 0.15),  # was (-0.006, 0.015), multiplied by 10
            forcelimited=True,
            forcerange=(-200.0, 200.0)    # was (-20.0, 20.0), multiplied by 10
        ),
        PositionActuator(
            name=f"{class_name}_Rotary_Actuator",
            joint=f"{class_name}_Rotary_Joint",
            kp=30.0,            # was 3.0, multiplied by 10
            timeconst=0.02,
            dampratio=0.5,
            ctrllimited=True,
            ctrlrange=(-2 * np.pi, 2 * np.pi),
            forcelimited=True,
            forcerange=(-50.0, 50.0)      # was (-5.0, 5.0), multiplied by 10
        )
    ]

    for act in actuators:
        if hasattr(act, "to_xml"):
            actuator_elem.append(act.to_xml(joint_name=getattr(act, "joint", None)))
        else:
            #reise error 
            raise RuntimeError(f"Actuator '{getattr(act, 'name', repr(act))}' must implement to_xml() to be added to actuator element")
    return len(actuators)


def add_EE_force_actuators_via_models(actuator_elem: ET.Element, class_name: str) -> int:
    """Create and add force actuators (motors) for EE using ForceActuator models.
       Returns number of actuators added.
       
    Args:
        actuator_elem: The <actuator> element to add actuators to
        class_name: Class name prefix (e.g., "EE")
    
    Returns:
        Number of actuators added (2: linear + rotary)
    """
    actuators = [
        ForceActuator(
            name=f"{class_name}_Linear_Force_Actuator",
            joint=f"{class_name}_Linear_Joint",
            gear=1.0,
            ctrllimited=True,
            ctrlrange=(-200.0, 200.0),        # was (-20.0, 20.0), multiplied by 10
            forcelimited=True,
            forcerange=(-200.0, 200.0)        # was (-20.0, 20.0), multiplied by 10
        ),
        ForceActuator(
            name=f"{class_name}_Rotary_Force_Actuator",
            joint=f"{class_name}_Rotary_Joint",
            gear=1.0,
            ctrllimited=True,
            ctrlrange=(-50.0, 50.0),          # was (-5.0, 5.0), multiplied by 10
            forcelimited=True,
            forcerange=(-50.0, 50.0)          # was (-5.0, 5.0), multiplied by 10
        )
    ]

    for act in actuators:
        if hasattr(act, "to_xml"):
            actuator_elem.append(act.to_xml(joint_name=getattr(act, "joint", None)))
        else:
            raise RuntimeError(f"Actuator '{getattr(act, 'name', repr(act))}' must implement to_xml() to be added to actuator element")
    
    print(f"  ✓ Added force actuators (motors) for '{class_name}' class")
    return len(actuators)


def add_EE_actuator_sensors(sensor_elem: ET.Element, class_name: str) -> int:
    """Add actuator force/torque sensors for EE actuators."""
    linear_sensor = ET.SubElement(sensor_elem, 'actuatorfrc')
    linear_sensor.set('name', f"{class_name}_Linear_Actuator_Force")
    linear_sensor.set('actuator', f"{class_name}_Linear_Actuator")

    rotary_sensor = ET.SubElement(sensor_elem, 'actuatorfrc')
    rotary_sensor.set('name', f"{class_name}_Rotary_Actuator_Torque")
    rotary_sensor.set('actuator', f"{class_name}_Rotary_Actuator")

    return 2


def add_EE_force_torque_sensors(sensor_elem: ET.Element, parent_body: ET.Element, class_name: str) -> int:
    """Add actuatorfrc sensors for EE actuators to measure forces/torques.
    
    Args:
        sensor_elem: The <sensor> element to add sensors to
        parent_body: The EE parent body element (not used for actuatorfrc)
        class_name: Class name prefix (e.g., "EE")
    
    Returns:
        Number of sensors added (2: linear + rotary actuatorfrc)
    """
    # Add actuatorfrc sensor for linear actuator (measures force)
    linear_sensor = ET.SubElement(sensor_elem, 'actuatorfrc')
    linear_sensor.set('name', f"{class_name}_Linear_Actuator_Force")
    linear_sensor.set('actuator', f"{class_name}_Linear_Actuator")
    
    # Add actuatorfrc sensor for rotary actuator (measures torque)
    rotary_sensor = ET.SubElement(sensor_elem, 'actuatorfrc')
    rotary_sensor.set('name', f"{class_name}_Rotary_Actuator_Torque")
    rotary_sensor.set('actuator', f"{class_name}_Rotary_Actuator")
    
    print(f"  ✓ Added actuatorfrc sensors for '{class_name}' actuators")
    
    return 2


def add_EE_actuation_models(parent_body: ET.Element,
                            actuator_elem: ET.Element,
                            sensor_elem: ET.Element,
                            class_name: str) -> int:
    """Convenience: add joints, position actuators, force actuators, and sensors using model objects.
       Returns total number of actuators added."""
    # Add joints
    add_EE_joints_via_models(parent_body, class_name)
    
    # Add both position and force actuators
    n_pos = add_EE_position_actuators_via_models(actuator_elem, class_name)
    n_force = add_EE_force_actuators_via_models(actuator_elem, class_name)
    
    # Add force/torque sensors (for contact force measurement)
    add_EE_force_torque_sensors(sensor_elem, parent_body, class_name)
    
    print(f"  ✓ Added linear and rotary joints to {class_name} class body")
    print(f"  ✓ Added {n_pos} position actuators and {n_force} force actuators")
    print(f"  ✓ Added actuator force/torque sensors")
    print(f"  ✓ Added contact force/torque sensors")
    
    return n_pos + n_force

