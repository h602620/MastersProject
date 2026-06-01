from dm_control import mjcf
from dm_control.utils import io as resources
from dm_control import suite

# Si tienes tu archivo URDF
urdf_path = "./timArm9DoF.urdf"

# Carga el URDF como string
with open(urdf_path, "r") as f:
    urdf_string = f.read()

# Convierte de URDF a MJCF usando el conversor interno de MuJoCo (si lo tienes integrado)
mjcf_model = mjcf.from_xml_string(urdf_string)

# Guarda el MJCF como XML
with open("robot_mujoco.xml", "w") as f:
    f.write(mjcf_model.to_xml_string())
