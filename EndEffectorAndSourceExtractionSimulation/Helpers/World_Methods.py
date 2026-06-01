import xml.etree.ElementTree as ET

def add_lighting(worldbody: ET.Element) -> None:
    """Add lighting to the worldbody"""
    light = ET.SubElement(worldbody, 'light')
    light.set('name', 'light1')
    light.set('diffuse', '0.8 0.8 0.8')
    light.set('pos', '0 0 0.1')
    light.set('dir', '0 0 -1')
