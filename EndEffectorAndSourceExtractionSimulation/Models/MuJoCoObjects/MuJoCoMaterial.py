from typing import Tuple, Optional

class MuJoCoMaterial:
    def __init__(self, 
                 name: str, 
                 rgba: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
                 specular: float = 0.5,
                 shininess: float = 0.5,
                 texture: Optional[str] = None,
                 reflectance: float = 0.0):
        self.name = name
        self.rgba = rgba
        self.specular = specular
        self.shininess = shininess
        self.texture = texture
        self.reflectance = reflectance

    def to_xml_attribs(self) -> dict:
        attribs = {
            'name': self.name,
            'rgba': f"{self.rgba[0]} {self.rgba[1]} {self.rgba[2]} {self.rgba[3]}",
            'specular': str(self.specular),
            'shininess': str(self.shininess),
        }
        if self.texture:
            attribs['texture'] = self.texture
        if self.reflectance:
            attribs['reflectance'] = str(self.reflectance)
        return attribs