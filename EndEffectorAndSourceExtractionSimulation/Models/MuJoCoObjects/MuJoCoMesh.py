from typing import Tuple

class MuJoCoMesh:
    def __init__(self, 
                 name: str, 
                 file: str,
                 scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.name = name
        self.file = file
        self.scale = scale

    def to_xml_attribs(self) -> dict:
        return {
            'name': self.name,
            'file': self.file,
            'scale': f"{self.scale[0]} {self.scale[1]} {self.scale[2]}"
        }


