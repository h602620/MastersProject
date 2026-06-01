from xml.etree import ElementTree as ET
from Models.MuJoCoObjects import MuJoCoBody, MuJoCoInertial, MuJoCoJoint, MuJoCoGeom

class MuJoCoXMLSerializer:
    """Converts MuJoCoBody trees into xml.etree.ElementTree elements."""

    def write_body(self, parent: ET.Element, body: MuJoCoBody) -> ET.Element:
        elem = ET.SubElement(parent, 'body')
        for k, v in body.to_xml_attribs().items():
            elem.set(k, v)

        if body.inertial:
            self._write_inertial(elem, body.inertial)

        for joint in body.joints:
            self._write_joint(elem, joint)

        for geom in body.geoms:
            self._write_geom(elem, geom)

        for path in body.include_files:
            inc = ET.SubElement(elem, 'include')
            inc.set('file', path)

        for child in body.children:
            self.write_body(elem, child)

        return elem

    def _write_inertial(self, parent: ET.Element, inertial: MuJoCoInertial) -> None:
        elem = ET.SubElement(parent, 'inertial')
        for k, v in inertial.to_xml_attribs().items():
            elem.set(k, v)

    def _write_joint(self, parent: ET.Element, joint: MuJoCoJoint) -> None:
        elem = ET.SubElement(parent, 'joint')
        for k, v in joint.to_xml_attribs().items():
            elem.set(k, v)

    def _write_geom(self, parent: ET.Element, geom: MuJoCoGeom) -> None:
        elem = ET.SubElement(parent, 'geom')
        for k, v in geom.to_xml_attribs().items():
            elem.set(k, v)
