from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET


FAN_JOINT = "mom_fan_spin_joint"
RADAR_JOINT = "mom_radar_spin_joint"


def write_go2_with_physical_components(
    source_xml: str | Path,
    output_xml: str | Path,
    *,
    stone_radius: float = 0.05,
    stone_mass: float = 0.25,
) -> Path:
    """Write a Go2 XML copy with physical fan and radar rotor bodies.

    The added joints are passive MuJoCo hinge joints. The collection script drives
    them through qfrc_applied so the Go2 12-actuator controller remains unchanged.
    """

    source_xml = Path(source_xml)
    output_xml = Path(output_xml)
    tree = ET.parse(source_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(source_xml.parent.parent))
    base = _find_body(root, "base")
    if base is None:
        raise ValueError(f"Could not find base body in {source_xml}")

    if _find_body(root, "mom_fan_rotor") is None:
        base.append(_fan_body())
    if _find_body(root, "mom_radar_rotor") is None:
        base.append(_radar_body())
    worldbody = root.find("worldbody")
    if worldbody is not None and _find_body(root, "mom_rolling_stone") is None:
        worldbody.append(_rolling_stone_body(radius=stone_radius, mass=stone_mass))

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    _indent(root)
    tree.write(output_xml, encoding="utf-8", xml_declaration=False)
    return output_xml


def _fan_body() -> ET.Element:
    body = ET.Element("body", {"name": "mom_fan_rotor", "pos": "0.02 0 0.03"})
    ET.SubElement(
        body,
        "joint",
        {
            "name": FAN_JOINT,
            "type": "hinge",
            "axis": "1 0 0",
            "limited": "false",
            "damping": "0.000001",
            "armature": "0.00001",
            "frictionloss": "0.000001",
        },
    )
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": "0 0.002 0",
            "mass": "0.035",
            "diaginertia": "0.000006 0.000003 0.000006",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": "mom_fan_hub",
            "type": "cylinder",
            "size": "0.018 0.006",
            "quat": "0.7071068 0 0.7071068 0",
            "rgba": "0.02 0.02 0.02 1",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": "mom_fan_imbalance",
            "type": "sphere",
            "pos": "0 0.012 0",
            "size": "0.003",
            "rgba": "0.9 0.2 0.1 1",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        },
    )
    return body


def _radar_body() -> ET.Element:
    body = ET.Element("body", {"name": "mom_radar_rotor", "pos": "0.27 0 0.11"})
    ET.SubElement(
        body,
        "joint",
        {
            "name": RADAR_JOINT,
            "type": "hinge",
            "axis": "0 0 1",
            "limited": "false",
            "damping": "0.000003",
            "armature": "0.00005",
            "frictionloss": "0.000002",
        },
    )
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": "0.003 0 0",
            "mass": "0.22",
            "diaginertia": "0.00024 0.00024 0.00040",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": "mom_radar_disc",
            "type": "cylinder",
            "size": "0.045 0.025",
            "rgba": "0.05 0.08 0.1 1",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": "mom_radar_window",
            "type": "box",
            "pos": "0.035 0 0.006",
            "size": "0.012 0.018 0.006",
            "rgba": "0.1 0.7 0.9 1",
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        },
    )
    return body


def _rolling_stone_body(*, radius: float, mass: float) -> ET.Element:
    inertia = 0.4 * mass * radius * radius
    body = ET.Element("body", {"name": "mom_rolling_stone", "pos": f"1.2 0 {radius}"})
    ET.SubElement(body, "freejoint", {"name": "mom_rolling_stone_freejoint"})
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": f"{mass:.6f}",
            "diaginertia": f"{inertia:.8f} {inertia:.8f} {inertia:.8f}",
        },
    )
    ET.SubElement(
        body,
        "geom",
        {
            "name": "mom_rolling_stone_geom",
            "type": "sphere",
            "size": f"{radius:.6f}",
            "rgba": "0.25 0.23 0.20 1",
            "friction": "1.0 0.03 0.003",
            "condim": "6",
            "priority": "2",
        },
    )
    return body


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    return None


def _indent(elem: ET.Element, level: int = 0) -> None:
    pad = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = pad + "  "
        for child in elem:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = pad
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = pad
