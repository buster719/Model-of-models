from __future__ import annotations

from xml.etree.ElementTree import Element, SubElement, tostring


def _add_geom(parent: Element, name: str, pos: str, size: str, rgba: str) -> None:
    SubElement(
        parent,
        "geom",
        {
            "name": name,
            "type": "capsule",
            "fromto": f"{pos} 0.09 0 0",
            "size": size,
            "rgba": rgba,
            "friction": "1.3 0.08 0.02",
            "contype": "1",
            "conaffinity": "1",
        },
    )


def _add_touch_site(parent: Element, name: str) -> None:
    SubElement(parent, "site", {"name": name, "pos": "0 0 0", "size": "0.055", "rgba": "0.9 0.2 0.2 0.25"})


def generate_worm_xml(config: dict) -> str:
    env = config.get("env", {})
    worm = config.get("worm", {})
    segments = int(env.get("segments", 6))
    segment_length = float(worm.get("segment_length", 0.18))
    radius = float(worm.get("segment_radius", 0.045))
    root_free = bool(worm.get("root_free", True))
    damping = str(max(float(worm.get("joint_damping", 0.08)), 0.25))
    stiffness = str(min(float(worm.get("joint_stiffness", 0.35)), 0.2))

    mujoco = Element("mujoco", {"model": "mom_phase1_worm"})
    SubElement(mujoco, "option", {"timestep": str(env.get("dt", 0.01)), "gravity": "0 0 -9.81", "integrator": "implicit"})
    worldbody = SubElement(mujoco, "worldbody")
    SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "4 4 0.05",
            "rgba": "0.82 0.84 0.86 1",
            "friction": "1.2 0.08 0.02",
        },
    )
    body = SubElement(worldbody, "body", {"name": "seg0", "pos": "0 0 0.08"})
    if root_free:
        SubElement(body, "freejoint", {"name": "root_free"})
    _add_geom(body, "seg0_geom", f"{-segment_length / 2} 0 0", str(radius), "0.2 0.5 0.8 1")
    _add_touch_site(body, "seg0_touch_site")

    parent = body
    for idx in range(1, segments):
        child = SubElement(parent, "body", {"name": f"seg{idx}", "pos": f"{segment_length} 0 0"})
        SubElement(
            child,
            "joint",
            {
                "name": f"joint{idx - 1}",
                "type": "hinge",
                "axis": "0 0 1",
                "limited": "true",
                "range": "-55 55",
                "damping": damping,
                "stiffness": stiffness,
                "armature": "0.02",
            },
        )
        _add_geom(child, f"seg{idx}_geom", f"{-segment_length / 2} 0 0", str(radius), "0.2 0.5 0.8 1")
        _add_touch_site(child, f"seg{idx}_touch_site")
        parent = child

    actuator = SubElement(mujoco, "actuator")
    for idx in range(segments - 1):
        SubElement(actuator, "motor", {"name": f"motor{idx}", "joint": f"joint{idx}", "gear": "0.2", "ctrlrange": "-1 1"})

    sensor = SubElement(mujoco, "sensor")
    for idx in range(segments - 1):
        SubElement(sensor, "jointpos", {"name": f"joint{idx}_pos", "joint": f"joint{idx}"})
        SubElement(sensor, "jointvel", {"name": f"joint{idx}_vel", "joint": f"joint{idx}"})
        SubElement(sensor, "actuatorfrc", {"name": f"motor{idx}_force", "actuator": f"motor{idx}"})
    for idx in range(segments):
        SubElement(sensor, "touch", {"name": f"seg{idx}_touch", "site": f"seg{idx}_touch_site"})

    return tostring(mujoco, encoding="unicode")
