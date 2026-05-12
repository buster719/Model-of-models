from __future__ import annotations


def tool_state_from_config(config: dict) -> dict | None:
    if not config.get("enabled", False):
        return None
    return {
        "attached": False,
        "length": float(config.get("length", 0.35)),
        "body_part_id": None,
    }

