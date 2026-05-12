from __future__ import annotations

from pathlib import Path


def render_placeholder(output_path: str | Path) -> None:
    Path(output_path).write_text("MuJoCo rendering hook placeholder for Phase 1.\n", encoding="utf-8")

