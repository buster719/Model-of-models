from __future__ import annotations

from pathlib import Path


def write_dashboard_stub(output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "dashboard.md"
    path.write_text(
        "# MoM Phase 1 Dashboard\n\nSee `prediction_error.png` and `boundary.png` in each run directory.\n",
        encoding="utf-8",
    )
    return path

