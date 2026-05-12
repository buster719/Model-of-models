from __future__ import annotations

import numpy as np


def tool_incorporation(boundary: np.ndarray, tool_mask: np.ndarray | None = None, **_: object) -> dict[str, float]:
    if tool_mask is None or tool_mask.sum() == 0:
        return {"tool_incorporation": 0.0}
    return {"tool_incorporation": float(boundary[tool_mask > 0].mean())}

