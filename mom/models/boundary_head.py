from __future__ import annotations

import torch
from torch import nn


class BoundaryHead(nn.Module):
    def __init__(self, hidden_dim: int, body_parts: int) -> None:
        super().__init__()
        self.error_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, body_parts))
        self.boundary_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, body_parts))

    def forward(self, hidden: torch.Tensor, pred_error: torch.Tensor | None = None, external_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        raw_error = torch.nn.functional.softplus(self.error_head(hidden))
        if pred_error is not None:
            raw_error = 0.5 * raw_error + 0.5 * pred_error
        unexplained = raw_error if external_mask is None else raw_error * (1.0 + external_mask)
        logits = self.boundary_head(hidden) - unexplained
        return {"E": raw_error, "B_logits": logits, "B": torch.sigmoid(logits)}
