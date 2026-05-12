from __future__ import annotations

import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.neural_ode_model import NeuralODEBodyStateModel


class LNNBodyStateModel(NeuralODEBodyStateModel):
    """Legacy minimal LNN-style continuous-time placeholder.

    Use cfc/ltc/ncp_cfc/ncp_ltc for real ncps-backed liquid models.
    """

    def __init__(self, input_dim: int, sensor_dim: int, action_dim: int, body_parts: int, hidden_dim: int = 96) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        self.tau = nn.Parameter(torch.ones(hidden_dim))
        self.gate = nn.Sequential(nn.Linear(hidden_dim + hidden_dim + action_dim + 1, hidden_dim), nn.Sigmoid())

    def dynamics(self, h: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        raw = self.f(torch.cat([h, control], dim=-1))
        gate = self.gate(torch.cat([h, control], dim=-1))
        tau = torch.nn.functional.softplus(self.tau) + 1e-3
        return gate * (raw - h) / tau

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        return super().encode_events(events)
