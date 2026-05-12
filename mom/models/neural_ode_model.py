from __future__ import annotations

import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.base import BodyStateModel, align_event_context
from mom.models.boundary_head import BoundaryHead


class ContinuousTimeModel(BodyStateModel):
    """Shared placeholder interface for Neural ODE, LTC, CfC, and LNN variants."""

    def dynamics(self, h: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class NeuralODEBodyStateModel(ContinuousTimeModel):
    def __init__(self, input_dim: int, sensor_dim: int, action_dim: int, body_parts: int, hidden_dim: int = 96) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        self.event_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.initial = nn.Parameter(torch.zeros(hidden_dim))
        self.f = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim + action_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pred_head = nn.Linear(hidden_dim, sensor_dim)
        self.boundary = BoundaryHead(hidden_dim, body_parts)

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(events):
            raise TypeError("NeuralODEBodyStateModel expects pre-encoded event features.")
        return self.event_proj(events)

    def dynamics(self, h: torch.Tensor, control: torch.Tensor) -> torch.Tensor:
        return self.f(torch.cat([h, control], dim=-1))

    def predict(self, events: list[SensorEvent] | torch.Tensor, query_times: torch.Tensor, action_future: torch.Tensor) -> dict[str, torch.Tensor]:
        event_times = events[:, 0] if torch.is_tensor(events) and events.dim() == 2 else None
        event_context = self.encode_events(events)
        h = self.initial.to(query_times.device)
        states = []
        prev_t = query_times[0]
        aligned = align_event_context(event_context, query_times, event_times)
        for idx, t in enumerate(query_times):
            dt = (t - prev_t).clamp(min=0.0)
            control = torch.cat([aligned[idx], action_future[idx], t[None]], dim=-1)
            h = h + dt * self.dynamics(h, control)
            states.append(h)
            prev_t = t
        hidden = torch.stack(states, dim=0)
        pred_s = self.pred_head(hidden)
        boundary = self.boundary(hidden)
        return {"pred_s": pred_s, "H": hidden, "E": boundary["E"], "B": boundary["B"]}

