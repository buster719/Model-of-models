from __future__ import annotations

import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.base import BodyStateModel, align_event_context
from mom.models.boundary_head import BoundaryHead


class TransformerBodyStateModel(BodyStateModel):
    def __init__(self, input_dim: int, sensor_dim: int, action_dim: int, body_parts: int, hidden_dim: int = 96) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        self.max_events = 1024
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.query_mlp = nn.Sequential(nn.Linear(hidden_dim + 1 + action_dim, hidden_dim), nn.SiLU())
        self.pred_head = nn.Linear(hidden_dim, sensor_dim)
        self.boundary = BoundaryHead(hidden_dim, body_parts)

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(events):
            raise TypeError("TransformerBodyStateModel expects pre-encoded event features.")
        features = events.unsqueeze(0) if events.dim() == 2 else events
        return self.encoder(self.input_proj(features)).squeeze(0)

    def predict(self, events: list[SensorEvent] | torch.Tensor, query_times: torch.Tensor, action_future: torch.Tensor) -> dict[str, torch.Tensor]:
        if torch.is_tensor(events) and events.dim() == 2 and events.shape[0] > self.max_events:
            idx = torch.linspace(0, events.shape[0] - 1, self.max_events, device=events.device).long()
            events = events[idx]
        event_times = events[:, 0] if torch.is_tensor(events) and events.dim() == 2 else None
        encoded = self.encode_events(events)
        context = align_event_context(encoded, query_times, event_times)
        hidden = self.query_mlp(torch.cat([context, query_times[:, None], action_future], dim=-1))
        pred_s = self.pred_head(hidden)
        boundary = self.boundary(hidden)
        return {"pred_s": pred_s, "H": hidden, "E": boundary["E"], "B": boundary["B"]}
