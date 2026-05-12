from __future__ import annotations

import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.base import BodyStateModel, align_event_context
from mom.models.boundary_head import BoundaryHead


class GRUBodyStateModel(BodyStateModel):
    def __init__(self, input_dim: int, sensor_dim: int, action_dim: int, body_parts: int, hidden_dim: int = 96) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        self.event_encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1 + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.pred_head = nn.Linear(hidden_dim, sensor_dim)
        self.boundary = BoundaryHead(hidden_dim, body_parts)

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(events):
            raise TypeError("GRUBodyStateModel expects pre-encoded event features.")
        features = events.unsqueeze(0) if events.dim() == 2 else events
        encoded, _ = self.event_encoder(features)
        return encoded.squeeze(0)

    def predict(
        self,
        events: list[SensorEvent] | torch.Tensor,
        query_times: torch.Tensor,
        action_future: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        event_times = events[:, 0] if torch.is_tensor(events) and events.dim() == 2 else None
        encoded = self.encode_events(events)
        context = align_event_context(encoded, query_times, event_times)
        query = torch.cat([context, query_times[:, None], action_future], dim=-1)
        hidden = self.query_mlp(query)
        pred_s = self.pred_head(hidden)
        boundary = self.boundary(hidden)
        return {"pred_s": pred_s, "H": hidden, "E": boundary["E"], "B": boundary["B"]}

