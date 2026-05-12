from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from mom.data.event_stream import SensorEvent


class BodyStateModel(nn.Module, ABC):
    def __init__(self, input_dim: int, sensor_dim: int, action_dim: int, body_parts: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.sensor_dim = sensor_dim
        self.action_dim = action_dim
        self.body_parts = body_parts
        self.hidden_dim = hidden_dim

    @abstractmethod
    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        ...

    @abstractmethod
    def predict(
        self,
        events: list[SensorEvent] | torch.Tensor,
        query_times: torch.Tensor,
        action_future: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ...


def align_event_context(encoded: torch.Tensor, query_times: torch.Tensor, event_times: torch.Tensor | None = None) -> torch.Tensor:
    if encoded.dim() == 3:
        encoded = encoded.squeeze(0)
    if event_times is None:
        idx = torch.linspace(0, encoded.shape[0] - 1, query_times.shape[0], device=encoded.device).long()
    else:
        idx = torch.searchsorted(event_times.to(encoded.device).contiguous(), query_times.to(encoded.device), right=True) - 1
        idx = idx.clamp(0, encoded.shape[0] - 1)
    return encoded[idx]
