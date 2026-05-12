from __future__ import annotations

import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.base import BodyStateModel, align_event_context
from mom.models.boundary_head import BoundaryHead


class NCPSBodyStateModel(BodyStateModel):
    def __init__(
        self,
        input_dim: int,
        sensor_dim: int,
        action_dim: int,
        body_parts: int,
        hidden_dim: int = 96,
        cell_type: str = "cfc",
        wiring_type: str = "dense",
    ) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        try:
            from ncps import wirings  # type: ignore
            from ncps.torch import CfC, LTC  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("Install ncps to use real CfC/LTC/NCP models: pip install ncps") from exc

        self.event_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        rnn_input_dim = hidden_dim + action_dim + 1
        cell_cls = {"cfc": CfC, "ltc": LTC}[cell_type]
        if wiring_type == "ncp":
            units = max(hidden_dim * 2, hidden_dim + 16)
            wiring = wirings.AutoNCP(units, hidden_dim)
            self.rnn = cell_cls(rnn_input_dim, wiring, batch_first=True, return_sequences=True)
        else:
            self.rnn = cell_cls(rnn_input_dim, hidden_dim, batch_first=True, return_sequences=True)
        self.pred_head = nn.Linear(hidden_dim, sensor_dim)
        self.boundary = BoundaryHead(hidden_dim, body_parts)

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(events):
            raise TypeError("NCPSBodyStateModel expects pre-encoded event features.")
        return self.event_proj(events)

    def predict(
        self,
        events: list[SensorEvent] | torch.Tensor,
        query_times: torch.Tensor,
        action_future: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        event_times = events[:, 0] if torch.is_tensor(events) and events.dim() == 2 else None
        event_context = self.encode_events(events)
        aligned = align_event_context(event_context, query_times, event_times)
        inputs = torch.cat([aligned, action_future, query_times[:, None]], dim=-1)
        output = self.rnn(inputs.unsqueeze(0))
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.squeeze(0)
        pred_s = self.pred_head(hidden)
        boundary = self.boundary(hidden)
        return {"pred_s": pred_s, "H": hidden, "E": boundary["E"], "B": boundary["B"]}


class CfCBodyStateModel(NCPSBodyStateModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs, cell_type="cfc", wiring_type="dense")


class LTCBodyStateModel(NCPSBodyStateModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs, cell_type="ltc", wiring_type="dense")


class NCPCfCBodyStateModel(NCPSBodyStateModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs, cell_type="cfc", wiring_type="ncp")


class NCPLTCBodyStateModel(NCPSBodyStateModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs, cell_type="ltc", wiring_type="ncp")
