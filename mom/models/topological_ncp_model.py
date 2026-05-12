from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from mom.data.event_stream import SensorEvent
from mom.models.base import BodyStateModel, align_event_context


class TopologicalNCPCfCBodyStateModel(BodyStateModel):
    """Body-topology-aware liquid model.

    Each body part is a graph node with a shared CfC cell. Node states exchange
    messages along morphology edges, so the circuit is sparse over body topology
    instead of dense over a fixed Go2-specific layout.
    """

    def __init__(
        self,
        input_dim: int,
        sensor_dim: int,
        action_dim: int,
        body_parts: int,
        hidden_dim: int = 96,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(input_dim, sensor_dim, action_dim, body_parts, hidden_dim)
        try:
            from ncps.torch import CfCCell  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise ImportError("Install ncps to use topo_ncp_cfc: pip install ncps") from exc

        self.node_hidden = int(hidden_dim)
        self.event_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim + action_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.node_hidden),
        )
        self.body_embedding = nn.Parameter(torch.randn(body_parts, self.node_hidden) * 0.02)
        self.node_cell = CfCCell(self.node_hidden * 3, self.node_hidden)
        self.node_e = nn.Sequential(nn.Linear(self.node_hidden, self.node_hidden), nn.SiLU(), nn.Linear(self.node_hidden, 1), nn.Softplus())
        self.node_b_logits = nn.Sequential(nn.Linear(self.node_hidden, self.node_hidden), nn.SiLU(), nn.Linear(self.node_hidden, 1))
        self.sensor_head = nn.Sequential(
            nn.Linear(body_parts * self.node_hidden, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, sensor_dim),
        )
        adjacency = _adjacency_from_metadata(metadata or {}, body_parts)
        self.register_buffer("adjacency", torch.tensor(adjacency, dtype=torch.float32))
        self.initial = nn.Parameter(torch.zeros(body_parts, self.node_hidden))

    def encode_events(self, events: list[SensorEvent] | torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(events):
            raise TypeError("TopologicalNCPCfCBodyStateModel expects pre-encoded event features.")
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
        h = self.initial.to(query_times.device)
        adj = _row_normalize(self.adjacency.to(query_times.device))
        states = []
        prev_t = query_times[0]
        for idx, t in enumerate(query_times):
            dt = (t - prev_t).clamp(min=0.0)
            global_input = self.global_proj(torch.cat([aligned[idx], action_future[idx], t[None]], dim=-1))
            message = adj @ h
            node_input = torch.cat(
                [
                    global_input.unsqueeze(0).expand(self.body_parts, -1),
                    self.body_embedding.to(query_times.device),
                    message,
                ],
                dim=-1,
            )
            dt_nodes = dt.reshape(1, 1).expand(self.body_parts, 1)
            out = self.node_cell(node_input, h, dt_nodes)
            h = out[0] if isinstance(out, tuple) else out
            states.append(h)
            prev_t = t
        node_hidden = torch.stack(states, dim=0)
        flat = node_hidden.reshape(node_hidden.shape[0], -1)
        pred_s = self.sensor_head(flat)
        e = self.node_e(node_hidden).squeeze(-1)
        b_logits = self.node_b_logits(node_hidden).squeeze(-1)
        b = torch.sigmoid(b_logits)
        return {"pred_s": pred_s, "H": node_hidden, "E": e, "B": b, "B_logits": b_logits}


def _adjacency_from_metadata(metadata: dict[str, Any], body_parts: int) -> np.ndarray:
    names = list(metadata.get("body_parts") or metadata.get("morphology_config", {}).get("body_parts") or [])
    edges = metadata.get("morphology_graph", {}).get("edges") or metadata.get("topology_edges")
    adjacency = np.eye(body_parts, dtype=np.float32)
    if edges:
        name_to_idx = {name: idx for idx, name in enumerate(names)}
        for edge in edges:
            if isinstance(edge, dict):
                a, b = edge.get("source"), edge.get("target")
            else:
                a, b = edge[0], edge[1]
            ia = name_to_idx.get(a, a if isinstance(a, int) else None)
            ib = name_to_idx.get(b, b if isinstance(b, int) else None)
            if ia is not None and ib is not None and 0 <= int(ia) < body_parts and 0 <= int(ib) < body_parts:
                adjacency[int(ia), int(ib)] = 1.0
                adjacency[int(ib), int(ia)] = 1.0
        return adjacency

    root_idx = 0
    for candidate in ["base", "root", "torso", "trunk"]:
        if candidate in names:
            root_idx = names.index(candidate)
            break
    for idx in range(body_parts):
        adjacency[root_idx, idx] = 1.0
        adjacency[idx, root_idx] = 1.0
    return adjacency


def _row_normalize(adjacency: torch.Tensor) -> torch.Tensor:
    return adjacency / adjacency.sum(dim=-1, keepdim=True).clamp(min=1.0)
