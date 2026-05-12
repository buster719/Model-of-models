from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from mom.data.event_stream import SensorEvent, read_events_jsonl


def load_metadata(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def events_to_feature_tensor(
    events: list[SensorEvent],
    metadata: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    modality_to_idx = metadata["modality_to_idx"]
    max_value_dim = int(metadata["max_value_dim"])
    feature_dim = 1 + len(modality_to_idx) + 1 + max_value_dim
    features = np.zeros((len(events), feature_dim), dtype=np.float32)
    times = np.zeros((len(events),), dtype=np.float32)

    for row, event in enumerate(events):
        times[row] = event.t
        features[row, 0] = event.t
        features[row, 1 + modality_to_idx[event.modality]] = 1.0
        features[row, 1 + len(modality_to_idx)] = -1.0 if event.body_part_id is None else event.body_part_id
        value = np.asarray(event.value, dtype=np.float32).reshape(-1)
        value_len = min(max_value_dim, value.shape[0])
        value_start = feature_dim - max_value_dim
        features[row, value_start : value_start + value_len] = value[:value_len]

    return torch.from_numpy(features), torch.from_numpy(times)


def body_sensor_mask_from_metadata(metadata: dict[str, Any]) -> torch.Tensor:
    if "body_sensor_mask" in metadata:
        return torch.tensor(metadata["body_sensor_mask"], dtype=torch.float32)
    segments = int(metadata["segments"])
    action_dim = int(metadata["action_dim"])
    sensor_dim = int(metadata["sensor_dim"])
    mask = np.zeros((segments, sensor_dim), dtype=np.float32)
    offset = 0
    for _ in range(3):
        for joint_idx in range(action_dim):
            mask[min(joint_idx + 1, segments - 1), offset + joint_idx] = 1.0
        offset += action_dim
    for seg_idx in range(min(segments, sensor_dim - offset)):
        mask[seg_idx, offset + seg_idx] = 1.0
    return torch.from_numpy(mask)


class WormTrajectoryDataset(Dataset):
    def __init__(
        self,
        events_path: str | Path,
        metadata_path: str | Path,
        trajectory_path: str | Path,
    ) -> None:
        self.events = read_events_jsonl(events_path)
        self.metadata = load_metadata(metadata_path)
        self.trajectory = np.load(trajectory_path)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index != 0:
            raise IndexError(index)
        features, event_times = events_to_feature_tensor(self.events, self.metadata)
        return {
            "events": self.events,
            "features": features,
            "event_times": event_times,
            "query_times": torch.from_numpy(self.trajectory["query_times"].astype(np.float32)),
            "target": torch.from_numpy(self.trajectory["sensor_state"].astype(np.float32)),
            "body_mask": torch.from_numpy(self.trajectory["body_mask"].astype(np.float32)),
            "external_mask": torch.from_numpy(self.trajectory["external_mask"].astype(np.float32)),
            "body_sensor_mask": body_sensor_mask_from_metadata(self.metadata),
            "action_future": torch.from_numpy(self.trajectory["actions"].astype(np.float32)),
        }
