from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SensorEvent:
    t: float
    sensor_id: int
    modality: str
    value: np.ndarray
    body_part_id: int | None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["value"] = np.asarray(self.value, dtype=float).tolist()
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "SensorEvent":
        return cls(
            t=float(payload["t"]),
            sensor_id=int(payload["sensor_id"]),
            modality=str(payload["modality"]),
            value=np.asarray(payload["value"], dtype=np.float32),
            body_part_id=payload.get("body_part_id"),
        )


@dataclass
class TrajectoryBatch:
    events: list[SensorEvent]
    query_times: np.ndarray
    ground_truth_state: dict[str, np.ndarray]
    ground_truth_body_mask: np.ndarray
    perturbation_log: list[dict[str, Any]]
    morphology_config: dict[str, Any]
    tool_state: dict[str, Any] | None


class EventLogger:
    def __init__(self) -> None:
        self.events: list[SensorEvent] = []

    def append(
        self,
        t: float,
        sensor_id: int,
        modality: str,
        value: np.ndarray | float | list[float],
        body_part_id: int | None,
    ) -> None:
        self.events.append(
            SensorEvent(
                t=float(t),
                sensor_id=int(sensor_id),
                modality=modality,
                value=np.atleast_1d(np.asarray(value, dtype=np.float32)),
                body_part_id=body_part_id,
            )
        )

    def sorted_events(self) -> list[SensorEvent]:
        return sorted(self.events, key=lambda event: (event.t, event.sensor_id))

    def write_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for event in self.sorted_events():
                handle.write(json.dumps(event.to_json()) + "\n")


def read_events_jsonl(path: str | Path) -> list[SensorEvent]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [SensorEvent.from_json(json.loads(line)) for line in handle if line.strip()]


def modality_vocab(events: list[SensorEvent]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(sorted({event.modality for event in events}))}

