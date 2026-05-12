from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Perturbation:
    start: float
    end: float
    body_part_id: int
    force: np.ndarray

    def active(self, t: float) -> bool:
        return self.start <= t <= self.end

    def to_json(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "body_part_id": self.body_part_id,
            "force": self.force.tolist(),
        }


def make_random_perturbations(config: dict, duration: float, segments: int, seed: int) -> list[Perturbation]:
    if not config.get("enabled", True):
        return []
    rng = np.random.default_rng(seed + 11)
    count = int(config.get("count", 4))
    min_force = float(config.get("min_force", 0.5))
    max_force = float(config.get("max_force", 2.0))
    pulse_duration = float(config.get("duration", 0.12))
    perturbations: list[Perturbation] = []
    for _ in range(count):
        start = float(rng.uniform(0.5, max(0.6, duration - pulse_duration - 0.2)))
        magnitude = float(rng.uniform(min_force, max_force))
        angle = float(rng.uniform(-np.pi, np.pi))
        force = np.array([np.cos(angle) * magnitude, np.sin(angle) * magnitude, 0.0], dtype=np.float32)
        perturbations.append(
            Perturbation(
                start=start,
                end=start + pulse_duration,
                body_part_id=int(rng.integers(0, segments)),
                force=force,
            )
        )
    return sorted(perturbations, key=lambda item: item.start)


def external_mask(times: np.ndarray, perturbations: list[Perturbation], segments: int) -> np.ndarray:
    mask = np.zeros((len(times), segments), dtype=np.float32)
    for perturbation in perturbations:
        active = (times >= perturbation.start) & (times <= perturbation.end)
        mask[active, perturbation.body_part_id] = 1.0
    return mask

