from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mom.data.event_stream import EventLogger, TrajectoryBatch


LEG_NAMES = ["FL", "FR", "RL", "RR"]
BODY_PARTS = ["base", *LEG_NAMES]
PULSE_PARTS = ["fan", "radar"]
PULSE_CHANNELS = [
    "phase_sin",
    "phase_cos",
    "norm_vel",
    "reaction_torque_x",
    "reaction_torque_y",
    "reaction_torque_z",
    "imbalance_force",
]
GO2_ACTION_DIM = 12


def joint_body_part(joint_idx: int) -> int:
    return 1 + joint_idx // 3


def build_go2_batch(
    *,
    query_times: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    actuator_force: np.ndarray | None,
    foot_contact: np.ndarray,
    root_pos: np.ndarray | None,
    root_vel: np.ndarray | None,
    actions: np.ndarray | None,
    imu_orientation: np.ndarray | None = None,
    imu_gyro: np.ndarray | None = None,
    imu_accel: np.ndarray | None = None,
    pulse_state: np.ndarray | None = None,
    source: str,
    metadata_extra: dict[str, Any] | None = None,
) -> TrajectoryBatch:
    """Build the standard Phase 1 Go2 batch from rollout or dataset arrays."""

    query_times = np.asarray(query_times, dtype=np.float32).reshape(-1)
    steps = int(query_times.shape[0])
    joint_pos = _as_2d("joint_pos", joint_pos, steps, GO2_ACTION_DIM)
    joint_vel = _as_2d("joint_vel", joint_vel, steps, GO2_ACTION_DIM)
    foot_contact = _as_2d("foot_contact", foot_contact, steps, len(LEG_NAMES))
    actuator_force = _optional_2d(actuator_force, steps, GO2_ACTION_DIM)
    root_pos = _optional_2d(root_pos, steps, 3)
    root_vel = _optional_2d(root_vel, steps, 3)
    actions = _optional_2d(actions, steps, GO2_ACTION_DIM)
    imu_orientation = _optional_quat(imu_orientation, steps)
    imu_gyro = _optional_2d(imu_gyro, steps, 3)
    imu_accel = _optional_2d(imu_accel, steps, 3)
    pulse_state = (
        None
        if pulse_state is None
        else _as_2d("pulse_state", pulse_state, steps, len(PULSE_PARTS) * len(PULSE_CHANNELS))
    )

    sensor_blocks = [joint_pos, joint_vel, actuator_force, foot_contact, root_pos, root_vel, imu_orientation, imu_gyro, imu_accel]
    body_parts = list(BODY_PARTS)
    if pulse_state is not None:
        sensor_blocks.append(pulse_state)
        body_parts.extend(PULSE_PARTS)

    sensor_state = np.concatenate(sensor_blocks, axis=1)
    logger = EventLogger()
    for step, t in enumerate(query_times):
        for idx in range(GO2_ACTION_DIM):
            body_part = joint_body_part(idx)
            logger.append(float(t), 20_000 + idx, "joint_pos", joint_pos[step, idx], body_part)
            logger.append(float(t), 30_000 + idx, "joint_vel", joint_vel[step, idx], body_part)
            logger.append(float(t), 40_000 + idx, "force", actuator_force[step, idx], body_part)
            logger.append(float(t), 10_000 + idx, "action", actions[step, idx], body_part)
        for leg_idx, value in enumerate(foot_contact[step]):
            logger.append(float(t), 60_000 + leg_idx, "foot_contact", value, leg_idx + 1)
        logger.append(float(t), 50_000, "root_pos", root_pos[step], 0)
        logger.append(float(t), 50_001, "root_vel", root_vel[step], 0)
        logger.append(float(t), 52_000, "imu_orientation", imu_orientation[step], 0)
        logger.append(float(t), 52_001, "imu_gyro", imu_gyro[step], 0)
        logger.append(float(t), 52_002, "imu_accel", imu_accel[step], 0)
        if pulse_state is not None:
            for pulse_idx, part_name in enumerate(PULSE_PARTS):
                body_part = len(BODY_PARTS) + pulse_idx
                offset = pulse_idx * len(PULSE_CHANNELS)
                logger.append(float(t), 70_000 + pulse_idx, "pulse_phase", pulse_state[step, offset : offset + 2], body_part)
                logger.append(float(t), 71_000 + pulse_idx, "pulse_vel", pulse_state[step, offset + 2], body_part)
                logger.append(
                    float(t),
                    72_000 + pulse_idx,
                    "pulse_reaction_torque",
                    pulse_state[step, offset + 3 : offset + 6],
                    body_part,
                )
                logger.append(float(t), 73_000 + pulse_idx, "pulse_imbalance_force", pulse_state[step, offset + 6], body_part)

    morphology_config = {"robot": "unitree_go2", "source": source, "body_parts": body_parts}
    if metadata_extra:
        morphology_config.update(metadata_extra)

    return TrajectoryBatch(
        events=logger.sorted_events(),
        query_times=query_times,
        ground_truth_state={
            "qpos": joint_pos,
            "qvel": joint_vel,
            "forces": actuator_force,
            "touches": foot_contact,
            "sensor_state": sensor_state.astype(np.float32),
            "actions": actions,
            "root_pos": root_pos,
            "root_vel": root_vel,
            "imu_orientation": imu_orientation,
            "imu_gyro": imu_gyro,
            "imu_accel": imu_accel,
            "external_mask": np.zeros((steps, len(body_parts)), dtype=np.float32),
            **({} if pulse_state is None else {"pulse_state": pulse_state.astype(np.float32)}),
        },
        ground_truth_body_mask=np.ones((steps, len(body_parts)), dtype=np.float32),
        perturbation_log=[],
        morphology_config=morphology_config,
        tool_state=None,
    )


def load_go2_npz(path: str | Path, source: str = "go2_npz") -> TrajectoryBatch:
    """Load a normalized Go2 NPZ into the Phase 1 dataset format.

    Required arrays: joint_pos, joint_vel, foot_contact.
    Optional arrays: query_times, actuator_force, root_pos, root_vel, actions.
    """

    path = Path(path)
    data = np.load(path)
    joint_pos = data["joint_pos"]
    steps = int(joint_pos.shape[0])
    query_times = data["query_times"] if "query_times" in data else np.arange(steps, dtype=np.float32) * 0.01
    return build_go2_batch(
        query_times=query_times,
        joint_pos=joint_pos,
        joint_vel=data["joint_vel"],
        actuator_force=data["actuator_force"] if "actuator_force" in data else None,
        foot_contact=data["foot_contact"],
        root_pos=data["root_pos"] if "root_pos" in data else None,
        root_vel=data["root_vel"] if "root_vel" in data else None,
        actions=data["actions"] if "actions" in data else None,
        imu_orientation=data["imu_orientation"] if "imu_orientation" in data else None,
        imu_gyro=data["imu_gyro"] if "imu_gyro" in data else None,
        imu_accel=data["imu_accel"] if "imu_accel" in data else None,
        pulse_state=data["pulse_state"] if "pulse_state" in data else None,
        source=source,
        metadata_extra={"raw_path": str(path)},
    )


def make_rotating_pulse_state(
    query_times: np.ndarray,
    *,
    fan_hz: float = 42.0,
    radar_hz: float = 8.0,
    velocity_scale_hz: float = 50.0,
    fan_torque_nm: float = 0.015,
    radar_torque_nm: float = 0.006,
    fan_imbalance_force_n: float = 0.12,
    radar_imbalance_force_n: float = 0.03,
) -> np.ndarray:
    """Return physical pulse proprioception for fan and radar.

    Per mechanism: phase sin/cos, normalized angular velocity, reaction torque xyz,
    and scalar imbalance force. Torque/force values are normalized to stay near
    the scale of the rest of the sensor vector.
    """

    t = np.asarray(query_times, dtype=np.float32).reshape(-1)
    fan_omega = np.float32(2.0 * np.pi * fan_hz)
    radar_omega = np.float32(2.0 * np.pi * radar_hz)
    velocity_scale_hz = max(float(velocity_scale_hz), 1e-6)
    fan_phase = fan_omega * t
    radar_phase = radar_omega * t
    fan_torque = fan_torque_nm * np.sin(fan_phase)
    radar_torque = radar_torque_nm * np.sin(radar_phase + 0.5)
    return np.stack(
        [
            np.sin(fan_phase),
            np.cos(fan_phase),
            np.full_like(t, fan_hz / velocity_scale_hz),
            np.zeros_like(t),
            0.25 * fan_torque,
            fan_torque,
            np.full_like(t, fan_imbalance_force_n),
            np.sin(radar_phase),
            np.cos(radar_phase),
            np.full_like(t, radar_hz / velocity_scale_hz),
            0.35 * radar_torque,
            np.zeros_like(t),
            radar_torque,
            np.full_like(t, radar_imbalance_force_n),
        ],
        axis=1,
    ).astype(np.float32)


def _as_2d(name: str, value: np.ndarray, steps: int, dim: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (steps, dim):
        raise ValueError(f"{name} must have shape {(steps, dim)}, got {array.shape}")
    return np.nan_to_num(array).astype(np.float32)


def _optional_2d(value: np.ndarray | None, steps: int, dim: int) -> np.ndarray:
    if value is None:
        return np.zeros((steps, dim), dtype=np.float32)
    return _as_2d("optional array", value, steps, dim)


def _optional_quat(value: np.ndarray | None, steps: int) -> np.ndarray:
    if value is None:
        quat = np.zeros((steps, 4), dtype=np.float32)
        quat[:, 0] = 1.0
        return quat
    return _as_2d("imu_orientation", value, steps, 4)
