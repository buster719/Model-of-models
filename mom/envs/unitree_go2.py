from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mom.data.go2_sources import PULSE_CHANNELS
from mom.data.event_stream import EventLogger, TrajectoryBatch, modality_vocab
from mom.envs.perturbations import external_mask, make_random_perturbations


LEG_NAMES = ["FL", "FR", "RL", "RR"]
JOINT_NAMES = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]


class Go2TrotPolicy:
    def __init__(self, config: dict[str, Any], action_dim: int) -> None:
        self.config = config
        self.action_dim = action_dim

    def desired_qpos(self, t: float) -> np.ndarray:
        freq = float(self.config.get("frequency_hz", 1.4))
        hip_abduction = float(self.config.get("hip_abduction", 0.05))
        thigh_amp = float(self.config.get("thigh_amplitude", 0.35))
        calf_amp = float(self.config.get("calf_amplitude", 0.55))
        phases = {"FL": 0.0, "RR": 0.0, "FR": np.pi, "RL": np.pi}
        desired = []
        for leg in LEG_NAMES:
            phase = 2 * np.pi * freq * t + phases[leg]
            side = 1.0 if leg in {"FL", "RL"} else -1.0
            desired.extend(
                [
                    side * hip_abduction,
                    0.65 + thigh_amp * np.sin(phase),
                    -1.25 + calf_amp * np.sin(phase + 0.65),
                ]
            )
        return np.asarray(desired, dtype=np.float32)

    def action(self, t: float, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        kp = float(self.config.get("kp", 22.0))
        kd = float(self.config.get("kd", 1.2))
        torque = kp * (self.desired_qpos(t) - qpos) - kd * qvel
        return torque.astype(np.float32)


class UnitreeGo2Env:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        env_config = config.get("env", {})
        self.dt = float(env_config.get("dt", 0.01))
        self.duration = float(env_config.get("duration", 8.0))
        self.seed = int(env_config.get("seed", 0))
        self.body_parts = config.get("go2", {}).get("body_parts", ["base", *LEG_NAMES])
        self.segments = len(self.body_parts)
        self.action_dim = 12
        self.policy = Go2TrotPolicy(config.get("policy", {}), self.action_dim)
        self.perturbations = make_random_perturbations(
            config.get("perturbations", {}), self.duration, self.segments, self.seed
        )

    def _xml_path(self) -> Path:
        raw = self.config.get("go2", {}).get("menagerie_path", "~/.cache/mom_phase1/mujoco_menagerie/unitree_go2/scene.xml")
        return Path(raw).expanduser()

    def collect(self) -> TrajectoryBatch:
        import mujoco  # type: ignore

        xml_path = self._xml_path()
        if not xml_path.exists():
            raise FileNotFoundError(f"Unitree Go2 XML not found: {xml_path}")
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        model.opt.timestep = self.dt
        data = mujoco.MjData(model)

        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
        qpos_adrs = np.asarray([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32)
        qvel_adrs = np.asarray([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32)
        body_ids = {
            "base": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base"),
            "FL": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "FL_calf"),
            "FR": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "FR_calf"),
            "RL": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "RL_calf"),
            "RR": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "RR_calf"),
        }
        foot_geom_ids = {
            leg: [
                geom_id
                for geom_id in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith(f"{leg}_foot")
            ]
            for leg in LEG_NAMES
        }
        return self._simulate(mujoco, model, data, qpos_adrs, qvel_adrs, body_ids, foot_geom_ids)

    def _simulate(self, mujoco, model, data, qpos_adrs, qvel_adrs, body_ids, foot_geom_ids) -> TrajectoryBatch:
        query_times = np.arange(0.0, self.duration, self.dt, dtype=np.float32)
        qpos = np.zeros((len(query_times), self.action_dim), dtype=np.float32)
        qvel = np.zeros_like(qpos)
        forces = np.zeros_like(qpos)
        contacts = np.zeros((len(query_times), len(LEG_NAMES)), dtype=np.float32)
        root_pos = np.zeros((len(query_times), 3), dtype=np.float32)
        root_vel = np.zeros((len(query_times), 3), dtype=np.float32)
        actions = np.zeros_like(qpos)
        logger = EventLogger()

        settle_steps = int(self.config.get("go2", {}).get("settle_steps", 50))
        for _ in range(settle_steps):
            mujoco.mj_step(model, data)

        prop_period = 1.0 / float(self.config["env"].get("proprio_frequency_hz", 100))
        contact_period = 1.0 / float(self.config["env"].get("contact_frequency_hz", 100))
        action_period = 1.0 / float(self.config["env"].get("action_frequency_hz", 50))
        last_emit = {"prop": -1e9, "contact": -1e9, "action": -1e9}
        locomotion_speed = float(self.config.get("policy", {}).get("locomotion_speed", 0.12))
        kinematic_advance = bool(self.config.get("policy", {}).get("kinematic_advance", False))

        for step, t in enumerate(query_times):
            current_qpos = np.asarray(data.qpos[qpos_adrs], dtype=np.float32)
            current_qvel = np.asarray(data.qvel[qvel_adrs], dtype=np.float32)
            action = self.policy.action(float(t), current_qpos, current_qvel)
            data.ctrl[:] = np.clip(action, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            data.xfrc_applied[:] = 0.0

            speed_wave = 0.5 + 0.5 * max(0.0, float(np.sin(2 * np.pi * float(self.config.get("policy", {}).get("frequency_hz", 1.4)) * t)))
            if kinematic_advance and model.nq >= 7:
                data.qpos[0] += locomotion_speed * speed_wave * self.dt

            for perturbation in self.perturbations:
                if perturbation.active(float(t)):
                    part_name = self.body_parts[perturbation.body_part_id]
                    body_id = body_ids.get(part_name, body_ids["base"])
                    data.xfrc_applied[body_id, :3] += perturbation.force

            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

            qpos[step] = np.asarray(data.qpos[qpos_adrs], dtype=np.float32)
            qvel[step] = np.asarray(data.qvel[qvel_adrs], dtype=np.float32)
            forces[step] = np.asarray(data.actuator_force[: self.action_dim], dtype=np.float32)
            root_pos[step] = np.asarray(data.xpos[body_ids["base"]], dtype=np.float32)
            root_vel[step] = np.asarray(data.cvel[body_ids["base"], 3:6], dtype=np.float32)
            actions[step] = data.ctrl.astype(np.float32)

            foot_contact = self._foot_contacts(data, foot_geom_ids)
            contacts[step] = foot_contact

            if t - last_emit["action"] >= action_period - 1e-9:
                for idx, value in enumerate(actions[step]):
                    logger.append(float(t), 10_000 + idx, "action", value, self._joint_body_part(idx))
                last_emit["action"] = float(t)
            if t - last_emit["prop"] >= prop_period - 1e-9:
                for idx in range(self.action_dim):
                    body_part = self._joint_body_part(idx)
                    logger.append(float(t), 20_000 + idx, "joint_pos", qpos[step, idx], body_part)
                    logger.append(float(t), 30_000 + idx, "joint_vel", qvel[step, idx], body_part)
                    logger.append(float(t), 40_000 + idx, "force", forces[step, idx], body_part)
                logger.append(float(t), 50_000, "root_pos", root_pos[step], 0)
                logger.append(float(t), 50_001, "root_vel", root_vel[step], 0)
                last_emit["prop"] = float(t)
            if t - last_emit["contact"] >= contact_period - 1e-9:
                for leg_idx, value in enumerate(foot_contact):
                    logger.append(float(t), 60_000 + leg_idx, "foot_contact", value, leg_idx + 1)
                last_emit["contact"] = float(t)

        qpos = np.clip(np.nan_to_num(qpos), -4.0, 4.0)
        qvel = np.clip(np.nan_to_num(qvel), -40.0, 40.0)
        forces = np.clip(np.nan_to_num(forces), -80.0, 80.0)
        contacts = np.clip(np.nan_to_num(contacts), 0.0, 1.0)
        root_pos = np.nan_to_num(root_pos)
        root_vel = np.clip(np.nan_to_num(root_vel), -10.0, 10.0)
        sensor_state = np.concatenate([qpos, qvel, forces, contacts, root_pos, root_vel], axis=1).astype(np.float32)
        return TrajectoryBatch(
            events=logger.sorted_events(),
            query_times=query_times,
            ground_truth_state={
                "qpos": qpos,
                "qvel": qvel,
                "forces": forces,
                "touches": contacts,
                "sensor_state": sensor_state,
                "actions": actions,
                "root_pos": root_pos,
                "root_vel": root_vel,
                "external_mask": external_mask(query_times, self.perturbations, self.segments),
            },
            ground_truth_body_mask=np.ones((len(query_times), self.segments), dtype=np.float32),
            perturbation_log=[item.to_json() for item in self.perturbations],
            morphology_config={"robot": "unitree_go2", **self.config.get("go2", {})},
            tool_state=None,
        )

    def _joint_body_part(self, joint_idx: int) -> int:
        return 1 + joint_idx // 3

    def _foot_contacts(self, data, foot_geom_ids: dict[str, list[int]]) -> np.ndarray:
        values = np.zeros((len(LEG_NAMES),), dtype=np.float32)
        for contact_idx in range(data.ncon):
            contact = data.contact[contact_idx]
            for leg_idx, leg in enumerate(LEG_NAMES):
                if int(contact.geom1) in foot_geom_ids[leg] or int(contact.geom2) in foot_geom_ids[leg]:
                    values[leg_idx] = 1.0
        return values


def export_go2_batch(batch: TrajectoryBatch, output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "events.jsonl"
    trajectory_path = output_dir / "trajectory.npz"
    metadata_path = output_dir / "metadata.json"
    logger = EventLogger()
    logger.events = batch.events
    logger.write_jsonl(events_path)
    np.savez_compressed(
        trajectory_path,
        query_times=batch.query_times,
        sensor_state=batch.ground_truth_state["sensor_state"],
        actions=batch.ground_truth_state["actions"],
        root_pos=batch.ground_truth_state["root_pos"],
        root_vel=batch.ground_truth_state["root_vel"],
        **(
            {
                "imu_orientation": batch.ground_truth_state["imu_orientation"],
                "imu_gyro": batch.ground_truth_state["imu_gyro"],
                "imu_accel": batch.ground_truth_state["imu_accel"],
            }
            if all(key in batch.ground_truth_state for key in ["imu_orientation", "imu_gyro", "imu_accel"])
            else {}
        ),
        **({"pulse_state": batch.ground_truth_state["pulse_state"]} if "pulse_state" in batch.ground_truth_state else {}),
        body_mask=batch.ground_truth_body_mask,
        external_mask=batch.ground_truth_state["external_mask"],
    )

    body_parts = list(batch.morphology_config.get("body_parts", ["base", *LEG_NAMES]))
    segments = int(batch.ground_truth_body_mask.shape[1])
    sensor_dim = int(batch.ground_truth_state["sensor_state"].shape[1])
    action_dim = int(batch.ground_truth_state["actions"].shape[1])
    body_sensor_mask = np.zeros((segments, sensor_dim), dtype=np.float32)
    offset = 0
    for block_size in [action_dim, action_dim, action_dim]:
        for joint_idx in range(action_dim):
            body_sensor_mask[1 + joint_idx // 3, offset + joint_idx] = 1.0
        offset += block_size
    for leg_idx in range(4):
        body_sensor_mask[leg_idx + 1, offset + leg_idx] = 1.0
    offset += 4
    body_sensor_mask[0, offset : offset + 6] = 1.0
    offset += 6
    imu_layout = None
    if all(key in batch.ground_truth_state for key in ["imu_orientation", "imu_gyro", "imu_accel"]):
        imu_layout = {
            "imu_orientation": [offset, offset + 4],
            "imu_gyro": [offset + 4, offset + 7],
            "imu_accel": [offset + 7, offset + 10],
        }
        body_sensor_mask[0, offset : offset + 10] = 1.0
        offset += 10
    pulse_layout = None
    pulse_width = len(PULSE_CHANNELS)
    if "pulse_state" in batch.ground_truth_state and sensor_dim >= offset + len(["fan", "radar"]) * pulse_width:
        pulse_layout = [offset, offset + len(["fan", "radar"]) * pulse_width]
        for pulse_idx, part_name in enumerate(["fan", "radar"]):
            if part_name in body_parts:
                part_id = body_parts.index(part_name)
                start = offset + pulse_idx * pulse_width
                body_sensor_mask[part_id, start : start + pulse_width] = 1.0
    metadata = {
        "robot": "unitree_go2",
        "body_parts": body_parts,
        "morphology_graph": {
            "nodes": body_parts,
            "edges": _default_body_edges(body_parts),
        },
        "modality_to_idx": modality_vocab(batch.events),
        "max_value_dim": int(max(np.asarray(event.value).reshape(-1).shape[0] for event in batch.events)),
        "sensor_dim": sensor_dim,
        "action_dim": action_dim,
        "segments": segments,
        "body_sensor_mask": body_sensor_mask.tolist(),
        "sensor_layout": {
            "qpos": [0, action_dim],
            "qvel": [action_dim, action_dim * 2],
            "forces": [action_dim * 2, action_dim * 3],
            "foot_contacts": [action_dim * 3, action_dim * 3 + 4],
            "root_pos": [action_dim * 3 + 4, action_dim * 3 + 7],
            "root_vel": [action_dim * 3 + 7, action_dim * 3 + 10],
            **({} if imu_layout is None else imu_layout),
            **({} if pulse_layout is None else {"pulse_state": pulse_layout}),
        },
        "root_displacement": (
            batch.ground_truth_state["root_pos"][-1] - batch.ground_truth_state["root_pos"][0]
        ).astype(float).tolist(),
        "root_path_length": float(np.linalg.norm(np.diff(batch.ground_truth_state["root_pos"], axis=0), axis=1).sum()),
        "perturbation_log": batch.perturbation_log,
        "morphology_config": batch.morphology_config,
        "tool_state": None,
        "event_count": len(batch.events),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"events": events_path, "trajectory": trajectory_path, "metadata": metadata_path}


def _default_body_edges(body_parts: list[str]) -> list[dict[str, str]]:
    root = "base" if "base" in body_parts else body_parts[0]
    return [{"source": root, "target": part} for part in body_parts if part != root]
