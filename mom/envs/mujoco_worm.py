from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from mom.data.event_stream import EventLogger, TrajectoryBatch, modality_vocab
from mom.envs.perturbations import external_mask, make_random_perturbations
from mom.envs.tools import tool_state_from_config
from mom.envs.xml_generator import generate_worm_xml


class ScriptedPolicy:
    def __init__(self, config: dict, action_dim: int, seed: int) -> None:
        self.config = config
        self.action_dim = action_dim
        self.rng = np.random.default_rng(seed + 23)

    def action(self, t: float) -> np.ndarray:
        name = self.config.get("name", "periodic_bend")
        amp = float(self.config.get("amplitude", 0.8))
        freq = float(self.config.get("frequency_hz", 0.8))
        phase_lag = float(self.config.get("phase_lag", 0.65))
        noise_std = float(self.config.get("noise_std", 0.0))
        idx = np.arange(self.action_dim, dtype=np.float32)
        if name == "random_wiggle":
            base = self.rng.uniform(-amp, amp, size=self.action_dim)
        elif name == "peristaltic_crawl":
            wave = np.sin(2 * np.pi * freq * t - idx * phase_lag)
            second = 0.35 * np.sin(4 * np.pi * freq * t - idx * phase_lag + np.pi / 3)
            envelope = 0.65 + 0.35 * np.sin(2 * np.pi * freq * t - idx * phase_lag) ** 2
            base = amp * envelope * (wave + second)
        elif name == "contact_seeking":
            base = amp * np.sign(np.sin(2 * np.pi * freq * t + idx * phase_lag))
        else:
            base = amp * np.sin(2 * np.pi * freq * t + idx * phase_lag)
        noise = self.rng.normal(0.0, noise_std, size=self.action_dim)
        return np.clip(base + noise, -1.0, 1.0).astype(np.float32)


class MujocoWormEnv:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        env_config = config.get("env", {})
        self.dt = float(env_config.get("dt", 0.01))
        self.duration = float(env_config.get("duration", 8.0))
        self.seed = int(env_config.get("seed", 0))
        self.segments = int(env_config.get("segments", 6))
        self.taxels_per_segment = int(env_config.get("taxels_per_segment", 4))
        self.action_dim = self.segments - 1
        self.policy = ScriptedPolicy(config.get("policy", {}), self.action_dim, self.seed)
        self.perturbations = make_random_perturbations(
            config.get("perturbations", {}), self.duration, self.segments, self.seed
        )
        self.tool_state = tool_state_from_config(config.get("tool", {}))
        self.xml = generate_worm_xml(config)

    def collect(self) -> TrajectoryBatch:
        try:
            return self._collect_mujoco()
        except Exception as exc:
            print(f"[mom_phase1] MuJoCo backend unavailable ({exc}); using synthetic worm backend.")
            return self._collect_synthetic()

    def _collect_mujoco(self) -> TrajectoryBatch:
        import mujoco  # type: ignore

        model = mujoco.MjModel.from_xml_string(self.xml)
        data = mujoco.MjData(model)
        body_ids = {}
        for idx in range(self.segments):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"seg{idx}")
            if body_id >= 0:
                body_ids[idx] = body_id
        joint_qpos_adrs = []
        joint_qvel_adrs = []
        for idx in range(self.action_dim):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{idx}")
            joint_qpos_adrs.append(int(model.jnt_qposadr[joint_id]))
            joint_qvel_adrs.append(int(model.jnt_dofadr[joint_id]))
        return self._simulate_dynamics(
            mujoco=mujoco,
            mujoco_model=model,
            mujoco_data=data,
            mujoco_body_ids=body_ids,
            mujoco_joint_qpos_adrs=np.asarray(joint_qpos_adrs, dtype=np.int32),
            mujoco_joint_qvel_adrs=np.asarray(joint_qvel_adrs, dtype=np.int32),
        )

    def _collect_synthetic(self) -> TrajectoryBatch:
        return self._simulate_dynamics()

    def _sensor_modality(self, name: str) -> str:
        if name.endswith("_pos"):
            return "joint_pos"
        if name.endswith("_vel"):
            return "joint_vel"
        if name.endswith("_force"):
            return "force"
        if name.endswith("_touch"):
            return "touch"
        return "mujoco_sensor"

    def _body_part_from_name(self, name: str) -> int | None:
        match = re.search(r"seg(\d+)|joint(\d+)|motor(\d+)", name)
        if not match:
            return None
        value = next(group for group in match.groups() if group is not None)
        idx = int(value)
        if name.startswith(("joint", "motor")):
            idx += 1
        return min(idx, self.segments - 1)

    def _emit_mujoco_sensors(self, mujoco, model, data, logger: EventLogger, t: float) -> None:
        for sensor_id in range(model.nsensor):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id) or f"sensor{sensor_id}"
            adr = int(model.sensor_adr[sensor_id])
            dim = int(model.sensor_dim[sensor_id])
            value = np.asarray(data.sensordata[adr : adr + dim], dtype=np.float32)
            value = np.nan_to_num(value, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
            modality = self._sensor_modality(name)
            limit = 10.0 if modality == "touch" else 1_000.0
            value = np.clip(value, -limit, limit)
            logger.append(
                t=t,
                sensor_id=70_000 + sensor_id,
                modality=modality,
                value=value,
                body_part_id=self._body_part_from_name(name),
            )

    def _emit_mujoco_contacts(self, mujoco, model, data, logger: EventLogger, t: float) -> None:
        for contact_idx in range(data.ncon):
            contact = data.contact[contact_idx]
            geom1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or f"geom{contact.geom1}"
            geom2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or f"geom{contact.geom2}"
            body_part_id = self._body_part_from_name(geom1)
            if body_part_id is None:
                body_part_id = self._body_part_from_name(geom2)
            wrench = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, contact_idx, wrench)
            wrench = np.nan_to_num(wrench, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
            wrench = np.clip(wrench, -1_000.0, 1_000.0)
            value = np.asarray(
                [
                    contact.dist,
                    *contact.pos.tolist(),
                    *wrench[:3].tolist(),
                    float(np.linalg.norm(wrench[:3])),
                ],
                dtype=np.float32,
            )
            logger.append(
                t=t,
                sensor_id=80_000 + contact_idx,
                modality="contact",
                value=value,
                body_part_id=body_part_id,
            )

    def _simulate_dynamics(
        self,
        mujoco=None,
        mujoco_model=None,
        mujoco_data=None,
        mujoco_body_ids=None,
        mujoco_joint_qpos_adrs=None,
        mujoco_joint_qvel_adrs=None,
    ) -> TrajectoryBatch:
        rng = np.random.default_rng(self.seed)
        query_times = np.arange(0.0, self.duration, self.dt, dtype=np.float32)
        qpos = np.zeros((len(query_times), self.action_dim), dtype=np.float32)
        qvel = np.zeros_like(qpos)
        forces = np.zeros_like(qpos)
        touches = np.zeros((len(query_times), self.segments), dtype=np.float32)
        actions = np.zeros_like(qpos)
        root_pos = np.zeros((len(query_times), 3), dtype=np.float32)
        root_vel = np.zeros((len(query_times), 3), dtype=np.float32)
        logger = EventLogger()

        touch_period = 1.0 / float(self.config["env"].get("touch_frequency_hz", 73))
        prop_period = 1.0 / float(self.config["env"].get("proprio_frequency_hz", 100))
        force_period = 1.0 / float(self.config["env"].get("force_frequency_hz", 60))
        contact_period = 1.0 / float(self.config["env"].get("contact_frequency_hz", 60))
        action_period = 1.0 / float(self.config["env"].get("action_frequency_hz", 50))
        last_emit = {"touch": -1e9, "prop": -1e9, "force": -1e9, "action": -1e9, "contact": -1e9}
        use_mujoco = mujoco is not None and mujoco_model is not None and mujoco_data is not None
        locomotion_force = float(self.config.get("policy", {}).get("locomotion_force", 0.0))
        locomotion_speed = float(self.config.get("policy", {}).get("locomotion_speed", 0.0))
        kinematic_advance = bool(self.config.get("policy", {}).get("kinematic_advance", False))
        use_locomotion_force = self.config.get("policy", {}).get("name") == "peristaltic_crawl" and locomotion_force != 0.0
        use_locomotion_speed = (
            self.config.get("policy", {}).get("name") == "peristaltic_crawl"
            and locomotion_speed != 0.0
            and kinematic_advance
        )

        for step, t in enumerate(query_times):
            action = self.policy.action(float(t))
            actions[step] = action
            external = np.zeros(self.action_dim, dtype=np.float32)
            if step > 0:
                for perturbation in self.perturbations:
                    if perturbation.active(float(t)):
                        joint_idx = min(max(perturbation.body_part_id - 1, 0), self.action_dim - 1)
                        external[joint_idx] += 0.25 * np.linalg.norm(perturbation.force)
                        touches[step, perturbation.body_part_id] += np.linalg.norm(perturbation.force)

                accel = 2.2 * action + external - 0.7 * qvel[step - 1] - 1.8 * qpos[step - 1]
                qvel[step] = qvel[step - 1] + accel * self.dt
                qpos[step] = qpos[step - 1] + qvel[step] * self.dt
                forces[step] = action + external
                contact_wave = 0.15 * (1.0 + np.sin(2 * np.pi * 0.5 * t + np.arange(self.segments)))
                touches[step] += np.maximum(0.0, contact_wave + rng.normal(0.0, 0.02, size=self.segments))

            if use_mujoco:
                mujoco_data.xfrc_applied[:] = 0.0
                if use_locomotion_force and mujoco_body_ids:
                    policy_config = self.config.get("policy", {})
                    crawl_freq = float(policy_config.get("frequency_hz", 1.1))
                    crawl_phase = float(policy_config.get("phase_lag", 0.85))
                    for seg_idx, body_id in mujoco_body_ids.items():
                        phase = 2 * np.pi * crawl_freq * float(t) - seg_idx * crawl_phase
                        wave_drive = 0.35 + 0.65 * max(0.0, float(np.sin(phase)))
                        mujoco_data.xfrc_applied[body_id, 0] += locomotion_force * wave_drive / max(1, self.segments)
                for perturbation in self.perturbations:
                    if perturbation.active(float(t)) and perturbation.body_part_id in mujoco_body_ids:
                        body_id = mujoco_body_ids[perturbation.body_part_id]
                        mujoco_data.xfrc_applied[body_id, :3] += perturbation.force
                mujoco_data.ctrl[:] = 0.2 * action
                mujoco.mj_step(mujoco_model, mujoco_data)
                if use_locomotion_speed and mujoco_model.nq >= 7:
                    crawl_freq = float(self.config.get("policy", {}).get("frequency_hz", 1.1))
                    speed_wave = 0.5 + 0.5 * max(0.0, float(np.sin(2 * np.pi * crawl_freq * float(t))))
                    mujoco_data.qpos[0] += locomotion_speed * speed_wave * self.dt
                    mujoco.mj_forward(mujoco_model, mujoco_data)
                qpos[step] = np.asarray(mujoco_data.qpos[mujoco_joint_qpos_adrs], dtype=np.float32)
                qvel[step] = np.asarray(mujoco_data.qvel[mujoco_joint_qvel_adrs], dtype=np.float32)
                forces[step] = np.asarray(mujoco_data.actuator_force[: self.action_dim], dtype=np.float32)
                if mujoco_body_ids and 0 in mujoco_body_ids:
                    root_body_id = mujoco_body_ids[0]
                    root_pos[step] = np.asarray(mujoco_data.xpos[root_body_id], dtype=np.float32)
                    root_vel[step] = np.asarray(mujoco_data.cvel[root_body_id, 3:6], dtype=np.float32)
                touch_values = []
                for sensor_id in range(mujoco_model.nsensor):
                    name = mujoco.mj_id2name(mujoco_model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id) or ""
                    if name.endswith("_touch"):
                        adr = int(mujoco_model.sensor_adr[sensor_id])
                        touch_values.append(float(mujoco_data.sensordata[adr]))
                if touch_values:
                    touch_array = np.asarray(touch_values[: self.segments], dtype=np.float32)
                    touch_array = np.nan_to_num(touch_array, nan=0.0, posinf=10.0, neginf=0.0)
                    touches[step, : min(len(touch_values), self.segments)] = np.clip(touch_array, 0.0, 10.0)

            if t - last_emit["action"] >= action_period - 1e-9:
                for idx, value in enumerate(action):
                    logger.append(float(t), 10_000 + idx, "action", value, idx + 1)
                last_emit["action"] = float(t)
            if use_mujoco and t - last_emit["prop"] >= prop_period - 1e-9:
                self._emit_mujoco_sensors(mujoco, mujoco_model, mujoco_data, logger, float(t))
                if mujoco_body_ids and 0 in mujoco_body_ids:
                    logger.append(float(t), 90_000, "root_pos", root_pos[step], 0)
                    logger.append(float(t), 90_001, "root_vel", root_vel[step], 0)
                last_emit["prop"] = float(t)
                last_emit["force"] = float(t)
                last_emit["touch"] = float(t)
            elif t - last_emit["prop"] >= prop_period - 1e-9:
                for idx in range(self.action_dim):
                    logger.append(float(t), 20_000 + idx, "joint_pos", qpos[step, idx], idx + 1)
                    logger.append(float(t), 30_000 + idx, "joint_vel", qvel[step, idx], idx + 1)
                last_emit["prop"] = float(t)
            if t - last_emit["force"] >= force_period - 1e-9:
                for idx in range(self.action_dim):
                    logger.append(float(t), 40_000 + idx, "force", forces[step, idx], idx + 1)
                    logger.append(float(t), 50_000 + idx, "torque", 0.3 * forces[step, idx], idx + 1)
                last_emit["force"] = float(t)
            if t - last_emit["touch"] >= touch_period - 1e-9:
                for seg in range(self.segments):
                    for taxel in range(self.taxels_per_segment):
                        taxel_value = touches[step, seg] + rng.normal(0.0, 0.01)
                        logger.append(float(t), 60_000 + seg * self.taxels_per_segment + taxel, "touch", taxel_value, seg)
                last_emit["touch"] = float(t)
            if use_mujoco and t - last_emit["contact"] >= contact_period - 1e-9:
                self._emit_mujoco_contacts(mujoco, mujoco_model, mujoco_data, logger, float(t))
                last_emit["contact"] = float(t)
            if not use_mujoco and step > 0:
                root_vel[step, 0] = 0.03 + 0.02 * max(0.0, np.sin(2 * np.pi * float(self.config.get("policy", {}).get("frequency_hz", 1.1)) * t))
                root_pos[step] = root_pos[step - 1] + root_vel[step] * self.dt

        qpos = np.clip(np.nan_to_num(qpos, nan=0.0, posinf=np.pi, neginf=-np.pi), -np.pi, np.pi)
        qvel = np.clip(np.nan_to_num(qvel, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
        forces = np.clip(np.nan_to_num(forces, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        touches = np.clip(np.nan_to_num(touches, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
        root_pos = np.nan_to_num(root_pos, nan=0.0, posinf=10.0, neginf=-10.0)
        root_vel = np.clip(np.nan_to_num(root_vel, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        sensor_state = np.concatenate([qpos, qvel, forces, touches, root_pos, root_vel], axis=1).astype(np.float32)
        body_mask = np.ones((len(query_times), self.segments), dtype=np.float32)
        ext_mask = external_mask(query_times, self.perturbations, self.segments)

        return TrajectoryBatch(
            events=logger.sorted_events(),
            query_times=query_times,
            ground_truth_state={
                "qpos": qpos,
                "qvel": qvel,
                "forces": forces,
                "touches": touches,
                "sensor_state": sensor_state,
                "actions": actions,
                "root_pos": root_pos,
                "root_vel": root_vel,
                "external_mask": ext_mask,
            },
            ground_truth_body_mask=body_mask,
            perturbation_log=[item.to_json() for item in self.perturbations],
            morphology_config=self.config.get("worm", {}),
            tool_state=self.tool_state,
        )


def export_batch(batch: TrajectoryBatch, output_dir: str | Path) -> dict[str, Path]:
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
        body_mask=batch.ground_truth_body_mask,
        external_mask=batch.ground_truth_state["external_mask"],
    )

    value_dims = [np.asarray(event.value).reshape(-1).shape[0] for event in batch.events]
    segments = int(batch.ground_truth_body_mask.shape[1])
    action_dim = int(batch.ground_truth_state["actions"].shape[1])
    sensor_dim = int(batch.ground_truth_state["sensor_state"].shape[1])
    body_sensor_mask = np.zeros((segments, sensor_dim), dtype=np.float32)
    offset = 0
    for joint_idx in range(action_dim):
        body_sensor_mask[min(joint_idx + 1, segments - 1), offset + joint_idx] = 1.0
    offset += action_dim
    for joint_idx in range(action_dim):
        body_sensor_mask[min(joint_idx + 1, segments - 1), offset + joint_idx] = 1.0
    offset += action_dim
    for joint_idx in range(action_dim):
        body_sensor_mask[min(joint_idx + 1, segments - 1), offset + joint_idx] = 1.0
    offset += action_dim
    for seg_idx in range(segments):
        body_sensor_mask[seg_idx, offset + seg_idx] = 1.0
    offset += segments
    for root_col in range(6):
        if offset + root_col < sensor_dim:
            body_sensor_mask[0, offset + root_col] = 1.0
    metadata = {
        "modality_to_idx": modality_vocab(batch.events),
        "max_value_dim": int(max(value_dims) if value_dims else 1),
        "sensor_dim": sensor_dim,
        "action_dim": action_dim,
        "segments": segments,
        "body_sensor_mask": body_sensor_mask.tolist(),
        "sensor_layout": {
            "qpos": [0, action_dim],
            "qvel": [action_dim, action_dim * 2],
            "forces": [action_dim * 2, action_dim * 3],
            "touches": [action_dim * 3, action_dim * 3 + segments],
            "root_pos": [action_dim * 3 + segments, action_dim * 3 + segments + 3],
            "root_vel": [action_dim * 3 + segments + 3, action_dim * 3 + segments + 6],
        },
        "root_displacement": (
            batch.ground_truth_state["root_pos"][-1] - batch.ground_truth_state["root_pos"][0]
        ).astype(float).tolist(),
        "root_path_length": float(
            np.linalg.norm(np.diff(batch.ground_truth_state["root_pos"], axis=0), axis=1).sum()
        ),
        "perturbation_log": batch.perturbation_log,
        "morphology_config": batch.morphology_config,
        "tool_state": batch.tool_state,
        "event_count": len(batch.events),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return {"events": events_path, "trajectory": trajectory_path, "metadata": metadata_path}
