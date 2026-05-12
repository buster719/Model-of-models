from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mom.data.go2_sources import GO2_ACTION_DIM, build_go2_batch, make_rotating_pulse_state
from mom.envs.go2_components_xml import FAN_JOINT, RADAR_JOINT, write_go2_with_physical_components
from mom.envs.unitree_go2 import export_go2_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Unitree Go2 data from Go2Py simulation/controllers.")
    parser.add_argument("--output-dir", default="outputs_go2/go2py_wtw/data")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--checkpoint", default=None, help="Walk These Ways checkpoint directory.")
    parser.add_argument("--x-vel", type=float, default=0.4)
    parser.add_argument("--y-vel", type=float, default=0.0)
    parser.add_argument("--yaw-vel", type=float, default=0.0)
    parser.add_argument("--no-pulse", action="store_true", help="Disable synthetic fan/radar pulse mechanisms.")
    parser.add_argument("--no-component-xml", action="store_true", help="Use force-injection pulse model instead of XML rotor bodies.")
    parser.add_argument("--component-xml-path", default=None, help="Optional path for the generated Go2 XML with fan/radar bodies.")
    parser.add_argument("--fan-hz", type=float, default=42.0, help="Fan rotation frequency in Hz.")
    parser.add_argument("--fan-idle-hz", type=float, default=24.0)
    parser.add_argument("--fan-max-hz", type=float, default=70.0)
    parser.add_argument("--fan-response-tau", type=float, default=0.75, help="Seconds for fan speed to track load.")
    parser.add_argument("--radar-hz", type=float, default=8.0, help="Radar rotation frequency in Hz.")
    parser.add_argument("--pulse-velocity-scale-hz", type=float, default=50.0)
    parser.add_argument("--no-pulse-physics", action="store_true", help="Keep pulse channels but disable base vibration torque.")
    parser.add_argument("--fan-torque-nm", type=float, default=0.015)
    parser.add_argument("--radar-torque-nm", type=float, default=0.006)
    parser.add_argument("--fan-imbalance-force-n", type=float, default=0.12)
    parser.add_argument("--radar-imbalance-force-n", type=float, default=0.03)
    parser.add_argument("--stone", action="store_true", help="Enable a rolling stone collision perturbation.")
    parser.add_argument("--stone-start-time", type=float, default=1.0)
    parser.add_argument("--stone-speed", type=float, default=1.2)
    parser.add_argument("--stone-radius", type=float, default=0.05)
    parser.add_argument("--stone-mass", type=float, default=0.25)
    parser.add_argument("--stone-start-distance", type=float, default=0.95)
    parser.add_argument("--stone-angle-deg", type=float, default=0.0, help="0 means front, positive starts from robot-left/front.")
    parser.add_argument("--stone-target-x", type=float, default=0.18)
    parser.add_argument("--stone-target-y", type=float, default=0.0)
    args = parser.parse_args()

    robot = _make_go2py_sim(
        enable_component_xml=not args.no_pulse and not args.no_component_xml,
        xml_path=args.component_xml_path,
        stone_radius=args.stone_radius,
        stone_mass=args.stone_mass,
    )
    _patch_go2py_joint_state_view(robot)
    component_joints = _component_joint_info(robot)
    controller = _make_walk_these_ways_controller(robot, args.checkpoint, args.x_vel, args.y_vel, args.yaw_vel)
    pulse_physics = {
        "enabled": (not args.no_pulse) and (not args.no_pulse_physics),
        "fan_hz": args.fan_hz,
        "fan_idle_hz": args.fan_idle_hz,
        "fan_max_hz": args.fan_max_hz,
        "fan_response_tau": args.fan_response_tau,
        "radar_hz": args.radar_hz,
        "fan_torque_nm": args.fan_torque_nm,
        "radar_torque_nm": args.radar_torque_nm,
        "fan_imbalance_force_n": args.fan_imbalance_force_n,
        "radar_imbalance_force_n": args.radar_imbalance_force_n,
    }
    _initialize_component_rotors(robot, component_joints, pulse_physics)
    stone_config = {
        "enabled": args.stone,
        "start_time": args.stone_start_time,
        "speed": args.stone_speed,
        "radius": args.stone_radius,
        "mass": args.stone_mass,
        "start_distance": args.stone_start_distance,
        "angle_deg": args.stone_angle_deg,
        "target_x": args.stone_target_x,
        "target_y": args.stone_target_y,
    }
    arrays = _rollout(robot, controller, duration=args.duration, dt=args.dt, pulse_physics=pulse_physics, stone_config=stone_config)
    batch = build_go2_batch(
        query_times=arrays["query_times"],
        joint_pos=arrays["joint_pos"],
        joint_vel=arrays["joint_vel"],
        actuator_force=arrays["actuator_force"],
        foot_contact=arrays["foot_contact"],
        root_pos=arrays["root_pos"],
        root_vel=arrays["root_vel"],
        actions=arrays["actions"],
        imu_orientation=arrays["imu_orientation"],
        imu_gyro=arrays["imu_gyro"],
        imu_accel=arrays["imu_accel"],
        pulse_state=None if args.no_pulse else arrays["pulse_state"],
        source="go2py_walk_these_ways",
        metadata_extra={
            "controller": "Go2Py Walk These Ways",
            "x_vel_cmd": args.x_vel,
            "y_vel_cmd": args.y_vel,
            "yaw_vel_cmd": args.yaw_vel,
            "dt": args.dt,
            "pulse_mechanisms": []
            if args.no_pulse
            else [
                {
                    "name": "fan",
                    "kind": "rotating_cooling_fan",
                    "frequency_hz": args.fan_hz,
                    "idle_hz": args.fan_idle_hz,
                    "max_hz": args.fan_max_hz,
                    "response_tau_s": args.fan_response_tau,
                    "control": "first-order load-driven speed target from motor torque, joint velocity, root speed, and IMU acceleration",
                    "velocity_channel": "frequency_hz / pulse_velocity_scale_hz",
                },
                {
                    "name": "radar",
                    "kind": "rotating_lidar",
                    "frequency_hz": args.radar_hz,
                    "velocity_channel": "frequency_hz / pulse_velocity_scale_hz",
                },
            ],
            "pulse_velocity_scale_hz": args.pulse_velocity_scale_hz,
            "imu": {
                "source": "Go2Py MuJoCo imu site when available",
                "site_pos": [-0.02557, 0.0, 0.04232],
                "channels": ["orientation_quat_wxyz", "gyro_xyz", "accel_xyz"],
            },
            "pulse_physics": {
                "enabled": pulse_physics["enabled"],
                "fan": {
                    "mount_pos_m": [0.02, 0.0, 0.03],
                    "axis": [1.0, 0.0, 0.0],
                    "mass_kg": 0.035,
                    "radius_m": 0.018,
                    "frequency_hz": args.fan_hz,
                    "idle_hz": args.fan_idle_hz,
                    "max_hz": args.fan_max_hz,
                    "response_tau_s": args.fan_response_tau,
                    "control": "load-driven thermal proxy",
                    "bearing_torque_nm": args.fan_torque_nm,
                    "imbalance_force_n": args.fan_imbalance_force_n,
                    "role": "cooling fan, high-frequency internal vibration",
                },
                "radar": {
                    "mount_pos_m": [0.27, 0.0, 0.11],
                    "axis": [0.0, 0.0, 1.0],
                    "mass_kg": 0.22,
                    "radius_m": 0.045,
                    "frequency_hz": args.radar_hz,
                    "bearing_torque_nm": args.radar_torque_nm,
                    "imbalance_force_n": args.radar_imbalance_force_n,
                    "role": "front/top rotating lidar, lower-frequency inertial pulse",
                },
                "coupling": "unbalanced rotating force at mount plus bearing reaction torque applied to MuJoCo base body",
                "xml_components": bool(component_joints),
                "component_joints": sorted(component_joints),
            },
            "rolling_stone": {
                "enabled": args.stone,
                "start_time": args.stone_start_time,
                "speed": args.stone_speed,
                "start_distance": args.stone_start_distance,
                "angle_deg": args.stone_angle_deg,
                "target_xy": [args.stone_target_x, args.stone_target_y],
                "mass_kg": args.stone_mass,
                "radius_m": args.stone_radius,
            },
        },
    )
    if args.stone:
        batch.ground_truth_state["external_mask"] = arrays["external_mask"]
        batch.perturbation_log = arrays["perturbation_log"]
    paths = export_go2_batch(batch, args.output_dir)
    print(f"wrote {paths['trajectory']}")
    print(f"wrote {paths['events']}")
    print(f"wrote {paths['metadata']}")


def _make_go2py_sim(
    *,
    enable_component_xml: bool,
    xml_path: str | None,
    stone_radius: float,
    stone_mass: float,
) -> Any:
    try:
        import Go2Py  # type: ignore
        from Go2Py.sim.mujoco import Go2Sim  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise SystemExit(
            "Go2Py is not importable. Install it in the active environment first, then rerun this script.\n"
            "Expected import: from Go2Py.sim.mujoco import Go2Sim"
        ) from exc
    if enable_component_xml:
        source_xml = Path(Go2Py.__file__).resolve().parent / "assets" / "mujoco" / "go2.xml"
        output_xml = Path(xml_path).expanduser() if xml_path else Path.home() / ".cache" / "mom_phase2" / "go2_with_fan_radar.xml"
        write_go2_with_physical_components(source_xml, output_xml, stone_radius=stone_radius, stone_mass=stone_mass)
        _patch_go2py_flexible_reset(Go2Sim)
        return Go2Sim(render=False, xml_path=str(output_xml))
    return Go2Sim(render=False)


def _patch_go2py_flexible_reset(go2sim_cls: Any) -> None:
    def reset(self: Any, q0: np.ndarray | None = None) -> None:
        import mujoco  # type: ignore

        if q0 is None:
            q_nominal = np.hstack([self.pos0.squeeze(), self.rot0.squeeze(), self.q0.squeeze()])
        else:
            q_nominal = np.asarray(q0).reshape(-1)
        full_qpos = np.zeros((self.model.nq,), dtype=np.float64)
        full_qpos[: q_nominal.shape[0]] = q_nominal
        self.data.qpos[:] = full_qpos
        self.data.qvel[:] = 0.0
        self.ex_sum = 0
        self.ey_sum = 0
        self.e_omega_sum = 0
        mujoco.mj_step(self.model, self.data)
        if self.render:
            self.viewer.sync()

    go2sim_cls.reset = reset


def _make_walk_these_ways_controller(robot: Any, checkpoint: str | None, x_vel: float, y_vel: float, yaw_vel: float) -> Any:
    try:
        from Go2Py.control.walk_these_ways import (  # type: ignore
            CommandInterface,
            HistoryWrapper,
            Policy,
            WalkTheseWaysAgent,
            loadParameters,
        )
    except Exception as exc:  # pragma: no cover - optional dependency guard
        raise SystemExit(
            "Go2Py Walk These Ways controller is not importable. Check the installed Go2Py version and assets."
        ) from exc

    if checkpoint is None:
        import Go2Py  # type: ignore

        checkpoint = str(Path(Go2Py.__file__).resolve().parent / "assets" / "checkpoints" / "walk_these_ways")

    class WalkTheseWaysController:
        def __init__(self) -> None:
            self.cfg = loadParameters(checkpoint)
            self.policy = Policy(checkpoint)
            self.command_profile = CommandInterface()
            self.agent = WalkTheseWaysAgent(self.cfg, self.command_profile, robot)
            self.agent = HistoryWrapper(self.agent)
            self.obs = self.agent.reset()
            self.policy_info: dict[str, Any] = {}
            self.info: dict[str, Any] = {}
            self.last_action = np.zeros((GO2_ACTION_DIM,), dtype=np.float32)
            self.command_profile.x_vel_cmd = x_vel
            self.command_profile.y_vel_cmd = y_vel
            self.command_profile.yaw_vel_cmd = yaw_vel
            self.command_profile.stance_width_cmd = 0.25
            self.command_profile.footswing_height_cmd = 0.08
            self.command_profile.step_frequency_cmd = 3.0
            if hasattr(self.command_profile, "setGaitType"):
                self.command_profile.setGaitType("trotting")

        def update(self) -> np.ndarray:
            action = self.policy(self.obs, self.policy_info)
            self.obs, _ret, _done, self.info = self.agent.step(action)
            self.last_action = np.asarray(action, dtype=np.float32).reshape(-1)[:GO2_ACTION_DIM]
            return self.last_action

    return WalkTheseWaysController()


def _rollout(
    robot: Any,
    controller: Any,
    *,
    duration: float,
    dt: float,
    pulse_physics: dict[str, float | bool],
    stone_config: dict[str, float | bool],
) -> dict[str, np.ndarray]:
    steps = int(duration / dt)
    query_times = np.arange(steps, dtype=np.float32) * float(dt)
    joint_pos = np.zeros((steps, GO2_ACTION_DIM), dtype=np.float32)
    joint_vel = np.zeros_like(joint_pos)
    actuator_force = np.zeros_like(joint_pos)
    actions = np.zeros_like(joint_pos)
    foot_contact = np.zeros((steps, 4), dtype=np.float32)
    root_pos = np.zeros((steps, 3), dtype=np.float32)
    root_vel = np.zeros((steps, 3), dtype=np.float32)
    imu_orientation = np.zeros((steps, 4), dtype=np.float32)
    imu_gyro = np.zeros((steps, 3), dtype=np.float32)
    imu_accel = np.zeros((steps, 3), dtype=np.float32)
    external_mask = np.zeros((steps, 7), dtype=np.float32)
    stone_pos = np.zeros((steps, 3), dtype=np.float32)
    stone_vel = np.zeros((steps, 3), dtype=np.float32)
    contact_parts: list[dict[str, float | int | str]] = []
    pulse_state = make_rotating_pulse_state(
        query_times,
        fan_hz=float(pulse_physics.get("fan_hz", 42.0)),
        radar_hz=float(pulse_physics.get("radar_hz", 8.0)),
        fan_torque_nm=float(pulse_physics.get("fan_torque_nm", 0.015)),
        radar_torque_nm=float(pulse_physics.get("radar_torque_nm", 0.006)),
        fan_imbalance_force_n=float(pulse_physics.get("fan_imbalance_force_n", 0.12)),
        radar_imbalance_force_n=float(pulse_physics.get("radar_imbalance_force_n", 0.03)),
    )
    component_joints = _component_joint_info(robot)
    fan_controller = FanSpeedController(pulse_physics, dt=dt)
    stone_info = _stone_info(robot)
    _reset_stone(robot, stone_info, stone_config)

    for step in range(steps):
        t = float(query_times[step])
        _drive_stone(robot, stone_info, stone_config, t)
        current_state = _pre_step_state(robot)
        fan_hz = fan_controller.update(current_state)
        pulse_physics["fan_current_hz"] = fan_hz
        result = _controller_step(controller, robot, t=t, pulse_physics=pulse_physics)
        q, dq = _joint_state(robot)
        joint_pos[step] = q
        joint_vel[step] = dq
        actions[step] = _extract_action(result, controller)
        actuator_force[step] = _extract_torque(robot, result, actions[step])
        foot_contact[step] = _extract_foot_contact(robot)
        root_pos[step] = _extract_root_pos(robot)
        root_vel[step] = _extract_root_vel(robot)
        imu_orientation[step] = _extract_imu_orientation(robot)
        imu_gyro[step] = _extract_imu_gyro(robot)
        imu_accel[step] = _extract_imu_accel(robot)
        stone_pos[step], stone_vel[step] = _extract_stone_state(robot, stone_info)
        hit_part = _stone_contact_part(robot, stone_info)
        if hit_part is not None:
            external_mask[step, hit_part] = 1.0
            if not contact_parts or contact_parts[-1]["step"] != step:
                contact_parts.append({"t": t, "step": step, "body_part_id": hit_part, "kind": "rolling_stone_contact"})
        if component_joints:
            pulse_state[step] = _extract_component_pulse_state(robot, component_joints, pulse_physics)
        else:
            pulse_state[step] = make_rotating_pulse_state(
                np.asarray([t], dtype=np.float32),
                fan_hz=fan_hz,
                radar_hz=float(pulse_physics.get("radar_hz", 8.0)),
                fan_torque_nm=float(pulse_physics.get("fan_torque_nm", 0.015)),
                radar_torque_nm=float(pulse_physics.get("radar_torque_nm", 0.006)),
                fan_imbalance_force_n=float(pulse_physics.get("fan_imbalance_force_n", 0.12)),
                radar_imbalance_force_n=float(pulse_physics.get("radar_imbalance_force_n", 0.03)),
            )[0]

    return {
        "query_times": query_times,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "actuator_force": actuator_force,
        "actions": actions,
        "foot_contact": foot_contact,
        "root_pos": root_pos,
        "root_vel": root_vel,
        "imu_orientation": imu_orientation,
        "imu_gyro": imu_gyro,
        "imu_accel": imu_accel,
        "pulse_state": pulse_state,
        "external_mask": external_mask,
        "stone_pos": stone_pos,
        "stone_vel": stone_vel,
        "perturbation_log": _contact_events_to_episodes(contact_parts, dt),
    }


def _controller_step(controller: Any, robot: Any, *, t: float, pulse_physics: dict[str, float | bool]) -> Any:
    for name in ["step", "update", "run"]:
        method = getattr(controller, name, None)
        if callable(method):
            result = method()
            _apply_pulse_physics(robot, t, pulse_physics)
            _robot_step(robot)
            return result
    raise RuntimeError("Walk These Ways controller exposes no step/update/run method.")


def _apply_pulse_physics(robot: Any, t: float, pulse_physics: dict[str, float | bool]) -> None:
    data = getattr(robot, "data", None)
    model = getattr(robot, "model", None)
    xfrc = getattr(data, "xfrc_applied", None)
    if data is None or model is None:
        return
    if xfrc is not None:
        xfrc[:] = 0.0
    qfrc = getattr(data, "qfrc_applied", None)
    if qfrc is not None:
        qfrc[:] = 0.0
    if not bool(pulse_physics.get("enabled", False)):
        return
    component_joints = _component_joint_info(robot)
    if component_joints:
        _drive_component_rotors(robot, component_joints, pulse_physics)
        return
    if xfrc is None:
        return
    try:
        import mujoco  # type: ignore

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    except Exception:
        base_id = 1
    total_force = np.zeros(3, dtype=np.float64)
    total_torque = np.zeros(3, dtype=np.float64)
    for spec in _pulse_specs(pulse_physics):
        force, torque = _mechanism_wrench(t, spec)
        total_force += force
        total_torque += torque
    xfrc[base_id, :3] += total_force
    xfrc[base_id, 3:6] += total_torque


def _patch_go2py_joint_state_view(robot: Any) -> None:
    """Keep Go2Py's locomotion policy focused on the 12 leg joints."""

    def get_leg_joint_states() -> dict[str, np.ndarray]:
        return {
            "q": np.asarray(robot.data.qpos[7 : 7 + GO2_ACTION_DIM]),
            "dq": np.asarray(robot.data.qvel[6 : 6 + GO2_ACTION_DIM]),
            "tau_est": np.asarray(robot.actuator_tau).reshape(-1)[:GO2_ACTION_DIM],
        }

    robot.getJointStates = get_leg_joint_states


def _component_joint_info(robot: Any) -> dict[str, dict[str, int]]:
    model = getattr(robot, "model", None)
    if model is None:
        return {}
    try:
        import mujoco  # type: ignore
    except Exception:
        return {}
    info: dict[str, dict[str, int]] = {}
    for name, joint_name in [("fan", FAN_JOINT), ("radar", RADAR_JOINT)]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid >= 0:
            info[name] = {
                "joint_id": int(jid),
                "qpos_adr": int(model.jnt_qposadr[jid]),
                "dof_adr": int(model.jnt_dofadr[jid]),
            }
    return info


def _initialize_component_rotors(robot: Any, component_joints: dict[str, dict[str, int]], pulse_physics: dict[str, float | bool]) -> None:
    if not component_joints:
        return
    targets = {
        "fan": 2.0 * np.pi * float(pulse_physics.get("fan_hz", 42.0)),
        "radar": 2.0 * np.pi * float(pulse_physics.get("radar_hz", 8.0)),
    }
    for name, info in component_joints.items():
        robot.data.qvel[info["dof_adr"]] = targets[name]
    try:
        import mujoco  # type: ignore

        mujoco.mj_forward(robot.model, robot.data)
    except Exception:
        pass


def _drive_component_rotors(robot: Any, component_joints: dict[str, dict[str, int]], pulse_physics: dict[str, float | bool]) -> None:
    targets = {
        "fan": 2.0 * np.pi * float(pulse_physics.get("fan_current_hz", pulse_physics.get("fan_hz", 42.0))),
        "radar": 2.0 * np.pi * float(pulse_physics.get("radar_hz", 8.0)),
    }
    max_torque = {
        "fan": float(pulse_physics.get("fan_torque_nm", 0.015)),
        "radar": float(pulse_physics.get("radar_torque_nm", 0.006)),
    }
    kp = {"fan": 0.0025, "radar": 0.006}
    for name, info in component_joints.items():
        dof = info["dof_adr"]
        error = targets[name] - float(robot.data.qvel[dof])
        torque = np.clip(kp[name] * error, -max_torque[name], max_torque[name])
        robot.data.qfrc_applied[dof] += torque


def _extract_component_pulse_state(
    robot: Any,
    component_joints: dict[str, dict[str, int]],
    pulse_physics: dict[str, float | bool],
) -> np.ndarray:
    row = np.zeros((14,), dtype=np.float32)
    for idx, name in enumerate(["fan", "radar"]):
        if name not in component_joints:
            continue
        info = component_joints[name]
        q = float(robot.data.qpos[info["qpos_adr"]])
        dq = float(robot.data.qvel[info["dof_adr"]])
        norm_vel = dq / (2.0 * np.pi * 50.0)
        torque_axis = np.asarray([1.0, 0.0, 0.0] if name == "fan" else [0.0, 0.0, 1.0], dtype=np.float32)
        max_torque = float(pulse_physics.get(f"{name}_torque_nm", 0.015 if name == "fan" else 0.006))
        torque = max_torque * np.sin(q) * torque_axis
        imbalance = float(pulse_physics.get(f"{name}_imbalance_force_n", 0.12 if name == "fan" else 0.03))
        start = idx * 7
        row[start : start + 7] = np.asarray(
            [np.sin(q), np.cos(q), norm_vel, torque[0], torque[1], torque[2], imbalance],
            dtype=np.float32,
        )
    return row


def _stone_info(robot: Any) -> dict[str, int]:
    model = getattr(robot, "model", None)
    if model is None:
        return {}
    try:
        import mujoco  # type: ignore
    except Exception:
        return {}
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mom_rolling_stone")
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "mom_rolling_stone_freejoint")
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mom_rolling_stone_geom")
    if body < 0 or joint < 0 or geom < 0:
        return {}
    return {
        "body_id": int(body),
        "joint_id": int(joint),
        "geom_id": int(geom),
        "qpos_adr": int(model.jnt_qposadr[joint]),
        "dof_adr": int(model.jnt_dofadr[joint]),
    }


def _reset_stone(robot: Any, stone_info: dict[str, int], stone_config: dict[str, float | bool]) -> None:
    if not stone_info:
        return
    qpos = stone_info["qpos_adr"]
    qvel = stone_info["dof_adr"]
    start, _direction = _stone_start_and_direction(stone_config)
    radius = float(stone_config.get("radius", 0.05))
    robot.data.qpos[qpos : qpos + 7] = np.asarray([start[0], start[1], radius, 1.0, 0.0, 0.0, 0.0])
    robot.data.qvel[qvel : qvel + 6] = 0.0


def _drive_stone(robot: Any, stone_info: dict[str, int], stone_config: dict[str, float | bool], t: float) -> None:
    if not stone_info or not bool(stone_config.get("enabled", False)):
        return
    qpos = stone_info["qpos_adr"]
    qvel = stone_info["dof_adr"]
    start_time = float(stone_config.get("start_time", 1.0))
    speed = float(stone_config.get("speed", 1.2))
    radius = float(stone_config.get("radius", 0.05))
    start, direction = _stone_start_and_direction(stone_config)
    if t < start_time:
        robot.data.qpos[qpos : qpos + 3] = np.asarray([start[0], start[1], radius])
        robot.data.qpos[qpos + 3 : qpos + 7] = np.asarray([1.0, 0.0, 0.0, 0.0])
        robot.data.qvel[qvel : qvel + 6] = 0.0
        return
    linear = direction * speed
    spin_axis = np.cross(np.asarray([0.0, 0.0, 1.0]), direction)
    robot.data.qvel[qvel : qvel + 3] = linear
    robot.data.qvel[qvel + 3 : qvel + 6] = spin_axis * (speed / max(radius, 1e-6))


def _stone_start_and_direction(stone_config: dict[str, float | bool]) -> tuple[np.ndarray, np.ndarray]:
    angle = np.deg2rad(float(stone_config.get("angle_deg", 0.0)))
    distance = float(stone_config.get("start_distance", 0.95))
    target = np.asarray(
        [float(stone_config.get("target_x", 0.18)), float(stone_config.get("target_y", 0.0))],
        dtype=np.float64,
    )
    start = target + distance * np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
    direction_2d = target - start
    direction_2d /= max(float(np.linalg.norm(direction_2d)), 1e-9)
    return start, np.asarray([direction_2d[0], direction_2d[1], 0.0], dtype=np.float64)


def _extract_stone_state(robot: Any, stone_info: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    if not stone_info:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    qpos = stone_info["qpos_adr"]
    qvel = stone_info["dof_adr"]
    return (
        np.asarray(robot.data.qpos[qpos : qpos + 3], dtype=np.float32),
        np.asarray(robot.data.qvel[qvel : qvel + 3], dtype=np.float32),
    )


def _stone_contact_part(robot: Any, stone_info: dict[str, int]) -> int | None:
    if not stone_info:
        return None
    stone_geom = stone_info["geom_id"]
    model = robot.model
    data = robot.data
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        if int(contact.geom1) == stone_geom:
            other_geom = int(contact.geom2)
        elif int(contact.geom2) == stone_geom:
            other_geom = int(contact.geom1)
        else:
            continue
        body_id = int(model.geom_bodyid[other_geom])
        part = _body_id_to_part(robot, body_id)
        if part is not None:
            return part
    return None


def _body_id_to_part(robot: Any, body_id: int) -> int | None:
    try:
        import mujoco  # type: ignore

        name = mujoco.mj_id2name(robot.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
    except Exception:
        name = ""
    if name == "base":
        return 0
    if name.startswith("FL_"):
        return 1
    if name.startswith("FR_"):
        return 2
    if name.startswith("RL_"):
        return 3
    if name.startswith("RR_"):
        return 4
    return None


def _contact_events_to_episodes(events: list[dict[str, float | int | str]], dt: float) -> list[dict[str, float | int | str]]:
    if not events:
        return []
    episodes: list[dict[str, float | int | str]] = []
    current = {
        "start": float(events[0]["t"]),
        "end": float(events[0]["t"]) + dt,
        "target_body": int(events[0]["body_part_id"]),
        "body_part_id": int(events[0]["body_part_id"]),
        "source": "rolling_stone",
        "kind": "rolling_stone_contact",
    }
    last_step = int(events[0]["step"])
    for event in events[1:]:
        step = int(event["step"])
        body = int(event["body_part_id"])
        if body == current["target_body"] and step <= last_step + 1:
            current["end"] = float(event["t"]) + dt
        else:
            current["duration"] = float(current["end"]) - float(current["start"])
            episodes.append(current)
            current = {
                "start": float(event["t"]),
                "end": float(event["t"]) + dt,
                "target_body": body,
                "body_part_id": body,
                "source": "rolling_stone",
                "kind": "rolling_stone_contact",
            }
        last_step = step
    current["duration"] = float(current["end"]) - float(current["start"])
    episodes.append(current)
    return episodes


class FanSpeedController:
    def __init__(self, pulse_physics: dict[str, float | bool], dt: float) -> None:
        self.idle_hz = float(pulse_physics.get("fan_idle_hz", 24.0))
        self.max_hz = float(pulse_physics.get("fan_max_hz", 70.0))
        self.tau = max(float(pulse_physics.get("fan_response_tau", 0.75)), 1e-3)
        self.dt = float(dt)
        self.current_hz = float(pulse_physics.get("fan_hz", 42.0))
        self.heat = 0.0

    def update(self, state: dict[str, np.ndarray]) -> float:
        torque_load = float(np.mean(np.abs(state["tau"])) / 24.0)
        joint_speed_load = float(np.mean(np.abs(state["dq"])) / 18.0)
        body_speed_load = float(np.linalg.norm(state["root_vel"]) / 1.2)
        accel_load = float(max(0.0, np.linalg.norm(state["imu_accel"]) - 9.81) / 12.0)
        activity = np.clip(0.45 * torque_load + 0.25 * joint_speed_load + 0.20 * body_speed_load + 0.10 * accel_load, 0.0, 1.0)

        # Thermal proxy: heat rises quickly under load and cools slowly at rest.
        heat_target = activity
        heat_tau = 1.8 if heat_target > self.heat else 4.0
        self.heat += (self.dt / heat_tau) * (heat_target - self.heat)
        self.heat = float(np.clip(self.heat, 0.0, 1.0))

        target_hz = self.idle_hz + (self.max_hz - self.idle_hz) * self.heat
        alpha = np.clip(self.dt / self.tau, 0.0, 1.0)
        self.current_hz += float(alpha * (target_hz - self.current_hz))
        self.current_hz = float(np.clip(self.current_hz, self.idle_hz, self.max_hz))
        return self.current_hz


def _pre_step_state(robot: Any) -> dict[str, np.ndarray]:
    q, dq = _joint_state(robot)
    del q
    tau = _extract_torque(robot, None, np.zeros((GO2_ACTION_DIM,), dtype=np.float32))
    return {
        "dq": dq,
        "tau": tau,
        "root_vel": _extract_root_vel(robot),
        "imu_accel": _extract_imu_accel(robot),
    }


def _pulse_specs(pulse_physics: dict[str, float | bool]) -> list[dict[str, float | np.ndarray]]:
    return [
        {
            "hz": float(pulse_physics.get("fan_hz", 42.0)),
            "mount": np.asarray([0.02, 0.0, 0.03], dtype=np.float64),
            "axis": np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
            "bearing_torque": float(pulse_physics.get("fan_torque_nm", 0.015)),
            "imbalance_force": float(pulse_physics.get("fan_imbalance_force_n", 0.12)),
            "phase_offset": 0.0,
        },
        {
            "hz": float(pulse_physics.get("radar_hz", 8.0)),
            "mount": np.asarray([0.27, 0.0, 0.11], dtype=np.float64),
            "axis": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "bearing_torque": float(pulse_physics.get("radar_torque_nm", 0.006)),
            "imbalance_force": float(pulse_physics.get("radar_imbalance_force_n", 0.03)),
            "phase_offset": 0.5,
        },
    ]


def _mechanism_wrench(t: float, spec: dict[str, float | np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(spec["axis"], dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    ref = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(axis, ref))) > 0.9:
        ref = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(axis, ref)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(axis, u)
    phase = 2.0 * np.pi * float(spec["hz"]) * t + float(spec["phase_offset"])
    imbalance_force = float(spec["imbalance_force"]) * (np.cos(phase) * u + np.sin(phase) * v)
    bearing_torque = float(spec["bearing_torque"]) * np.sin(phase) * axis
    mount = np.asarray(spec["mount"], dtype=np.float64)
    mount_torque = np.cross(mount, imbalance_force)
    return imbalance_force, bearing_torque + mount_torque


def _robot_step(robot: Any) -> None:
    method = getattr(robot, "step", None)
    if callable(method):
        method()


def _joint_state(robot: Any) -> tuple[np.ndarray, np.ndarray]:
    result = _call(robot, ["getJointStates", "get_joint_states"])
    if isinstance(result, dict):
        return _vec(result["q"], GO2_ACTION_DIM), _vec(result["dq"], GO2_ACTION_DIM)
    if isinstance(result, tuple) and len(result) >= 2:
        return _vec(result[0], GO2_ACTION_DIM), _vec(result[1], GO2_ACTION_DIM)
    array = np.asarray(result, dtype=np.float32)
    if array.shape[0] >= GO2_ACTION_DIM * 2:
        return array[:GO2_ACTION_DIM], array[GO2_ACTION_DIM : GO2_ACTION_DIM * 2]
    raise RuntimeError("Could not unpack Go2Py joint state into 12 q and 12 dq values.")


def _extract_action(result: Any, controller: Any) -> np.ndarray:
    for candidate in [result, getattr(controller, "last_action", None), getattr(controller, "action", None)]:
        array = _maybe_vec(candidate, GO2_ACTION_DIM)
        if array is not None:
            return array
    return np.zeros((GO2_ACTION_DIM,), dtype=np.float32)


def _extract_torque(robot: Any, result: Any, fallback: np.ndarray) -> np.ndarray:
    joint_state = _try_call(robot, "getJointStates")
    if isinstance(joint_state, dict) and "tau_est" in joint_state:
        return _vec(joint_state["tau_est"], GO2_ACTION_DIM)
    for candidate in [
        result,
        _try_call(robot, "getTorque"),
        _try_call(robot, "getTorques"),
        _try_call(robot, "getMotorTorques"),
    ]:
        array = _maybe_vec(candidate, GO2_ACTION_DIM)
        if array is not None:
            return array
    return fallback.astype(np.float32)


def _extract_foot_contact(robot: Any) -> np.ndarray:
    for name in ["getFootContacts", "getFootContact", "get_contact_state"]:
        value = _try_call(robot, name)
        array = _maybe_vec(value, 4)
        if array is not None:
            return (array > 0.0).astype(np.float32)
    return np.zeros((4,), dtype=np.float32)


def _extract_root_pos(robot: Any) -> np.ndarray:
    pose = _try_call(robot, "getPose")
    if isinstance(pose, tuple) and len(pose) >= 1:
        array = _maybe_vec(pose[0], 3)
        if array is not None:
            return array
    data = getattr(robot, "data", None)
    qpos = getattr(data, "qpos", None)
    array = _maybe_vec(qpos, 3)
    if array is not None:
        return array
    return _call_vec(robot, ["getBasePosition", "getBasePos", "getPosition"], 3)


def _extract_root_vel(robot: Any) -> np.ndarray:
    data = getattr(robot, "data", None)
    qvel = getattr(data, "qvel", None)
    array = _maybe_vec(qvel, 3)
    if array is not None:
        return array
    return _call_vec(robot, ["getBaseVelocity", "getBaseVel", "getLinearVelocity"], 3)


def _extract_imu_orientation(robot: Any) -> np.ndarray:
    data = getattr(robot, "data", None)
    qpos = getattr(data, "qpos", None)
    array = _maybe_vec(None if qpos is None else np.asarray(qpos)[3:7], 4)
    if array is not None:
        return array
    quat = np.zeros((4,), dtype=np.float32)
    quat[0] = 1.0
    return quat


def _extract_imu_gyro(robot: Any) -> np.ndarray:
    data = getattr(robot, "data", None)
    sensordata = getattr(data, "sensordata", None)
    array = _maybe_vec(None if sensordata is None else np.asarray(sensordata)[3:6], 3)
    if array is not None:
        return array
    qvel = getattr(data, "qvel", None)
    array = _maybe_vec(None if qvel is None else np.asarray(qvel)[3:6], 3)
    return np.zeros((3,), dtype=np.float32) if array is None else array


def _extract_imu_accel(robot: Any) -> np.ndarray:
    data = getattr(robot, "data", None)
    sensordata = getattr(data, "sensordata", None)
    array = _maybe_vec(None if sensordata is None else np.asarray(sensordata)[0:3], 3)
    return np.zeros((3,), dtype=np.float32) if array is None else array


def _call_vec(obj: Any, names: list[str], dim: int) -> np.ndarray:
    for name in names:
        value = _try_call(obj, name)
        array = _maybe_vec(value, dim)
        if array is not None:
            return array
    return np.zeros((dim,), dtype=np.float32)


def _call(obj: Any, names: list[str]) -> Any:
    for name in names:
        value = _try_call(obj, name)
        if value is not None:
            return value
    raise RuntimeError(f"None of these methods exist on {type(obj).__name__}: {names}")


def _try_call(obj: Any, name: str) -> Any:
    method = getattr(obj, name, None)
    if callable(method):
        return method()
    return None


def _maybe_vec(value: Any, dim: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape[0] < dim:
        return None
    return np.nan_to_num(array[:dim]).astype(np.float32)


def _vec(value: Any, dim: int) -> np.ndarray:
    array = _maybe_vec(value, dim)
    if array is None:
        raise RuntimeError(f"Expected vector with at least {dim} values.")
    return array


if __name__ == "__main__":
    main()
