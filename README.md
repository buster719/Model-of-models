# MoM Phase 1: Continuous Self-Boundary Field

Phase 1 is a minimal experimental bench for comparing discrete sequence models and continuous-time body-state models on the emergence and maintenance of a self-boundary field `B(t)`.

It intentionally does not implement LLMs, reinforcement learning, a full MoM stack, or real robot control.

## Quick Start

```bash
python scripts/collect_data.py --config configs/env_worm.yaml
python scripts/train.py --model gru
python scripts/train.py --model neural_ode
python scripts/compare_models.py --models gru neural_ode --metrics boundary_stability timewarp_robustness disturbance_attribution
python scripts/multiseed_compare.py --seeds 7 13 23 --models gru transformer neural_ode lnn --epochs 4
python scripts/analyze_disturbance_event.py --run-dir outputs/multiseed_3x4_sanitized/seed_7/runs/neural_ode --data-dir outputs/multiseed_3x4_sanitized/seed_7/data --event-index 1
python scripts/collect_data.py --config configs/env_go2.yaml --env go2
```

The MuJoCo environment is used when `mujoco` is installed. If MuJoCo is unavailable, collection falls back to a deterministic synthetic worm backend so the repository can still run end to end.

## Outputs

Data collection writes:

- `outputs/trajectory.npz`
- `outputs/events.jsonl`
- `outputs/metadata.json`

Training writes:

- `outputs/runs/<model>/checkpoint.pt`
- `outputs/runs/<model>/metrics.json`
- `outputs/runs/<model>/prediction_error.png`
- `outputs/runs/<model>/boundary.png`

## Project Shape

```text
configs/        YAML configs for env and training
mom/envs/       MuJoCo XML generation, environment wrapper, perturbations, tools
mom/data/       SensorEvent, datasets, replay buffer, time warp helpers
mom/models/     Shared interface, GRU, Transformer, continuous-time placeholders
mom/training/   Losses, trainer, evaluation helpers
mom/metrics/    Phase 1 metrics
mom/viz/        Plotting and rendering helpers
scripts/        CLI entrypoints
```

## Current Scope

Implemented:

- articulated worm XML generator with touch, joint, and force/torque sensors
- free-root moving worm with a scripted peristaltic crawl scaffold
- asynchronous `SensorEvent` logging from MuJoCo `sensordata`, motor efference copy, and contact pairs
- scripted movement policies and perturbation scheduling
- JSONL/NPZ dataset export
- shared `BodyStateModel` interface
- GRU baseline
- Transformer strong sequence baseline with bounded event subsampling
- placeholder continuous-time model interface plus Euler Neural ODE-style baseline
- real ncps-backed CfC/LTC variants: `cfc`, `ltc`, `ncp_cfc`, `ncp_ltc`
- basic future sensor prediction training loop
- basic `E(t)` and `B(t)` visualization

The default worm uses a free root and a scripted `peristaltic_crawl` policy. Root position and velocity are exported as `root_pos` / `root_vel` events and are included in `trajectory.npz`.

## Unitree Go2

The repository can also collect Phase 1 data from the MuJoCo Menagerie Unitree Go2 model. Download or sparse-checkout Menagerie so this path exists:

```text
~/.cache/mom_phase1/mujoco_menagerie/unitree_go2/scene.xml
```

Then run:

```bash
python scripts/collect_data.py --config configs/env_go2.yaml --env go2 --output-dir outputs_go2/check/data
python scripts/train.py --model neural_ode --data-dir outputs_go2/check/data --output-dir outputs_go2/check/runs/neural_ode --epochs 2
```

Go2 export includes 12 joint positions, 12 joint velocities, 12 actuator forces, four foot-contact channels, root position, and root velocity. Go2 defaults to pure MuJoCo movement: root motion comes from joint torques, contact, and friction. Set `policy.kinematic_advance: true` only for diagnostic scaffold runs.

## Phase 2 Data Sources

Phase 2 uses stronger Go2 embodied data instead of relying on the scripted worm/trot data:

1. Go2Py / Walk These Ways policy rollouts.
2. Real Go2 datasets normalized into Go2 NPZ arrays.

Collect Go2Py data after installing Go2Py in the active environment:

```bash
python scripts/collect_go2py_data.py \
  --duration 30 \
  --x-vel 0.4 \
  --output-dir outputs_go2/go2py_wtw/data
```

The script expects Go2Py to expose `Go2Py.sim.mujoco.Go2Sim` and the Walk These Ways controller. It records the rollout into the same files used by the existing LNN/Transformer training code:

```text
events.jsonl
trajectory.npz
metadata.json
```

For real Go2 datasets, first extract or normalize the source data into an NPZ with:

```text
joint_pos        [T, 12] required
joint_vel        [T, 12] required
foot_contact     [T, 4]  required
query_times      [T]     optional
actuator_force   [T, 12] optional
root_pos         [T, 3]  optional
root_vel         [T, 3]  optional
imu_orientation  [T, 4]  optional, base/IMU quaternion in wxyz order
imu_gyro         [T, 3]  optional
imu_accel        [T, 3]  optional
actions          [T, 12] optional
pulse_state      [T, 14] optional, fan/radar phase, normalized velocity, reaction torque, imbalance force
```

Then convert it:

```bash
python scripts/convert_go2_npz_dataset.py \
  --input data/go2_real/sequence_001.npz \
  --output-dir outputs_go2/real_sequence_001/data \
  --source real_go2_dataset
```

Train the body-state models on either source exactly as before:

```bash
python scripts/train.py --model lnn --data-dir outputs_go2/go2py_wtw/data --output-dir outputs_go2/go2py_wtw/runs/lnn
python scripts/train.py --model transformer --data-dir outputs_go2/real_sequence_001/data --output-dir outputs_go2/real_sequence_001/runs/transformer
```

The legacy `lnn` model is a lightweight gated continuous-time placeholder. Use these names for real `ncps` liquid models:

```bash
python scripts/train.py --model cfc --data-dir outputs_go2/go2py_wtw/data --output-dir outputs_go2/go2py_wtw/runs/cfc
python scripts/train.py --model ltc --data-dir outputs_go2/go2py_wtw/data --output-dir outputs_go2/go2py_wtw/runs/ltc
python scripts/train.py --model ncp_cfc --data-dir outputs_go2/go2py_wtw/data --output-dir outputs_go2/go2py_wtw/runs/ncp_cfc
python scripts/train.py --model ncp_ltc --data-dir outputs_go2/go2py_wtw/data --output-dir outputs_go2/go2py_wtw/runs/ncp_ltc
```

Go2Py rollouts add two always-rotating internal pulse mechanisms by default:

```text
fan:   cooling fan phase and angular velocity
radar: rotating lidar phase and angular velocity
```

Each mechanism contributes:

```text
sin(phase), cos(phase), frequency_hz / pulse_velocity_scale_hz,
reaction_torque_xyz, imbalance_force
```

With the pulse mechanisms enabled, Go2 data has seven body parts:

```text
base, FL, FR, RL, RR, fan, radar
```

and the sensor vector grows from 56 to 70 dimensions:

```text
46 Go2 proprioceptive/root channels + 10 IMU channels + 14 pulse channels
```

The IMU channels are:

```text
orientation quaternion, gyro xyz, accelerometer xyz
```

Go2Py MuJoCo already defines an IMU site on the base and exposes accelerometer/gyro sensors, so `collect_go2py_data.py` reads those directly. By default the collector writes an augmented Go2 XML with two real hinge-jointed rotor bodies:

```text
mom_fan_rotor    joint: mom_fan_spin_joint
mom_radar_rotor  joint: mom_radar_spin_joint
```

The Go2 locomotion controller still sees only the original 12 leg joints; the collector separately drives the fan/radar hinge joints through `qfrc_applied` so MuJoCo computes their reaction on the base. Disable pulse channels with `--no-pulse`; use `--no-component-xml` for the older force-injection approximation; or keep pulse channels but disable rotor driving with `--no-pulse-physics`.

The radar is driven as a stable scanning rotor. The fan is load-adaptive: its target speed is a first-order thermal proxy computed from motor torque, joint speed, base speed, and IMU acceleration. Use `--fan-idle-hz`, `--fan-max-hz`, and `--fan-response-tau` to tune the cooling response.

## WSL Conda Example

If MuJoCo is installed in a WSL conda environment:

```powershell
wsl bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate worldmodel && cd "/mnt/c/Users/buster/Documents/New project" && python scripts/multiseed_compare.py --seeds 7 13 23 --models gru transformer neural_ode lnn --epochs 4'
```

The multiseed report is written to `outputs/multiseed/multiseed_report.json` unless `--output-dir` is provided.

## Event-Level Disturbance Analysis

Use `scripts/analyze_disturbance_event.py` to inspect one perturbation window directly. It extracts `B(t)` for the perturbed body part and a control body over a local pre/post window, then writes a JSON summary and PNG curve.

```bash
python scripts/analyze_disturbance_event.py \
  --run-dir outputs/multiseed_3x4_sanitized/seed_7/runs/neural_ode \
  --data-dir outputs/multiseed_3x4_sanitized/seed_7/data \
  --event-index 1 \
  --pre-steps 10 \
  --post-steps 10
```
