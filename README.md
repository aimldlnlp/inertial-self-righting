# Aerial Self-Righting with Reinforcement Learning

A CPU-only robotics engineering project exploring how a robot can reorient itself during free fall using internal actuation. The platform combines a rotating torso and four sliding masses with a MuJoCo simulation, a Gymnasium environment, and Proximal Policy Optimization (PPO).

https://github.com/user-attachments/assets/7446afe3-7c85-4567-983e-6ffcd334d4b9

The video uses recorded trajectories and includes successful and failed attempts. It is a simulation showcase; the visual design is illustrative and does not represent a validated physical robot.

## Engineering overview

- **Mechanism:** two articulated torso sections and four internally actuated sliding masses redistribute inertia during flight. The legs and tail are fixed.
- **Simulation:** MuJoCo floating-base dynamics, bounded internal actuation, ground-contact detection, and angular-momentum checks.
- **Control:** a scripted reference, independent PPO, an expert-assisted residual PPO policy, and a neutral-position baseline.
- **Evaluation:** matched initial conditions across nine scenarios, including orientation and angular-velocity perturbations and a lower drop height.
- **Implementation:** Python 3.12, Gymnasium, Stable-Baselines3, and CPU-only PyTorch.

## Observed results

| Controller | Successful scenarios |
| --- | ---: |
| Scripted control | 5 / 9 |
| Expert-assisted residual PPO | 5 / 9 |
| Independent PPO | 0 / 9 |
| Neutral-position control | 0 / 9 |

These are results from one deterministic evaluation of each controller on each case, not statistical estimates. Successful scripted and residual cases were checked at multiple simulation timesteps. Residual PPO uses the scripted controller and did not demonstrate an improvement over it; independent PPO did not achieve a successful case in this evaluation. The touchdown criteria include orientation, angular speed, joint configuration, and first-contact classification. They do not establish safe post-impact landing or hardware feasibility.

## Run locally

Requirements: Python 3.12, a CPU, and a virtual environment. Commands below use PowerShell on Windows; activate the equivalent virtual environment for your platform.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[environment]" pytest
python -m pip check
python -m pytest -q
```

The repository includes the MuJoCo model used by the environment as package data. A minimal headless installation check is also available:

```powershell
python scripts/smoke.py
```

To train a new independent PPO policy on CPU, select a new output directory so existing results are not overwritten:

```powershell
python -m felis0.train --config configs/ppo.yaml --out runs/my-training-run --seed 42
```

Evaluate a checkpoint produced by that run:

```powershell
python -m felis0.evaluate --checkpoint runs/my-training-run/final_model.zip
```

Training results vary with configuration and seed. The historical checkpoints, recorded evaluation traces, full internal experiment logs, and visual production pipeline are not included in this public package, so the published comparison cannot be reproduced from this repository alone.

## Repository layout

```text
src/felis0/       simulation, control, environment, training, evaluation
models/           physical MJCF models
configs/          simulation and PPO settings
scripts/smoke.py  headless dependency check
tests/            self-contained tests included in the public package
media/            recorded demonstration and preview image
```

The simulation is intended for engineering exploration and portfolio demonstration, not deployment on hardware.
