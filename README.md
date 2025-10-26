# Pen→Cup Vision‑Language‑Action Learning Stack

Welcome! This repository scaffolds a complete learning project for a *pen‑to‑cup* pick‑and‑place task.  It is designed to support a hands‑on course where you will implement key model components (transformer, diffusion, flow‑matching) while relying on provided infrastructure for simulation, data collection, training and evaluation.

## Directory layout

```text
env/
  mujoco_scene.xml       # MuJoCo XML describing table, cup, pen, camera
  sim_env.py            # Gym‑like wrapper with reset(), step() and render()

data/
  datasets.py           # Dataset helpers (loading NPZ/PT, splitting train/val)
  teleop/               # Placeholder for teleoperated demonstration files

policy/
  backbones.py          # Vision/text encoder wrappers (CLIP/SigLIP, ViT)
  tiny_transformer.py   # Notebook‑style implementation of a toy transformer
  tiny_diffusion_2d.py  # Minimal 2D diffusion demo for intuition
  diffusion_policy.py   # Diffusion policy training/inference scaffold
  vla_head.py           # OpenVLA‑style vision+language fusion head scaffold
  train.py              # Main training script with argument parsing

eval/
  eval_sim.py           # Evaluate policies on fixed MuJoCo seeds
  eval_real.py          # Evaluate policies on a real robot (ROS 2 bridge)

ros2_bridge/
  policy_node.py        # ROS 2 node to run a trained policy at 20 Hz

scripts/
  collect_teleop_sim.py # Teleoperation script for collecting sim demos
  collect_teleop_real.py# Teleoperation script for collecting real demos

notebooks/
  01_tiny_transformer.ipynb
  02_tiny_diffusion.ipynb
```

## Student responsibilities

You will **implement** the core learning components to develop intuition and skills:

1. **Tiny Transformer** (`policy/tiny_transformer.py` and `notebooks/01_tiny_transformer.ipynb`)
   - Implement an encoder‑only transformer on a toy masked token task.
   - Visualize attention weights and training curves.

2. **Tiny Diffusion** (`policy/tiny_diffusion_2d.py` and `notebooks/02_tiny_diffusion.ipynb`)
   - Implement a 2D Gaussian diffusion model to denoise samples along a spiral.
   - Experiment with noise schedules and sampling trajectories.

3. **Diffusion Policy** (modify `policy/diffusion_policy.py`)
   - Integrate your own policy architecture (e.g., MLP or ViT trunk) into the provided training loop.
   - Experiment with action scaling, context windows and loss weights.

4. **VLA Head** (`policy/vla_head.py`)
   - Design and implement a simple vision‑language fusion head (e.g., FiLM or concatenation) that maps fused features to actions.

5. **Training & Experimentation** (`policy/train.py`)
   - Configure and launch training runs, adjust hyper‑parameters, log results, and perform ablations.

6. **Teleoperation & Data Collection**
   - Use `scripts/collect_teleop_sim.py` and later `scripts/collect_teleop_real.py` to gather demonstrations.
   - Inspect and clean the saved datasets in `data/teleop/`.

All other infrastructure (environment, dataset loaders, teleop scripts, ROS 2 bridge, evaluation harness) is provided for you as scaffolding.  You are welcome to inspect and extend these utilities, but you should not need to reinvent them.

## Provided scaffolding

The following components are **implemented** for you and ready to use:

* **MuJoCo environment** (`env/sim_env.py` and `env/mujoco_scene.xml`):
  - A gym‑like interface that supports reset and stepping with 6‑DoF actions.
  - Camera rendering at configurable resolutions.
  - Deterministic resets using saved initial states.

* **Dataset module** (`data/datasets.py`):
  - Functions to load demonstration datasets from NPZ/PT files.
  - Utility to split data into train/validation subsets.

* **Teleoperation scripts** (`scripts/collect_teleop_sim.py`, `scripts/collect_teleop_real.py`):
  - Keyboard and space‑mouse teleoperation for simulation and real robot.
  - Stores sequences of observations, actions and metadata in a unified format.

* **Evaluation harness** (`eval/eval_sim.py`, `eval/eval_real.py`):
  - Runs your trained policy on a fixed battery of initial states.
  - Logs success rates, time to success and video rollouts.

* **ROS 2 bridge** (`ros2_bridge/policy_node.py`):
  - Wraps your trained policy into a node that publishes Δposes at 20 Hz with safety clamps.
  - Provides an emergency stop service and a simple interface for manual overrides.

All scaffolding code is intentionally lightweight and commented to help you understand how it works.  Feel free to improve or extend it as you see fit, but you can treat it as a reliable “black box” while focusing on the core learning components.

## Getting started

1. Create a Python virtual environment and install the required dependencies (see `requirements.txt` in your course materials).
2. Run `python env/sim_env.py` to render a random initial state of the MuJoCo environment.
3. Use `scripts/collect_teleop_sim.py` to gather your first 50 demonstrations.
4. Begin by opening `notebooks/01_tiny_transformer.ipynb` and `notebooks/02_tiny_diffusion.ipynb` to implement the toy models.
5. Once you’ve collected data and implemented the toy models, start modifying `policy/diffusion_policy.py` and `policy/vla_head.py` to train your first policy.

Have fun, and remember that this course emphasizes understanding through implementation.  The scaffolding takes care of the plumbing so you can focus on the models!