"""
Training entry point for the pen→cup diffusion/VLA policies.

This script wires together the dataset loader and policy class.  It
parses command‑line arguments (batch size, epochs, horizon, etc.),
constructs the dataset and model and runs training.  Logging and
checkpointing are kept simple to avoid unnecessary complexity.

Student tasks:
  - You are encouraged to modify this file to add argument parsing,
    checkpointing, and any additional features you need for your
    experiments.
"""

import argparse
import os
import torch

from vla_pen_cup.data.datasets import PenCupDataset, list_demo_files
from vla_pen_cup.policy.diffusion_policy import DiffusionPolicy


def main():
    parser = argparse.ArgumentParser(description="Train a diffusion/VLA policy for pen→cup task")
    parser.add_argument("--data_dir", type=str, default="data/teleop", help="Directory containing demonstration files")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--horizon", type=int, default=16, help="Number of time steps per training segment")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to train on")
    args = parser.parse_args()

    # List demonstration files
    demo_files = list_demo_files(args.data_dir)
    if not demo_files:
        raise FileNotFoundError(f"No demonstration files found in {args.data_dir}.  Collect data first.")

    # Construct dataset and policy
    dataset = PenCupDataset(demo_files)
    policy = DiffusionPolicy()

    # Train the policy
    print(f"Training on {len(dataset.train_demos)} demonstrations")
    policy.train_loop(dataset, epochs=args.epochs, batch_size=args.batch_size, horizon=args.horizon, device=args.device)

    # Save model checkpoint
    ckpt_path = os.path.join("checkpoints", "policy.ckpt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(policy.state_dict(), ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
