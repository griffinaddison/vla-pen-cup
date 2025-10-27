"""
Dataset helpers for the pen→cup task.

This module defines a simple `PenCupDataset` class that loads demonstration
trajectories from NPZ or PyTorch tensor files.  Each trajectory contains
observations and actions sampled at a fixed rate.  You can split the
dataset into train/validation subsets and create mini‑batches for training.

Student tasks:
  - You do not need to implement the dataset class itself.  Use it to
    iterate over your collected data.

File format:
  Each demonstration is saved as a dictionary with keys:
    - 'rgb': uint8 array of shape (T, H, W, 3)
    - 'proprio' (optional): float array of shape (T, D)
    - 'action': float array of shape (T, 5)
    - 'done': bool array of shape (T,)
    - 'language' (optional): string describing the task

  Multiple demonstrations are stacked in a list and saved with np.savez or
  torch.save.  See `scripts/collect_teleop_sim.py` for example usage.
"""

import os
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch


class PenCupDataset:
    def __init__(self, demo_files: List[str], split: float = 0.8, seed: int = 0):
        """Load demonstrations from a list of files.

        Args:
            demo_files: List of file paths (.npz or .pt) containing
                demonstration data.  Each file should contain a list of
                trajectory dicts with keys described above.
            split: Fraction of data to use for training (rest used for
                validation).  Ignored if using full dataset.
            seed: Random seed for train/val split.
        """
        self.demos: List[Dict] = []
        for f in demo_files:
            if f.endswith(".npz"):
                with np.load(f, allow_pickle=True) as data:
                    demos = data["demos"].tolist()
            elif f.endswith(".pt"):
                demos = torch.load(f)
            else:
                raise ValueError(f"Unsupported file extension: {f}")
            self.demos.extend(demos)
        # Shuffle and split
        rng = np.random.default_rng(seed)
        rng.shuffle(self.demos)
        split_idx = int(len(self.demos) * split)
        self.train_demos = self.demos[:split_idx]
        self.val_demos = self.demos[split_idx:]

    def __len__(self) -> int:
        return len(self.train_demos)

    def sample_batch(self, batch_size: int = 8, horizon: int = 16) -> Dict[str, np.ndarray]:
        """Randomly sample a batch of segments.

        Args:
            batch_size: Number of segments in the batch.
            horizon: Number of time steps per segment.

        Returns:
            batch: Dict with keys 'rgb', 'proprio', 'action', 'done', 'language'.
        """
        batch = {"rgb": [], "proprio": [], "action": [], "done": [], "language": []}
        for _ in range(batch_size):
            traj = np.random.choice(self.train_demos)
            T = traj["rgb"].shape[0]
            if T <= horizon:
                start = 0
            else:
                start = np.random.randint(0, T - horizon)
            end = start + horizon
            batch["rgb"].append(traj["rgb"][start:end])
            if "proprio" in traj:
                batch["proprio"].append(traj["proprio"][start:end])
            batch["action"].append(traj["action"][start:end])
            batch["done"].append(traj["done"][start:end])
            batch["language"].append(traj.get("language", ""))
        # Stack into arrays; use None for missing keys
        batch_out: Dict[str, np.ndarray] = {}
        batch_out["rgb"] = np.stack(batch["rgb"], axis=0)
        if batch["proprio"]:
            batch_out["proprio"] = np.stack(batch["proprio"], axis=0)
        batch_out["action"] = np.stack(batch["action"], axis=0)
        batch_out["done"] = np.stack(batch["done"], axis=0)
        batch_out["language"] = batch["language"]
        return batch_out


def list_demo_files(directory: str) -> List[str]:
    """Recursively list all NPZ/PT files in a directory."""
    demo_files = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.endswith(".npz") or f.endswith(".pt"):
                demo_files.append(os.path.join(root, f))
    return sorted(demo_files)


if __name__ == "__main__":
    # Example usage
    demo_dir = os.path.join(os.path.dirname(__file__), "teleop")
    files = list_demo_files(demo_dir)
    if not files:
        print(f"No demo files found in {demo_dir}.  Collect data first.")
    else:
        ds = PenCupDataset(files, split=0.8)
        batch = ds.sample_batch(batch_size=2, horizon=8)
        print("Batch keys:", batch.keys())
