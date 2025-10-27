"""
Tiny 2D diffusion model for educational purposes.

This module contains a minimal implementation of a diffusion model that
learns to denoise 2D data points drawn from a simple distribution (e.g.,
a spiral).  It is intended to accompany the notebook
`notebooks/02_tiny_diffusion.ipynb`.  You will implement the noise
schedule, forward diffusion and reverse denoising process.

The high‑level recipe:
  1. Define a forward noise schedule β_t and q(x_t | x_{t-1}).
  2. Sample trajectories x_t at various timesteps T.
  3. Train a neural network ε_θ(x_t, t) to predict the added noise.
  4. Use the network to iteratively denoise samples.

In this skeleton, you must fill in the training loop and sampling
procedure.  You can use a simple MLP as the denoiser.
"""

from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyDiffusion2D(nn.Module):
    def __init__(self, hidden_dim: int = 64, timesteps: int = 1000):
        super().__init__()
        self.timesteps = timesteps
        self.denoiser = nn.Sequential(
            nn.Linear(2 + 1, hidden_dim),  # 2D point + scalar timestep
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # predict noise on 2D
        )
        # Define a simple linear β schedule
        self.register_buffer(
            "betas", torch.linspace(1e-4, 0.02, timesteps)
        )
        # Precompute alphas and cumulative products
        alphas = 1.0 - self.betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict noise ε_θ(x_t, t) for given noised samples."""
        # Concatenate timestep (normalized) to input
        t_norm = t.float() / self.timesteps
        t_embed = t_norm.view(-1, 1)
        x_in = torch.cat([x_t, t_embed], dim=1)
        return self.denoiser(x_in)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Diffusion forward process: sample q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod[t]).view(-1, 1)
        return sqrt_alphas_cumprod * x_0 + sqrt_one_minus_alphas_cumprod * noise

    def p_sample(self, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """One reverse denoising step at timestep t."""
        beta_t = self.betas[t]
        sqrt_recip_alpha = torch.sqrt(1.0 / (1.0 - beta_t))
        sqrt_recipm1_alpha = torch.sqrt(beta_t / (1.0 - beta_t))
        eps_theta = self(x_t, torch.tensor([t], device=x_t.device)).view_as(x_t)
        # Compute posterior mean
        mean = sqrt_recip_alpha * (x_t - beta_t * eps_theta / torch.sqrt(1.0 - self.alphas_cumprod[t]))
        if t == 0:
            return mean
        noise = torch.randn_like(x_t)
        return mean + sqrt_recipm1_alpha * noise

    def sample(self, batch_size: int) -> torch.Tensor:
        """Generate samples from the model via iterative denoising."""
        device = next(self.parameters()).device
        x_t = torch.randn(batch_size, 2, device=device)
        for t in reversed(range(self.timesteps)):
            x_t = self.p_sample(x_t, t)
        return x_t

    def train_step(self, batch: torch.Tensor) -> torch.Tensor:
        """Compute loss for a batch of clean samples.

        Args:
            batch: Tensor of shape (N, 2) containing clean 2D data points.

        Returns:
            loss: Scalar tensor.
        """
        device = next(self.parameters()).device
        N = batch.shape[0]
        t = torch.randint(0, self.timesteps, (N,), device=device)
        noise = torch.randn_like(batch)
        x_t = self.q_sample(batch, t, noise)
        eps_pred = self(x_t, t)
        return F.mse_loss(eps_pred, noise)
