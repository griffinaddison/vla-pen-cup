"""
Diffusion Policy scaffold for the pen→cup task.

This module defines a skeleton class `DiffusionPolicy` and a training
function.  It wraps a diffusion model that learns to map sequences of
images (and optionally proprio and language) to action sequences.  You
will experiment with different architectures for the denoiser and
conditioning mechanisms.  The provided code handles dataset iteration,
loss computation and basic logging.

Student tasks:
  - Fill in the denoiser architecture in `__init__()` and the forward
    pass for generating actions.
  - Implement the training loop in `train_loop()` using batches from
    `PenCupDataset`.  At minimum, you should sample random timesteps,
    compute noisy actions and minimize a mean squared error between
    predicted and target noise (see diffusion literature for details).
  - Extend the class to incorporate language conditioning if needed.

Dependencies:
  - Requires PyTorch.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vla_pen_cup.policy.backbones import build_vision_encoder, build_text_encoder
from vla_pen_cup.data.datasets import PenCupDataset


class DiffusionPolicy(nn.Module):
    def __init__(
        self,
        image_encoder_name: str = "vit_small",
        text_encoder_name: str = "none",
        action_dim: int = 5,
        horizon: int = 16,
        timesteps: int = 100,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.horizon = horizon
        self.timesteps = timesteps
        # Build encoders
        self.vision_encoder = build_vision_encoder(image_encoder_name)
        self.text_encoder = build_text_encoder(text_encoder_name)
        # TODO: define your denoiser network here.  It should take as input
        # a stack of image features (and optionally language/proprio) at a
        # given timestep and output a noise prediction for the action sequence.
        self.denoiser = nn.Sequential(
            nn.Linear(512, hidden_dim),  # placeholder: adjust input dim
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * horizon),
        )
        # β schedule for diffusion; simple linear schedule
        self.register_buffer(
            "betas", torch.linspace(1e-4, 0.02, timesteps)
        )
        alphas = 1.0 - self.betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

    def forward(self, obs: Dict[str, torch.Tensor], t: torch.Tensor) -> torch.Tensor:
        """Predict noise ε on the action sequence given observations at time t."""
        # Encode images
        images = obs["rgb"]  # shape (B, horizon, C, H, W)
        B, H, C, Hh, Ww = images.shape
        images_flat = images.view(B * H, C, Hh, Ww)
        img_feats = self.vision_encoder(images_flat)
        # Flatten and reshape back: assume global pooled features
        if isinstance(img_feats, (tuple, list)):
            img_feats = img_feats[0]
        img_feats = img_feats.view(B, H, -1)
        # TODO: include language and proprio features here
        # Concatenate along horizon dimension
        feats = img_feats.view(B, -1)
        # Concatenate timestep embedding
        t_norm = t.float() / self.timesteps
        t_embed = t_norm.view(-1, 1).repeat(1, feats.size(1))
        x_in = torch.cat([feats, t_embed], dim=1)
        eps_pred = self.denoiser(x_in)
        return eps_pred.view(B, self.horizon, -1)

    def q_sample(self, actions: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion on action sequences."""
        if noise is None:
            noise = torch.randn_like(actions)
        sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1, 1)
        sqrt_one_minus = torch.sqrt(1.0 - self.alphas_cumprod[t]).view(-1, 1, 1)
        return sqrt_alphas_cumprod * actions + sqrt_one_minus * noise

    def train_loop(
        self,
        dataset: PenCupDataset,
        epochs: int = 10,
        batch_size: int = 4,
        horizon: int = 16,
        device: str = "cuda",
    ):
        """Example training loop.

        Args:
            dataset: PenCupDataset with demonstration data.
            epochs: Number of passes over the dataset.
            batch_size: Batch size for training.
            horizon: Number of time steps per segment.
            device: Device to run training on.
        """
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)
        for epoch in range(epochs):
            batch = dataset.sample_batch(batch_size=batch_size, horizon=horizon)
            # Convert to torch tensors
            rgb = torch.tensor(batch["rgb"], dtype=torch.float32, device=device).permute(0, 1, 4, 2, 3) / 255.0
            actions = torch.tensor(batch["action"], dtype=torch.float32, device=device)
            # Sample timesteps and noise
            t = torch.randint(0, self.timesteps, (batch_size,), device=device)
            noise = torch.randn_like(actions)
            actions_noisy = self.q_sample(actions, t, noise)
            # Forward pass
            obs = {"rgb": rgb}
            eps_pred = self(obs, t)
            loss = F.mse_loss(eps_pred, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: loss={loss.item():.4f}")
