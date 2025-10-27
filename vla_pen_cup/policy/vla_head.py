"""
OpenVLA‑style fusion head for the pen→cup task.

This module defines a simple vision‑language fusion mechanism that
combines features from a vision encoder and a text encoder, then
predicts actions via a small head network.  You should experiment with
different fusion strategies, such as concatenation, FiLM or cross
attention, and evaluate their impact on performance.

Student tasks:
  - Fill in the forward pass of `VLAHead` to combine the inputs and
    produce action predictions.
  - You may add additional layers or parameters as needed.

Dependencies: PyTorch.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLAHead(nn.Module):
    def __init__(self, vision_dim: int, text_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        # Simple MLP head.  Feel free to replace with FiLM or more complex fusion.
        self.fc1 = nn.Linear(vision_dim + text_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, vision_feats: torch.Tensor, text_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Fuse vision and text features and output an action.

        Args:
            vision_feats: Tensor of shape (B, vision_dim)
            text_feats: Tensor of shape (B, text_dim) or None if no language
        Returns:
            actions: Tensor of shape (B, action_dim)
        """
        if text_feats is None:
            # Use zeros if no language provided
            text_feats = torch.zeros_like(vision_feats[:, :0])
        x = torch.cat([vision_feats, text_feats], dim=1)
        x = F.relu(self.fc1(x))
        actions = self.fc2(x)
        return actions
