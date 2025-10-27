"""
Tiny transformer implementation for educational purposes.

This file contains a minimal encoder‑only transformer that operates on
tokenized sequences.  It is intended to accompany the notebook
`notebooks/01_tiny_transformer.ipynb`, where you will implement and
experiment with the core attention blocks.  The goal is to build
intuition for transformers before working with large pretrained models.

The provided skeleton defines the overall module structure.  You must
complete the forward pass and fill in the attention mechanism.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 100,
        embed_dim: int = 32,
        num_heads: int = 4,
        depth: int = 2,
        max_len: int = 128,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.layers = nn.ModuleList([
            TinyTransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Forward pass of the transformer.

        Args:
            idx: Long tensor of token indices of shape (batch, seq_len).

        Returns:
            logits: Float tensor of shape (batch, seq_len, vocab_size).
        """
        B, T = idx.shape
        x = self.embed(idx) + self.pos_embed[:, :T, :]
        for blk in self.layers:
            x = blk(x)
        x = self.ln(x)
        logits = self.head(x)
        return logits


class TinyTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.attn = TinySelfAttention(embed_dim, num_heads)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply self‑attention with residual connection
        attn_out = self.attn(self.ln1(x))
        x = x + attn_out
        # Feedforward network with residual
        mlp_out = self.mlp(self.ln2(x))
        x = x + mlp_out
        return x


class TinySelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # Key, query, value projections
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute self‑attention on input sequence.

        Args:
            x: Float tensor of shape (batch, seq_len, embed_dim).
        Returns:
            out: Float tensor of shape (batch, seq_len, embed_dim).
        """
        B, T, C = x.shape
        # Project queries, keys, values
        qkv = self.qkv(x)  # (B, T, 3C)
        q, k, v = qkv.split(C, dim=2)
        # Reshape for multi‑head: (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # Scaled dot‑product attention
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = attn_weights @ v  # (B, num_heads, T, head_dim)
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        # Final projection
        out = self.out(attn_output)
        return out
