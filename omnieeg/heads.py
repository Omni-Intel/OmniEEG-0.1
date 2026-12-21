"""Reference downstream readout heads for OmniEEG patch tokens."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Float32Linear(nn.Linear):
    """Linear layer that forces FP32 accumulation even under BF16/FP16 autocast.

    Recommended for high-dimensional ``PatchFlattenHead`` projections to avoid
    low-precision dot-product drift during mixed-precision training.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        device_type = "cuda" if input.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            return F.linear(
                input.float(),
                self.weight.float(),
                None if self.bias is None else self.bias.float(),
            )


class PatchFlattenHead(nn.Module):
    """Flatten all spatio-temporal patch tokens ``[B, C, H, D] -> [B, C*H*D]`` into an FP32 linear head."""

    def __init__(
        self,
        n_channels: int,
        n_patches: int,
        d_model: int,
        num_classes: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_patches = int(n_patches)
        self.d_model = int(d_model)
        self.in_features = self.n_channels * self.n_patches * self.d_model
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc = Float32Linear(self.in_features, int(num_classes))

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B, C, H, D], got {tuple(tokens.shape)}")
        expected = (self.n_channels, self.n_patches, self.d_model)
        if tuple(tokens.shape[1:]) != expected:
            raise ValueError(
                f"Expected tokens trailing shape (C, H, D)={expected}, got {tuple(tokens.shape[1:])}"
            )
        if token_mask is not None:
            tokens = tokens * token_mask.to(dtype=tokens.dtype).unsqueeze(-1)
        flat = tokens.reshape(tokens.shape[0], -1)
        return self.fc(self.drop(flat))


class AttentivePoolHead(nn.Module):
    """Multi-head attentive pooling readout over variable-channel, variable-length patch tokens.

    Works directly on ``tokens [B, C, H, D]`` and optional ``token_mask [B, C, H]`` without
    fixing channel count or window duration.
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        n_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads

        self.query = nn.Parameter(torch.empty(1, 1, self.d_model))
        nn.init.trunc_normal_(self.query, std=0.02)

        self.kv_norm = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.out_norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(self.d_model, int(num_classes))

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.ndim != 4:
            raise ValueError(f"Expected tokens [B, C, H, D], got {tuple(tokens.shape)}")
        b, c, h, d = tokens.shape
        seq = tokens.reshape(b, c * h, d).to(dtype=self.kv_norm.weight.dtype)
        kv_in = self.kv_norm(seq)

        q = self.q_proj(self.query.expand(b, -1, -1))
        q = q.view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(b, c * h, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn_mask = None
        valid_any = None
        if token_mask is not None:
            valid = token_mask.bool().reshape(b, c * h)
            valid_any = valid.any(dim=1)
            safe_valid = valid.clone()
            safe_valid[:, 0] |= ~valid_any
            attn_mask = safe_valid[:, None, None, :]

        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = pooled.transpose(1, 2).contiguous().view(b, d)
        pooled = self.out_proj(pooled)
        if valid_any is not None:
            pooled = pooled.masked_fill(~valid_any.unsqueeze(-1), 0.0)
        return self.fc(self.drop(self.out_norm(pooled)))
