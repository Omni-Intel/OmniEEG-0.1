"""OmniEEG encoder architecture, preprocessing, and HuggingFace loading utilities."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .brain_atlas import BrainAtlasForward
from .config import (
    BRAIN_ATLAS_META_FILENAME,
    BRAIN_ATLAS_WEIGHTS_FILENAME,
    CONFIG_FILENAME,
    DEFAULT_REPO_ID,
    WEIGHTS_FILENAME,
    HubSource,
    OmniEEGConfig,
    download_hub_file,
)
from .montage import resolve_channel_positions


def time_encoding(
    n_patches: int,
    dim: int,
    device: torch.device,
    patch_seconds: float = 0.5,
) -> torch.Tensor:
    """Sinusoidal physical-time encoding ``[H, D]`` in FP32 for arbitrary sequence length ``H``."""
    device_type = "cuda" if device.type == "cuda" else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        times = torch.arange(n_patches, device=device, dtype=torch.float32) * float(patch_seconds)
        freq = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        angles = times[:, None] * freq[None, :]
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)


def normalize_eeg(
    eeg: torch.Tensor,
    *,
    valid_lengths: Optional[torch.Tensor] = None,
    patch_size: int = 100,
    clamp: float = 15.0,
    flat_std_rel_threshold: float = 1e-4,
    flat_std_abs_floor: float = 1e-15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-window, per-channel FP64 anchor-centered z-score normalization and patching.

    Matches OmniEEG-0.1 pretraining preprocessing (scale-invariant across Volts and µV):
    - Computes mean and standard deviation in IEEE float64 over valid non-padded samples.
    - Clamps normalized values to ``[-clamp, clamp]`` (default ``[-15, 15]``).
    - Flags flat/dead channels via a scale-invariant relative threshold
      (``max(flat_std_rel_threshold * median_live_std, flat_std_abs_floor)``) and zeros them out.
    - Truncates trailing samples that do not fill a complete patch when ``T >= patch_size``;
      zero-pads clips shorter than one patch (``0 < T < patch_size``) to a single patch.

    Args:
        eeg: Input EEG tensor of shape ``[B, C, T]`` sampled at 200 Hz.
        valid_lengths: Optional ``[B]`` tensor of valid sample counts per item.
        patch_size: Samples per patch (default ``100`` = 0.5 s at 200 Hz).
        clamp: Symmetric clipping bound after z-scoring.
        flat_std_rel_threshold: Relative threshold against per-window median channel std.
        flat_std_abs_floor: Absolute floor below which channels are always treated as flat.

    Returns:
        Tuple of:
        - ``token_inputs``: ``[B, C * H, patch_size]`` FP32 tensor.
        - ``channel_valid``: ``[B, C]`` boolean mask (False for flat/dead channels).
        - ``time_valid``: ``[B, H]`` boolean mask (False for padded time patches).
        - ``token_valid``: ``[B, C * H]`` boolean mask.
    """
    if eeg.ndim != 3:
        raise ValueError(f"Expected eeg of shape [B, C, T], got {tuple(eeg.shape)}")
    batch_size, n_channels, t_len = eeg.shape
    if n_channels <= 0 or t_len <= 0:
        raise ValueError(f"EEG channels and time length must be positive, got {tuple(eeg.shape)}")

    n_patches = max(1, t_len // patch_size)
    usable_points = n_patches * patch_size
    device_type = "cuda" if eeg.device.type == "cuda" else "cpu"

    with torch.amp.autocast(device_type=device_type, enabled=False):
        x64 = eeg[:, :, :usable_points].double()

        if valid_lengths is None:
            lengths = torch.full((batch_size,), x64.shape[-1], device=eeg.device, dtype=torch.long)
        else:
            if valid_lengths.ndim != 1 or valid_lengths.shape[0] != batch_size:
                raise ValueError(
                    f"Expected valid_lengths of shape ({batch_size},), got {tuple(valid_lengths.shape)}"
                )
            lengths = valid_lengths.to(device=eeg.device, dtype=torch.long).clamp(0, x64.shape[-1])

        count = torch.where(lengths > 0, (lengths // patch_size).clamp_min(1), torch.zeros_like(lengths))
        used = torch.minimum(lengths, count * patch_size)
        time_valid = torch.arange(n_patches, device=eeg.device)[None, :] < count[:, None]
        live = torch.arange(x64.shape[-1], device=eeg.device)[None, None, :] < used[:, None, None]

        # Ignore non-finite values in padded tail; invalidate individual channels with non-finite live samples.
        finite_ch = (torch.isfinite(x64) | (~live)).all(dim=-1)
        x64_safe = torch.where(live & finite_ch.unsqueeze(-1), x64, torch.zeros_like(x64))
        delta = (x64_safe - x64_safe[:, :, :1]).masked_fill(~live, 0.0)
        denom = used.clamp_min(1).double()[:, None, None]
        centered = (delta - delta.sum(dim=-1, keepdim=True) / denom).masked_fill(~live, 0.0)
        std = (centered.square().sum(dim=-1, keepdim=True) / denom).sqrt()

        # Scale-invariant dead-channel detection (matches pretraining _normalize_window_fp64)
        abs_floor = float(flat_std_abs_floor)
        std_flat = torch.where(finite_ch, std.squeeze(-1), torch.zeros_like(std.squeeze(-1)))
        live_pos = std_flat > abs_floor
        pos_sorted = torch.where(
            live_pos, std_flat, torch.full_like(std_flat, float("inf"))
        ).sort(dim=-1).values
        cnt = live_pos.sum(dim=-1, keepdim=True)
        idx_lo = ((cnt - 1) // 2).clamp(min=0)
        idx_hi = (cnt // 2).clamp(min=0)
        med_raw = 0.5 * (pos_sorted.gather(-1, idx_lo) + pos_sorted.gather(-1, idx_hi))
        med_live = torch.where(cnt > 0, med_raw, torch.zeros_like(med_raw))
        rel_thresh = torch.clamp(float(flat_std_rel_threshold) * med_live, min=abs_floor)
        flat_ch = (~finite_ch) | (std_flat < rel_thresh) | (med_live <= abs_floor) | (used[:, None] <= 0)

        safe_std = torch.where(flat_ch.unsqueeze(-1), torch.ones_like(std), std)
        x_norm = (centered / safe_std).clamp(-clamp, clamp).float()
        x_norm = x_norm.masked_fill(flat_ch.unsqueeze(-1), 0.0)
        x_norm = x_norm.masked_fill(~live, 0.0)

        if t_len < patch_size:
            x_norm = F.pad(x_norm, (0, patch_size - t_len))

        token_inputs = x_norm.view(batch_size, n_channels, n_patches, patch_size).reshape(
            batch_size, n_channels * n_patches, patch_size
        )
        channel_valid = ~flat_ch
        token_valid = (channel_valid[:, :, None] & time_valid[:, None, :]).reshape(
            batch_size, n_channels * n_patches
        )
        return token_inputs, channel_valid, time_valid, token_valid


def _patchify_without_normalize(
    eeg: torch.Tensor,
    *,
    valid_lengths: Optional[torch.Tensor] = None,
    patch_size: int = 100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if eeg.ndim != 3:
        raise ValueError(f"Expected eeg of shape [B, C, T], got {tuple(eeg.shape)}")
    batch_size, n_channels, t_len = eeg.shape
    if n_channels <= 0 or t_len <= 0:
        raise ValueError(f"EEG channels and time length must be positive, got {tuple(eeg.shape)}")

    n_patches = max(1, t_len // patch_size)
    usable_points = n_patches * patch_size
    x_u = eeg[:, :, :usable_points].float()

    if valid_lengths is None:
        lengths = torch.full((batch_size,), x_u.shape[-1], device=eeg.device, dtype=torch.long)
    else:
        if valid_lengths.ndim != 1 or valid_lengths.shape[0] != batch_size:
            raise ValueError(
                f"Expected valid_lengths of shape ({batch_size},), got {tuple(valid_lengths.shape)}"
            )
        lengths = valid_lengths.to(device=eeg.device, dtype=torch.long).clamp(0, x_u.shape[-1])

    count = torch.where(lengths > 0, (lengths // patch_size).clamp_min(1), torch.zeros_like(lengths))
    used = torch.minimum(lengths, count * patch_size)
    time_valid = torch.arange(n_patches, device=eeg.device)[None, :] < count[:, None]
    live = torch.arange(x_u.shape[-1], device=eeg.device)[None, None, :] < used[:, None, None]

    finite_ch = (torch.isfinite(x_u) | (~live)).all(dim=-1)
    channel_valid = finite_ch & (used[:, None] > 0)
    x_u = torch.where(live & channel_valid.unsqueeze(-1), x_u, torch.zeros_like(x_u))
    if t_len < patch_size:
        x_u = F.pad(x_u, (0, patch_size - t_len))

    token_inputs = x_u.view(batch_size, n_channels, n_patches, patch_size).reshape(
        batch_size, n_channels * n_patches, patch_size
    )
    token_valid = (channel_valid[:, :, None] & time_valid[:, None, :]).reshape(
        batch_size, n_channels * n_patches
    )
    return token_inputs, channel_valid, time_valid, token_valid


class PatchTokenizer(nn.Module):
    """Project each temporal EEG patch to ``d_model``."""

    def __init__(self, input_dim: int = 100, d_model: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.proj[0].weight.dtype
        return self.proj(x.to(dtype=w_dtype))


class BrainAtlasSpatialEncoder(nn.Module):
    """Fuse 3D scalp geometry and Brain_Atlas region sensitivity into electrode embeddings."""

    def __init__(
        self,
        d_model: int = 1024,
        n_rois: int = 166,
        mode: str = "fusion",
        noise_ratio: float = 0.0025,
        fusion_residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in ("fusion", "atlas_only"):
            raise ValueError(f"Unsupported spatial encoder mode: {mode!r}")
        self.d_model = int(d_model)
        self.n_rois = int(n_rois)
        self.mode = mode
        self.noise_ratio = float(noise_ratio)
        self.fusion_residual_scale = float(fusion_residual_scale)

        self.sensitivity_embedding = nn.Linear(self.n_rois, self.d_model, bias=False)

        if self.mode == "fusion":
            self.coordinate = nn.Sequential(
                nn.Linear(3, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.norm_geom = nn.LayerNorm(self.d_model)
            self.norm_atlas = nn.LayerNorm(self.d_model)
            self.fusion_net = nn.Sequential(
                nn.Linear(2 * self.d_model + 3, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
        else:
            self.norm_atlas = nn.LayerNorm(self.d_model)
            self.fusion_net = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
        nn.init.zeros_(self.fusion_net[-1].weight)
        nn.init.zeros_(self.fusion_net[-1].bias)

    def forward(
        self,
        pos_mri: torch.Tensor,
        atlas_prior: torch.Tensor,
        channel_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode ``pos_mri [B, C, 3]`` + ``atlas_prior [B, C, 166]`` -> ``[B, C, d_model]``."""
        if atlas_prior.ndim != 3 or atlas_prior.shape[-1] != self.n_rois:
            raise ValueError(
                f"Expected atlas_prior [B, C, {self.n_rois}], got {tuple(atlas_prior.shape)}"
            )
        b, c, _ = atlas_prior.shape
        if pos_mri.shape != (b, c, 3):
            raise ValueError(f"Expected pos_mri {(b, c, 3)}, got {tuple(pos_mri.shape)}")

        if channel_valid_mask is None:
            ch_valid = torch.ones((b, c), dtype=torch.bool, device=atlas_prior.device)
        else:
            ch_valid = channel_valid_mask.bool().to(device=atlas_prior.device)

        valid_3d = ch_valid.unsqueeze(-1)
        prior = atlas_prior.float().masked_fill(~valid_3d, 0.0)
        prior_max = prior.amax(dim=-1, keepdim=True)
        has_prior = ch_valid & (prior_max.squeeze(-1) > 0.0)
        prior = (prior / prior_max.clamp_min(1e-8)).masked_fill(~has_prior.unsqueeze(-1), 0.0)

        w_dtype = self.sensitivity_embedding.weight.dtype
        atlas = self.sensitivity_embedding(prior.to(dtype=w_dtype)).masked_fill(
            ~has_prior.unsqueeze(-1), 0.0
        )

        if self.mode == "atlas_only":
            corr = self.fusion_net(self.norm_atlas(atlas))
            return (atlas + self.fusion_residual_scale * corr).masked_fill(~valid_3d, 0.0)

        xyz = pos_mri.float().masked_fill(~valid_3d, 0.0)
        if self.training and self.noise_ratio > 0.0:
            xyz = (xyz + torch.randn_like(xyz) * self.noise_ratio).masked_fill(~valid_3d, 0.0)
        geom = self.coordinate((xyz / 0.1).to(dtype=w_dtype)).masked_fill(~valid_3d, 0.0)

        base = geom + atlas
        ng = self.norm_geom(geom)
        na = self.norm_atlas(atlas)
        roi_cov = (prior > 0.0).float().mean(dim=-1)
        flags = (
            torch.stack((ch_valid.float(), has_prior.float(), roi_cov), dim=-1)
            .masked_fill(~valid_3d, 0.0)
            .to(dtype=ng.dtype)
        )
        correction = self.fusion_net(torch.cat((ng, na, flags), dim=-1))
        return (base + self.fusion_residual_scale * correction.to(dtype=base.dtype)).masked_fill(
            ~valid_3d, 0.0
        )


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch native scaled dot-product attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout_p = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

        hidden_dim = int(d_model * mlp_ratio)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        batch_size, seq_len, d_model = h.shape
        qkv = self.qkv(h).view(batch_size, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        drop_p = self.attn_dropout_p if self.training else 0.0
        eff_mask = attn_mask
        if eff_mask is not None and eff_mask.dtype != torch.bool and eff_mask.dtype != q.dtype:
            eff_mask = eff_mask.to(dtype=q.dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=eff_mask, dropout_p=drop_p)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.mlp(self.norm2(x))
        return x


class EEGTransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder supporting arbitrary layer extraction and key-padding masks."""

    def __init__(
        self,
        d_model: int = 1024,
        n_heads: int = 16,
        depth: int = 22,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.depth = int(depth)
        self.d_model = int(d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        last_idx = (self.depth - 1) if layer_idx is None else int(layer_idx)
        if not (0 <= last_idx < self.depth):
            raise ValueError(f"Invalid layer_idx={last_idx}; expected [0, {self.depth - 1}]")

        eff_mask = attn_mask
        valid_2d: Optional[torch.Tensor] = None
        if attn_mask is not None and attn_mask.dtype == torch.bool and attn_mask.ndim == 4:
            valid_2d = attn_mask[:, 0, 0, :].to(device=x.device, dtype=torch.bool)
            safe_valid = valid_2d.clone()
            safe_valid[:, 0] |= ~valid_2d.any(dim=1)
            eff_mask = safe_valid[:, None, None, :]

        for idx, block in enumerate(self.blocks):
            x = block(x, attn_mask=eff_mask)
            if idx == last_idx:
                if idx == self.depth - 1:
                    x = self.norm(x)
                break

        if valid_2d is not None:
            x = x.masked_fill(~valid_2d.unsqueeze(-1), 0.0)
        return x


class OmniEEG(nn.Module):
    """OmniEEG encoder backbone with Brain_Atlas shared source-space spatial encoding.

    Example::

        model = OmniEEG.from_pretrained("omni-intel/OmniEEG-0.1").eval().cuda()
        eeg = torch.randn(2, 19, 800, device="cuda")  # 4 s @ 200 Hz
        channels = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
                    "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
        with torch.inference_mode():
            tokens = model(eeg, channel_names=channels)  # [2, 19, 8, 1024]
    """

    _MAX_LAYOUT_CACHE = 256

    def __init__(
        self,
        config: Optional[OmniEEGConfig] = None,
        brain_atlas: Optional[BrainAtlasForward] = None,
    ) -> None:
        super().__init__()
        self.config = OmniEEGConfig() if config is None else config
        cfg = self.config

        self.tokenizer = PatchTokenizer(
            input_dim=cfg.patch_size,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
        )
        self.spatial_encoder = BrainAtlasSpatialEncoder(
            d_model=cfg.d_model,
            n_rois=cfg.n_rois,
            mode=cfg.spatial_encoder_mode,
            noise_ratio=cfg.noise_ratio,
            fusion_residual_scale=cfg.fusion_residual_scale,
        )
        self.pos_ln = nn.LayerNorm(cfg.d_model)
        self.encoder = EEGTransformerEncoder(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            depth=cfg.depth,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )

        # Stored outside nn.Module parameter/buffer registries so `model.to("cuda")`
        # keeps the Brain_Atlas template on CPU and `state_dict()` stays strictly encoder-only.
        self._brain_atlas: Optional[BrainAtlasForward] = brain_atlas
        self._layout_cache: OrderedDict[tuple[tuple[str, ...], str, str], tuple[torch.Tensor, torch.Tensor]] = (
            OrderedDict()
        )

    @property
    def brain_atlas(self) -> Optional[BrainAtlasForward]:
        return self._brain_atlas

    def set_brain_atlas(self, brain_atlas: BrainAtlasForward) -> None:
        self._brain_atlas = brain_atlas
        self._layout_cache.clear()

    def clear_layout_cache(self) -> None:
        self._layout_cache.clear()

    @staticmethod
    def build_key_padding_attn_mask(valid_token_mask: torch.Tensor) -> Optional[torch.Tensor]:
        """Build ``[B, 1, 1, S]`` boolean attention mask, or ``None`` when all tokens are valid."""
        valid = valid_token_mask.bool()
        if valid.all():
            return None
        return valid[:, None, None, :]

    def encode_layout(
        self,
        *,
        channel_names: Optional[Sequence[str]] = None,
        coords_3d: Optional[torch.Tensor] = None,
        montage: str = "standard_1005",
        coordinate_frame: Literal["auto", "head_to_mri", "mri_direct"] = "auto",
        channel_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project electrode names or 3D coordinates (m) into ``(pos_mri, atlas_prior)`` on CPU.

        Returns ``([C, 3], [C, n_rois])`` for a shared layout or ``([B, C, 3], [B, C, n_rois])``
        when batched 3D coordinates are provided.
        """
        if self._brain_atlas is None:
            raise RuntimeError(
                "Brain_Atlas forward mapper is not loaded. Load the model with "
                "`load_brain_atlas=True` (default), call `model.set_brain_atlas(...)`, "
                "or pass precomputed `pos_mri` and `atlas_prior` tensors directly."
            )
        if (channel_names is None) == (coords_3d is None):
            raise ValueError("Provide exactly one of `channel_names` or `coords_3d`.")

        if channel_names is not None:
            eff_frame: Literal["auto", "head_to_mri", "mri_direct"] = (
                "head_to_mri" if coordinate_frame == "auto" else coordinate_frame
            )
            key = (tuple(str(c) for c in channel_names), str(montage), eff_frame)
            cached = self._layout_cache.get(key)
            if cached is not None:
                self._layout_cache.move_to_end(key)
                return cached[0].clone(), cached[1].clone()
            coords = resolve_channel_positions(channel_names, montage=montage, strict=True)
            pos_mri, atlas_prior, _ = self._brain_atlas.map_layout(coords, coordinate_frame=eff_frame)
            pos_mri = pos_mri.float().contiguous()
            atlas_prior = atlas_prior.float().contiguous()
            self._layout_cache[key] = (pos_mri, atlas_prior)
            if len(self._layout_cache) > self._MAX_LAYOUT_CACHE:
                self._layout_cache.popitem(last=False)
            return pos_mri.clone(), atlas_prior.clone()

        assert coords_3d is not None
        if coords_3d.ndim == 2:
            valid_1d = (
                channel_valid_mask.bool().any(dim=0)
                if (channel_valid_mask is not None and channel_valid_mask.ndim == 2)
                else channel_valid_mask
            )
            pos_mri, atlas_prior, _ = self._brain_atlas.map_layout(
                coords_3d,
                valid_mask=valid_1d,
                coordinate_frame=coordinate_frame,
            )
            return pos_mri.float().contiguous(), atlas_prior.float().contiguous()
        if coords_3d.ndim == 3:
            b_size, n_ch = coords_3d.shape[0], coords_3d.shape[1]
            if channel_valid_mask is not None:
                if channel_valid_mask.ndim == 1:
                    if channel_valid_mask.shape[0] != n_ch:
                        raise ValueError(
                            f"Expected channel_valid_mask of length {n_ch}, got {channel_valid_mask.shape[0]}"
                        )
                elif channel_valid_mask.ndim == 2:
                    if channel_valid_mask.shape != (b_size, n_ch):
                        raise ValueError(
                            f"Expected channel_valid_mask of shape {(b_size, n_ch)}, "
                            f"got {tuple(channel_valid_mask.shape)}"
                        )
                else:
                    raise ValueError(
                        f"Expected 1D or 2D channel_valid_mask, got shape {tuple(channel_valid_mask.shape)}"
                    )
            pos_list = []
            prior_list = []
            for b in range(b_size):
                if channel_valid_mask is None:
                    vm = None
                elif channel_valid_mask.ndim == 1:
                    vm = channel_valid_mask
                else:
                    vm = channel_valid_mask[b]
                pm, ap, _ = self._brain_atlas.map_layout(
                    coords_3d[b],
                    valid_mask=vm,
                    coordinate_frame=coordinate_frame,
                )
                pos_list.append(pm.float())
                prior_list.append(ap.float())
            return torch.stack(pos_list, dim=0).contiguous(), torch.stack(prior_list, dim=0).contiguous()
        raise ValueError(f"Expected coords_3d of shape [C, 3] or [B, C, 3], got {tuple(coords_3d.shape)}")

    def compute_pos_embed(
        self,
        pos_mri: torch.Tensor,
        atlas_prior: torch.Tensor,
        n_patches: int,
        channel_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute spatio-temporal positional embeddings ``[B, C * H, D]``."""
        batch_size, n_channels, _ = pos_mri.shape
        space = self.spatial_encoder(
            pos_mri=pos_mri,
            atlas_prior=atlas_prior,
            channel_valid_mask=channel_valid_mask,
        )
        t_pe = time_encoding(
            n_patches=n_patches,
            dim=self.config.d_model,
            device=space.device,
            patch_seconds=self.config.patch_seconds,
        ).to(dtype=space.dtype)
        pos_grid = (space[:, :, None, :] + t_pe[None, None, :, :]).reshape(
            batch_size, n_channels * n_patches, self.config.d_model
        )
        return self.pos_ln(pos_grid)

    def forward_tokens(
        self,
        token_inputs: torch.Tensor,
        pos_mri: torch.Tensor,
        atlas_prior: torch.Tensor,
        n_patches: int,
        *,
        attn_mask: Optional[torch.Tensor] = None,
        channel_valid_mask: Optional[torch.Tensor] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Low-level forward over already-patchified ``token_inputs [B, C * H, patch_size]``."""
        batch_size, n_channels, _ = pos_mri.shape
        expected_shape = (batch_size, n_channels * n_patches, self.config.patch_size)
        if token_inputs.shape != expected_shape:
            raise ValueError(f"Expected token_inputs {expected_shape}, got {tuple(token_inputs.shape)}")

        tok = self.tokenizer(token_inputs)
        pos_embed = self.compute_pos_embed(
            pos_mri=pos_mri,
            atlas_prior=atlas_prior,
            n_patches=n_patches,
            channel_valid_mask=channel_valid_mask,
        ).to(dtype=tok.dtype)
        target_layer = self.config.default_layer_idx if layer_idx is None else int(layer_idx)
        return self.encoder(tok + pos_embed, attn_mask=attn_mask, layer_idx=target_layer)

    def forward(
        self,
        eeg: torch.Tensor,
        *,
        channel_names: Optional[Sequence[str]] = None,
        coords_3d: Optional[torch.Tensor] = None,
        pos_mri: Optional[torch.Tensor] = None,
        atlas_prior: Optional[torch.Tensor] = None,
        valid_lengths: Optional[torch.Tensor] = None,
        channel_valid_mask: Optional[torch.Tensor] = None,
        montage: str = "standard_1005",
        coordinate_frame: Literal["auto", "head_to_mri", "mri_direct"] = "auto",
        normalize: bool = True,
        layer_idx: Optional[int] = None,
        return_mask: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Encode raw or pre-normalized 200 Hz EEG ``[B, C, T]`` into patch tokens ``[B, C, H, D]``.

        Provide electrode spatial information via one of:
        1. ``channel_names`` (e.g. ``["Fp1", "Fp2", "C3", "Cz", "C4"]``),
        2. ``coords_3d`` (``[C, 3]`` or ``[B, C, 3]`` in meters), or
        3. precomputed ``pos_mri`` and ``atlas_prior`` tensors.
        """
        if eeg.ndim != 3:
            raise ValueError(f"Expected eeg of shape [B, C, T], got {tuple(eeg.shape)}")
        batch_size, n_channels, _ = eeg.shape

        if normalize:
            token_inputs, ch_valid, time_valid, _ = normalize_eeg(
                eeg,
                valid_lengths=valid_lengths,
                patch_size=self.config.patch_size,
                clamp=self.config.clamp_std,
            )
        else:
            token_inputs, ch_valid, time_valid, _ = _patchify_without_normalize(
                eeg,
                valid_lengths=valid_lengths,
                patch_size=self.config.patch_size,
            )

        n_patches = time_valid.shape[1]

        if channel_valid_mask is not None:
            user_ch_valid = channel_valid_mask.bool().to(device=eeg.device)
            if user_ch_valid.ndim == 1:
                if user_ch_valid.shape[0] != n_channels:
                    raise ValueError(
                        f"Expected channel_valid_mask of length {n_channels}, got {user_ch_valid.shape[0]}"
                    )
                user_ch_valid = user_ch_valid.unsqueeze(0).expand(batch_size, -1)
            elif user_ch_valid.shape != (batch_size, n_channels):
                raise ValueError(
                    f"Expected channel_valid_mask of shape {(batch_size, n_channels)}, "
                    f"got {tuple(user_ch_valid.shape)}"
                )
            ch_valid = ch_valid & user_ch_valid

        token_valid_3d = ch_valid[:, :, None] & time_valid[:, None, :]
        token_valid = token_valid_3d.reshape(batch_size, n_channels * n_patches)

        has_precomputed = (pos_mri is not None) or (atlas_prior is not None)
        if has_precomputed:
            if pos_mri is None or atlas_prior is None:
                raise ValueError("Pass both `pos_mri` and `atlas_prior` when using precomputed spatial priors.")
            if channel_names is not None or coords_3d is not None:
                raise ValueError("Do not mix `pos_mri`/`atlas_prior` with `channel_names`/`coords_3d`.")
            pm, ap = pos_mri, atlas_prior
        else:
            pm, ap = self.encode_layout(
                channel_names=channel_names,
                coords_3d=coords_3d,
                montage=montage,
                coordinate_frame=coordinate_frame,
                channel_valid_mask=ch_valid if coords_3d is not None else None,
            )

        if pm.ndim == 2:
            if pm.shape != (n_channels, 3):
                raise ValueError(f"Expected pos_mri {(n_channels, 3)}, got {tuple(pm.shape)}")
            pm = pm.unsqueeze(0).expand(batch_size, -1, -1)
        elif pm.shape != (batch_size, n_channels, 3):
            raise ValueError(f"Expected pos_mri {(batch_size, n_channels, 3)}, got {tuple(pm.shape)}")

        if ap.ndim == 2:
            if ap.shape != (n_channels, self.config.n_rois):
                raise ValueError(f"Expected atlas_prior {(n_channels, self.config.n_rois)}, got {tuple(ap.shape)}")
            ap = ap.unsqueeze(0).expand(batch_size, -1, -1)
        elif ap.shape != (batch_size, n_channels, self.config.n_rois):
            raise ValueError(
                f"Expected atlas_prior {(batch_size, n_channels, self.config.n_rois)}, got {tuple(ap.shape)}"
            )

        pm = pm.to(device=eeg.device, dtype=torch.float32)
        ap = ap.to(device=eeg.device, dtype=torch.float32)
        pos_clean = torch.where(ch_valid.unsqueeze(-1), pm, torch.zeros_like(pm))
        prior_clean = torch.where(ch_valid.unsqueeze(-1), ap, torch.zeros_like(ap))
        attn_mask = self.build_key_padding_attn_mask(token_valid)

        emb = self.forward_tokens(
            token_inputs=token_inputs,
            pos_mri=pos_clean,
            atlas_prior=prior_clean,
            n_patches=n_patches,
            attn_mask=attn_mask,
            channel_valid_mask=ch_valid,
            layer_idx=layer_idx,
        )
        emb = emb * token_valid.to(dtype=emb.dtype).unsqueeze(-1)
        tokens = emb.view(batch_size, n_channels, n_patches, self.config.d_model)
        if return_mask:
            return tokens, token_valid_3d
        return tokens

    def extract_features(
        self,
        eeg: torch.Tensor,
        *,
        channel_names: Optional[Sequence[str]] = None,
        coords_3d: Optional[torch.Tensor] = None,
        pos_mri: Optional[torch.Tensor] = None,
        atlas_prior: Optional[torch.Tensor] = None,
        valid_lengths: Optional[torch.Tensor] = None,
        channel_valid_mask: Optional[torch.Tensor] = None,
        montage: str = "standard_1005",
        coordinate_frame: Literal["auto", "head_to_mri", "mri_direct"] = "auto",
        normalize: bool = True,
        layer_idx: Optional[int] = None,
        pool: Literal["mean", "none"] = "mean",
    ) -> torch.Tensor:
        """Convenience wrapper returning mean-pooled embeddings ``[B, D]`` or raw tokens ``[B, C, H, D]``."""
        if pool not in ("mean", "none"):
            raise ValueError(f"Unsupported pool={pool!r}; expected 'mean' or 'none'")
        tokens, mask = self.forward(
            eeg,
            channel_names=channel_names,
            coords_3d=coords_3d,
            pos_mri=pos_mri,
            atlas_prior=atlas_prior,
            valid_lengths=valid_lengths,
            channel_valid_mask=channel_valid_mask,
            montage=montage,
            coordinate_frame=coordinate_frame,
            normalize=normalize,
            layer_idx=layer_idx,
            return_mask=True,
        )
        if pool == "none":
            return tokens
        mask_f = mask.to(dtype=tokens.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=(1, 2)).clamp_min(1.0)
        return (tokens * mask_f).sum(dim=(1, 2)) / denom

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        source: HubSource = "huggingface",
        revision: Optional[str] = None,
        token: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
        local_files_only: bool = False,
        device: Optional[str | torch.device] = None,
        load_brain_atlas: bool = True,
    ) -> "OmniEEG":
        """Load OmniEEG encoder weights (and Brain_Atlas forward template) from local disk, HuggingFace Hub, or ModelScope."""
        local_dir = Path(pretrained_model_name_or_path)
        if local_dir.is_dir():
            config_path = local_dir / CONFIG_FILENAME
            weights_path = local_dir / WEIGHTS_FILENAME
            atlas_weights_path = local_dir / BRAIN_ATLAS_WEIGHTS_FILENAME
            atlas_meta_path = local_dir / BRAIN_ATLAS_META_FILENAME
            for req in (config_path, weights_path):
                if not req.is_file():
                    raise FileNotFoundError(f"Missing required checkpoint file: {req}")
            if load_brain_atlas:
                for req in (atlas_weights_path, atlas_meta_path):
                    if not req.is_file():
                        raise FileNotFoundError(f"Missing required Brain_Atlas file: {req}")
        else:
            repo_id = str(pretrained_model_name_or_path)
            dl_kwargs = dict(
                source=source,
                revision=revision,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
            config_path = download_hub_file(repo_id, CONFIG_FILENAME, **dl_kwargs)
            weights_path = download_hub_file(repo_id, WEIGHTS_FILENAME, **dl_kwargs)
            if load_brain_atlas:
                atlas_weights_path = download_hub_file(repo_id, BRAIN_ATLAS_WEIGHTS_FILENAME, **dl_kwargs)
                atlas_meta_path = download_hub_file(repo_id, BRAIN_ATLAS_META_FILENAME, **dl_kwargs)

        config = OmniEEGConfig.from_json(config_path)
        brain_atlas = (
            BrainAtlasForward(atlas_weights_path, atlas_meta_path, device="cpu")
            if load_brain_atlas
            else None
        )
        model = cls(config=config, brain_atlas=brain_atlas)
        state_dict = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state_dict, strict=True)
        if device is not None:
            model = model.to(device)
        return model
