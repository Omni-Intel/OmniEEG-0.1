"""Brain_Atlas shared source-space forward mapper.

Maps arbitrary 3D scalp electrode coordinates (in meters) onto the shared Brain_Atlas
MRI scalp frame and computes each electrode's relative sensitivity profile across the
166 Brain_Atlas regions using a frozen 4-shell head-model template.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, Tuple

import torch
from safetensors.torch import load_file


# Exact 166 ordered Brain_Atlas region IDs (1..170 excluding 35, 36, 81, 82).
BRAIN_ATLAS_IDS: Tuple[int, ...] = tuple(
    i for i in range(1, 171) if i not in (35, 36, 81, 82)
)


class BrainAtlasForward:
    """Zero-pickle runtime mapper: 3D electrode coordinates (m) -> (pos_mri [C, 3], atlas_prior [C, 166]).

    Kept as a lightweight non-``nn.Module`` CPU object so calling ``model.to("cuda")`` on
    ``OmniEEG`` does not copy the ~246 MB template onto GPU VRAM or pollute ``state_dict()``.
    """

    def __init__(
        self,
        weights_path: str | Path,
        meta_path: str | Path,
        *,
        neighbors: int = 8,
        sigma_m: float = 0.02,
        exact_tolerance_m: float = 2e-4,
        reference_mode: Literal["template_car", "layout_car"] = "template_car",
        device: str | torch.device = "cpu",
    ) -> None:
        if reference_mode not in ("template_car", "layout_car"):
            raise ValueError(f"Unsupported reference_mode: {reference_mode!r}")

        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.atlas_name: str = str(meta["atlas_name"])
        self.atlas_ids: Tuple[int, ...] = tuple(int(x) for x in meta["atlas_ids"])
        self.roi_names: Tuple[str, ...] = tuple(str(x) for x in meta["roi_names"])
        if self.atlas_ids != BRAIN_ATLAS_IDS:
            raise ValueError("Loaded Brain_Atlas metadata atlas_ids mismatch BRAIN_ATLAS_IDS")

        self.neighbors = int(neighbors)
        self.sigma_m = float(sigma_m)
        self.exact_tolerance_m = float(exact_tolerance_m)
        self.reference_mode = reference_mode
        self.device = torch.device(device)

        tensors = load_file(str(weights_path), device=str(self.device))
        self.template_xyz_mri = tensors["template_xyz_mri"].float()
        self.scalp_mesh_mri = tensors["scalp_mesh_mri"].float()
        self.scalp_center_mri = tensors["scalp_center_mri"].float()
        self.head_to_mri_trans = tensors["head_to_mri_trans"].float()
        self.gain_signed = tensors["gain_signed"].float()
        self.source_roi = tensors["source_roi"].int()
        self.roi_valid = tensors["roi_valid"].bool()

        s_count = int(self.source_roi.numel())
        r_count = len(self.atlas_ids)
        roi_mat = torch.zeros((r_count, s_count), dtype=torch.float32, device=self.device)
        for r_idx, aid in enumerate(self.atlas_ids):
            mask = self.source_roi == aid
            cnt = int(mask.sum().item())
            if cnt > 0:
                roi_mat[r_idx, mask] = 1.0 / float(cnt)
        self.roi_mean_matrix = roi_mat

        n_t, n_s, _ = self.gain_signed.shape
        self.gain_flat = self.gain_signed.reshape(n_t, n_s * 3)

    @property
    def n_rois(self) -> int:
        return len(self.atlas_ids)

    @torch.no_grad()
    def infer_coordinate_frame(self, pts_3d: torch.Tensor) -> Tuple[str, float, float]:
        """Infer ``'head_to_mri'`` vs ``'mri_direct'`` from a montage point set ``[N, 3]``."""
        dev = self.template_xyz_mri.device
        device_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            pts = pts_3d.to(device=dev, dtype=torch.float32)
            if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
                return "empty", 0.0, 0.0
            rot = self.head_to_mri_trans[:3, :3]
            shift = self.head_to_mri_trans[:3, 3]
            d_head = torch.cdist(pts @ rot.T + shift, self.scalp_mesh_mri).min(dim=-1).values
            d_mri = torch.cdist(pts, self.scalp_mesh_mri).min(dim=-1).values
            med_head = float(d_head.median().item())
            med_mri = float(d_mri.median().item())
            return ("head_to_mri" if med_head <= med_mri else "mri_direct"), med_head, med_mri

    @torch.no_grad()
    def align_layout_to_mri_scalp(
        self,
        pos_3d: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        coordinate_frame: Literal["auto", "head_to_mri", "mri_direct"] = "auto",
    ) -> Tuple[torch.Tensor, str, float, float]:
        """Align a ``[C, 3]`` electrode layout (meters) to the Brain_Atlas MRI scalp surface."""
        dev = self.template_xyz_mri.device
        device_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            pos = pos_3d.to(device=dev, dtype=torch.float32)
            if pos.ndim != 2 or pos.shape[1] != 3:
                raise ValueError(f"Expected [C, 3] layout positions, got {tuple(pos.shape)}")
            c = pos.shape[0]
            valid = (
                torch.ones(c, dtype=torch.bool, device=dev)
                if valid_mask is None
                else valid_mask.bool().to(dev)
            )
            if not valid.any():
                return torch.zeros_like(pos), "empty", 0.0, 0.0

            pts = pos[valid]
            if not torch.isfinite(pts).all():
                raise ValueError("Non-finite valid 3D coordinates passed to align_layout_to_mri_scalp")

            rot = self.head_to_mri_trans[:3, :3]
            shift = self.head_to_mri_trans[:3, 3]
            pts_as_head = pts @ rot.T + shift
            pts_as_mri = pts

            if coordinate_frame == "auto":
                frame_chosen, med_head, med_mri = self.infer_coordinate_frame(pts)
            elif coordinate_frame in ("head_to_mri", "mri_direct"):
                frame_chosen = coordinate_frame
                med_head = float(torch.cdist(pts_as_head, self.scalp_mesh_mri).min(dim=-1).values.median().item())
                med_mri = float(torch.cdist(pts_as_mri, self.scalp_mesh_mri).min(dim=-1).values.median().item())
            else:
                raise ValueError(f"Unknown coordinate_frame: {coordinate_frame!r}")

            chosen = pts_as_head if frame_chosen == "head_to_mri" else pts_as_mri

            d_tmpl = torch.cdist(chosen, self.template_xyz_mri).min(dim=-1).values
            need_proj = d_tmpl > 0.003
            if need_proj.any():
                center = self.scalp_center_mri[None, :]
                vecs_q = chosen[need_proj] - center
                norms_q = vecs_q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                dirs_q = vecs_q / norms_q

                vecs_s = self.scalp_mesh_mri - center
                radii_s = vecs_s.norm(dim=-1)
                dirs_s = vecs_s / radii_s.unsqueeze(-1).clamp_min(1e-6)

                cos_sim = dirs_q @ dirs_s.T
                top_cos, top_idx = cos_sim.topk(min(8, len(radii_s)), dim=-1, largest=True)
                ang_w = ((top_cos - 1.0) / (0.15**2)).softmax(dim=-1)
                local_r = (ang_w * radii_s[top_idx]).sum(dim=-1, keepdim=True)
                chosen = chosen.clone()
                chosen[need_proj] = center + dirs_q * local_r

            out_pos = torch.zeros_like(pos)
            out_pos[valid] = chosen
            return out_pos, frame_chosen, med_head, med_mri

    @torch.no_grad()
    def map_layout(
        self,
        pos_3d: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        coordinate_frame: Literal["auto", "head_to_mri", "mri_direct"] = "auto",
    ) -> Tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Compute ``(pos_mri [C, 3], atlas_prior [C, 166], info)`` in strict FP32/FP64."""
        c = pos_3d.shape[0]
        dev = self.template_xyz_mri.device
        device_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            valid = (
                torch.ones(c, dtype=torch.bool, device=dev)
                if valid_mask is None
                else valid_mask.bool().to(dev)
            )
            pos_mri, frame_chosen, med_head, med_mri = self.align_layout_to_mri_scalp(
                pos_3d, valid, coordinate_frame=coordinate_frame
            )

            atlas_prior = torch.zeros((c, len(self.atlas_ids)), dtype=torch.float32, device=dev)
            if not valid.any():
                return pos_mri, atlas_prior, {
                    "frame": frame_chosen,
                    "med_head_m": med_head,
                    "med_mri_m": med_mri,
                }

            query = pos_mri[valid]
            dist = (query[:, None, :] - self.template_xyz_mri[None, :, :]).square().sum(dim=-1).sqrt()
            near_d, near_idx = dist.topk(self.neighbors, largest=False, dim=-1)
            local_w = (-near_d.square() / (2.0 * (self.sigma_m**2))).softmax(dim=-1)
            exact = near_d[:, 0] <= self.exact_tolerance_m
            if exact.any():
                local_w = local_w.clone()
                local_w[exact] = 0.0
                local_w[exact, 0] = 1.0

            weights = query.new_zeros((query.shape[0], self.template_xyz_mri.shape[0]))
            weights.scatter_(1, near_idx, local_w)
            n_src = self.gain_signed.shape[1]
            g_query = (weights.double() @ self.gain_flat.double()).reshape(query.shape[0], n_src, 3)

            if self.reference_mode == "layout_car" and g_query.shape[0] >= 2:
                g_query = g_query - g_query.mean(dim=0, keepdim=True)

            energy = g_query.square().sum(dim=-1).float()
            mean_energy_roi = energy @ self.roi_mean_matrix.T
            sens = torch.sqrt(mean_energy_roi.clamp_min(0.0))
            sens = sens.masked_fill(~self.roi_valid[None, :], 0.0)
            prior_v = sens / sens.amax(dim=-1, keepdim=True).clamp_min(1e-8)
            atlas_prior[valid] = prior_v

            info: dict[str, Any] = {
                "frame": frame_chosen,
                "med_head_m": med_head,
                "med_mri_m": med_mri,
                "exact_hits": int(exact.sum().item()),
                "nearest_template_median_mm": float(near_d[:, 0].median().item() * 1000.0),
            }
            return pos_mri, atlas_prior, info
