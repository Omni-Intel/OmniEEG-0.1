"""OmniEEG configuration dataclass and JSON serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
import inspect
from pathlib import Path
from typing import Any, Literal, Mapping


DEFAULT_REPO_ID = "omni-intel/OmniEEG-0.1"
CONFIG_FILENAME = "config.json"
WEIGHTS_FILENAME = "model.safetensors"
BRAIN_ATLAS_WEIGHTS_FILENAME = "brain_atlas_forward.safetensors"
BRAIN_ATLAS_META_FILENAME = "brain_atlas_meta.json"
HubSource = Literal["huggingface", "modelscope"]


def download_hub_file(
    repo_id: str,
    filename: str,
    *,
    source: HubSource = "huggingface",
    revision: str | None = None,
    token: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download a single artifact file from Hugging Face Hub or ModelScope."""
    if source == "huggingface":
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
        )
        return Path(downloaded)

    if source == "modelscope":
        try:
            from modelscope.hub.file_download import model_file_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading from ModelScope requires optional dependency `modelscope`. "
                'Install it via `pip install modelscope` or `pip install "omnieeg[modelscope]"`.'
            ) from exc

        sig = inspect.signature(model_file_download)
        kwargs: dict[str, Any] = {
            "model_id": repo_id,
            "file_path": filename,
        }
        if revision is not None and "revision" in sig.parameters:
            kwargs["revision"] = revision
        if cache_dir is not None and "cache_dir" in sig.parameters:
            kwargs["cache_dir"] = str(cache_dir)
        if local_files_only and "local_files_only" in sig.parameters:
            kwargs["local_files_only"] = True
        if token is not None:
            if "token" in sig.parameters:
                kwargs["token"] = token
            else:
                from modelscope.hub.api import HubApi  # type: ignore[import-not-found]

                HubApi().login(token)
        downloaded = model_file_download(**kwargs)
        return Path(downloaded)

    raise ValueError(f"Unsupported source={source!r}; expected 'huggingface' or 'modelscope'")


@dataclass
class OmniEEGConfig:
    """Architecture and preprocessing configuration for an OmniEEG encoder checkpoint."""

    model_type: str = "omnieeg"
    architecture: str = "OmniEEG"
    version: str = "0.1"
    sfreq: float = 200.0
    patch_size: int = 100
    patch_seconds: float = 0.5
    d_model: int = 1024
    n_heads: int = 16
    depth: int = 22
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    atlas_name: str = "Brain_Atlas"
    n_rois: int = 166
    spatial_encoder_mode: str = "fusion"
    noise_ratio: float = 0.0025
    fusion_residual_scale: float = 0.1
    default_layer_idx: int = 21
    clamp_std: float = 15.0
    coord_frame: str = "brain_atlas_mri_m"

    def __post_init__(self) -> None:
        if self.sfreq <= 0:
            raise ValueError(f"sfreq must be positive, got {self.sfreq}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if self.patch_seconds <= 0:
            raise ValueError(f"patch_seconds must be positive, got {self.patch_seconds}")
        if self.d_model <= 0 or self.d_model % 2 != 0 or self.d_model % self.n_heads != 0:
            raise ValueError(f"Invalid d_model={self.d_model}, n_heads={self.n_heads}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.n_rois <= 0:
            raise ValueError(f"n_rois must be positive, got {self.n_rois}")
        if self.spatial_encoder_mode not in ("fusion", "atlas_only"):
            raise ValueError(
                f"Unsupported spatial_encoder_mode={self.spatial_encoder_mode!r}; "
                "expected 'fusion' or 'atlas_only'"
            )
        if not (0 <= self.default_layer_idx < self.depth):
            raise ValueError(
                f"default_layer_idx={self.default_layer_idx} out of range [0, {self.depth - 1}]"
            )
        if self.clamp_std <= 0:
            raise ValueError(f"clamp_std must be positive, got {self.clamp_std}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OmniEEGConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "OmniEEGConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        source: HubSource = "huggingface",
        revision: str | None = None,
        token: str | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> "OmniEEGConfig":
        local_path = Path(pretrained_model_name_or_path)
        if local_path.is_file():
            return cls.from_json(local_path)
        if local_path.is_dir():
            config_path = local_path / CONFIG_FILENAME
            if not config_path.is_file():
                raise FileNotFoundError(f"Missing required config file: {config_path}")
            return cls.from_json(config_path)

        downloaded = download_hub_file(
            str(pretrained_model_name_or_path),
            CONFIG_FILENAME,
            source=source,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return cls.from_json(downloaded)
