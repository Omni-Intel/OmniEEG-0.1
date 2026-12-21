"""OmniEEG: Scalp EEG foundation model with Brain_Atlas shared source-space encoding."""

from .brain_atlas import BRAIN_ATLAS_IDS, BrainAtlasForward
from .config import DEFAULT_REPO_ID, OmniEEGConfig
from .heads import AttentivePoolHead, Float32Linear, PatchFlattenHead
from .modeling import (
    BrainAtlasSpatialEncoder,
    EEGTransformerEncoder,
    OmniEEG,
    PatchTokenizer,
    normalize_eeg,
    time_encoding,
)
from .montage import normalize_channel_name, resolve_channel_positions

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_REPO_ID",
    "BRAIN_ATLAS_IDS",
    "OmniEEGConfig",
    "BrainAtlasForward",
    "BrainAtlasSpatialEncoder",
    "PatchTokenizer",
    "EEGTransformerEncoder",
    "OmniEEG",
    "Float32Linear",
    "PatchFlattenHead",
    "AttentivePoolHead",
    "normalize_eeg",
    "time_encoding",
    "normalize_channel_name",
    "resolve_channel_positions",
]
