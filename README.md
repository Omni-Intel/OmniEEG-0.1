# OmniEEG-0.1

**Train the most powerful brain foundation model. Build an open BCI ecosystem together.**

[![Project Page](https://img.shields.io/badge/Project%20Page-omni--intel.cn-0ea5e9?style=flat-square)](https://omni-intel.cn/omnieeg-0.1)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OmniEEG--0.1-ffcc4d?style=flat-square)](https://huggingface.co/omni-intel/OmniEEG-0.1)
[![ModelScope Weights](https://img.shields.io/badge/ModelScope-OmniEEG--0.1-624aff?style=flat-square)](https://modelscope.ai/models/omni-intel/OmniEEG-0.1)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab?style=flat-square)](https://www.python.org/)

**OmniEEG** is an open scalp EEG foundation model from **Omni-Intel**. Using **Brain_Atlas** shared source-space encoding, a single pretrained encoder handles arbitrary electrode layouts, channel counts, and window lengths.

## Model Overview

| Model Name | Parameters |
| :--- | ---: |
| **OmniEEG-0.1-Nano** | 1M |
| **OmniEEG-0.1-Tiny** | 6M |
| **OmniEEG-0.1-Small** | 16M |
| **OmniEEG-0.1-Medium** | 37M |
| **OmniEEG-0.1-Base** | 84M |
| [**OmniEEG-0.1-Large**](https://huggingface.co/omni-intel/OmniEEG-0.1) *(Released)* | 282M |

> This release provides **OmniEEG-0.1-Large** (`omni-intel/OmniEEG-0.1`): 22 layers, hidden size `1024`, sampling rate `200 Hz`.

## Installation

```bash
pip install git+https://github.com/Omni-Intel/OmniEEG-0.1.git
```

For local development or optional MNE montage support (`GSN-HydroCel-*`, `biosemi*`, etc.):

```bash
git clone https://github.com/Omni-Intel/OmniEEG-0.1.git
cd OmniEEG-0.1
pip install -e ".[mne,dev]"
```

Standard 10-05 / 10-20 electrode names and bipolar pairs work out of the box without installing MNE.

## Quickstart

```python
import torch
from omnieeg import OmniEEG

device = "cuda" if torch.cuda.is_available() else "cpu"

# Downloads config.json, model.safetensors, and Brain_Atlas forward assets from Hugging Face Hub
model = OmniEEG.from_pretrained("omni-intel/OmniEEG-0.1", device=device).eval()

# Or download directly from ModelScope (requires `pip install modelscope`)
# model = OmniEEG.from_pretrained("omni-intel/OmniEEG-0.1", source="modelscope", device=device).eval()

channels = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]
eeg = torch.randn(2, len(channels), 800, device=device)  # 4 s @ 200 Hz

with torch.inference_mode():
    # Spatio-temporal patch tokens: [batch, channels, n_patches, 1024]
    tokens, valid_mask = model(eeg, channel_names=channels, return_mask=True)
    # Masked mean-pooled window representation: [batch, 1024]
    embedding = model.extract_features(eeg, channel_names=channels, pool="mean")
```

### Custom 3D Electrode Coordinates

If your cap uses custom digitized 3D electrode locations (in meters, MNE head or MRI coordinate frame):

```python
# coords_3d: [C, 3] or [B, C, 3] in meters
tokens = model(eeg, coords_3d=coords_3d, coordinate_frame="auto")
```

### Precomputing Static `Brain_Atlas` Layout for Training Loops

For fixed-montage downstream training or probing, compute `(pos_mri, atlas_prior)` once before the loop:

```python
pos_mri, atlas_prior = model.encode_layout(channel_names=channels)
tokens, mask = model(eeg, pos_mri=pos_mri, atlas_prior=atlas_prior, return_mask=True)
```

## Input & Preprocessing Contract

| Item | Requirement |
| :--- | :--- |
| **Sampling rate** | `200 Hz` (`float32` tensor of shape `[batch, channels, samples]`) |
| **Normalization** | Built-in (`normalize=True`, default): scale-invariant (works for Volts or µV) per-window, per-channel FP64 anchor-centered z-score, clipped to `[-15, 15]`, with flat/dead channels masked automatically |
| **Patching** | Non-overlapping `100`-sample (`0.5 s`) patches; trailing incomplete samples are truncated when `T >= 100`, clips shorter than `100` samples are zero-padded to 1 patch |
| **Channel naming** | Standard 10-05/10-20 labels, legacy aliases (`T3–T6`, `T1–T2`, `A1/A2`), common prefixes/suffixes (`EEG `, `-REF`, `-AVG`), and bipolar pairs (`Fp1-F7`, `Fpz-Cz`) |

## Downstream Readout Heads

Reference readout heads (`AttentivePoolHead` and `PatchFlattenHead` with `Float32Linear`) are available in `omnieeg.heads`.

## Repository Layout

```text
OmniEEG-0.1/
├── omnieeg/
│   ├── config.py          # OmniEEGConfig
│   ├── brain_atlas.py     # Brain_Atlas shared source-space forward mapper
│   ├── montage.py         # Channel name cleaning & 3D coordinate resolution
│   ├── modeling.py        # OmniEEG encoder backbone & preprocessing
│   ├── heads.py           # AttentivePoolHead & PatchFlattenHead (Float32Linear)
│   └── data/              # Bundled standard 10-05 MNE head coordinates
├── tests/
│   └── test_omnieeg.py
└── pyproject.toml
```

## Intended Use

- **Intended use**: academic research on EEG representation learning, brain decoding, and open BCI benchmarking.
- **Out of scope**: clinical diagnosis, patient monitoring, or medical decision-making.

## License

Both the source code and pretrained weights (`OmniEEG-0.1`) are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (academic research and non-commercial use only). See [LICENSE](LICENSE) for the full license text.
