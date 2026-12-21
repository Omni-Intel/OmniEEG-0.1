"""Electrode name normalization and 3D MNE head-frame coordinate resolution.

Bundles a static lookup table for standard 10-05 / 10-20 / postfixed scalp electrodes
(in MNE head coordinates, meters) so standard EEG channels work without requiring MNE.
When MNE is installed (``pip install "omnieeg[mne]"``), additional standard montages
such as ``GSN-HydroCel-128`` or ``biosemi64`` are also supported automatically.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


_DATA_FILE = Path(__file__).resolve().parent / "data" / "standard_1005_head.json"
_BRACKET_INDEX_RE = re.compile(r"\[\d+\]$")

_STANDARD_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
    "T1": "FT9",
    "T2": "FT10",
    "A1": "M1",
    "A2": "M2",
    "M1": "A1",
    "M2": "A2",
    "P03": "PO3",
    "P07": "PO7",
}

_SPHERICAL_MIDPOINTS: dict[str, tuple[str, str]] = {
    "CFC7": ("FT7", "T7"),
    "CFC8": ("FT8", "T8"),
    "CFC5": ("FC5", "C5"),
    "CFC3": ("FC3", "C3"),
    "CFC1": ("FC1", "C1"),
    "CFC2": ("FC2", "C2"),
    "CFC4": ("FC4", "C4"),
    "CFC6": ("FC6", "C6"),
    "CCP7": ("T7", "TP7"),
    "CCP8": ("T8", "TP8"),
}

_STRIP_PREFIXES: tuple[str, ...] = (
    "EEG ",
    "EEG_",
    "PSG_",
)

_STRIP_SUFFIXES: tuple[str, ...] = (
    "-A1A2",
    "_A1A2",
    "-CPZ",
    "_CPZ",
    "-REF",
    "_REF",
    "-AVG",
    "_AVG",
    "-AV",
    "_AV",
    "-AR",
    "-LE",
    "_LE",
    "-RE",
    "_RE",
    "-M1",
    "-M2",
    "-A1",
    "-A2",
)


def normalize_channel_name(name: str) -> str:
    """Clean device prefixes, reference suffixes, punctuation, and bracket indices."""
    key = str(name).strip().upper()
    key = _BRACKET_INDEX_RE.sub("", key).strip()
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :].strip()
            break
    key = key.replace(" ", "").replace(".", "")
    for suffix in _STRIP_SUFFIXES:
        if key.endswith(suffix):
            key = key[: -len(suffix)].strip()
            break
    return key


@lru_cache(maxsize=1)
def _load_bundled_standard_bank() -> dict[str, np.ndarray]:
    if not _DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Bundled electrode table not found at {_DATA_FILE}. "
            "Please reinstall omnieeg or pass explicit 3D coords_3d."
        )
    raw = json.loads(_DATA_FILE.read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}


@lru_cache(maxsize=16)
def _load_montage_bank(montage: str) -> dict[str, np.ndarray]:
    if montage in ("standard_1005", "standard_1005_head", "standard_1020"):
        return _load_bundled_standard_bank()
    try:
        import mne  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            f"Montage {montage!r} requires optional dependency `mne`. "
            "Install it via `pip install \"omnieeg[mne]\"`, or pass `coords_3d` directly."
        ) from exc

    m = mne.channels.make_standard_montage(montage)
    m.apply_trans(mne.channels.compute_native_head_t(m))
    bank: dict[str, np.ndarray] = {}
    for raw_name, xyz in m.get_positions()["ch_pos"].items():
        k = normalize_channel_name(raw_name)
        vec = np.asarray(xyz, dtype=np.float32)
        if np.isfinite(vec).all() and float(np.linalg.norm(vec)) > 0.0:
            bank.setdefault(k, vec)
    return bank


def _lookup_single(name: str, bank: dict[str, np.ndarray], *, allow_alias: bool) -> np.ndarray | None:
    key = normalize_channel_name(name)
    xyz = bank.get(key)
    if xyz is None and allow_alias and key in _STANDARD_ALIASES:
        xyz = bank.get(_STANDARD_ALIASES[key])
    if xyz is None and allow_alias and key in _SPHERICAL_MIDPOINTS:
        a_name, b_name = _SPHERICAL_MIDPOINTS[key]
        pa = bank.get(a_name)
        pb = bank.get(b_name)
        if pa is not None and pb is not None:
            mid = 0.5 * (pa + pb)
            r_target = 0.5 * (float(np.linalg.norm(pa)) + float(np.linalg.norm(pb)))
            mid_norm = float(np.linalg.norm(mid))
            if mid_norm > 1e-8:
                xyz = (mid * (r_target / mid_norm)).astype(np.float32)
    return xyz


def resolve_channel_positions(
    channel_names: Sequence[str],
    *,
    montage: str = "standard_1005",
    strict: bool = True,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Resolve scalp channel names to MNE head-frame 3D coordinates ``[C, 3]`` (meters).

    Supports single-electrode 10-05/10-20 labels, clinical aliases (e.g. ``T3`` -> ``T7``),
    and bipolar pairs (e.g. ``Fp1-F7``, mapped to the 3D midpoint of the two electrodes).
    When ``strict=False``, unresolved channels receive ``[0, 0, 0]`` and are listed in
    ``info["missing"]``.
    """
    if len(channel_names) == 0:
        raise ValueError("channel_names must be non-empty")

    is_standard = montage in ("standard_1005", "standard_1005_head", "standard_1020")
    bank = _load_montage_bank(montage)

    positions: list[np.ndarray] = []
    bipolar_channels: list[str] = []
    missing: list[str] = []

    for raw_name in channel_names:
        name = str(raw_name).strip()
        xyz = _lookup_single(name, bank, allow_alias=is_standard)

        if xyz is None and is_standard and "-" in name:
            cleaned = _BRACKET_INDEX_RE.sub("", name.strip().upper()).strip()
            for suffix in _STRIP_SUFFIXES:
                if cleaned.endswith(suffix):
                    cleaned = cleaned[: -len(suffix)].strip()
                    break
            parts = cleaned.split("-")
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                p0 = _lookup_single(parts[0], bank, allow_alias=True)
                p1 = _lookup_single(parts[1], bank, allow_alias=True)
                if p0 is not None and p1 is not None:
                    xyz = (0.5 * (p0 + p1)).astype(np.float32)
                    bipolar_channels.append(name)

        if xyz is None:
            missing.append(name)
            positions.append(np.zeros(3, dtype=np.float32))
        else:
            positions.append(xyz)

    if strict and missing:
        raise ValueError(
            f"Could not resolve {len(missing)} channel(s) under montage={montage!r}: {missing}. "
            "Pass explicit `coords_3d` (meters) or a different `montage`, or set `strict=False`."
        )

    coords = torch.from_numpy(np.stack(positions, axis=0)).float()
    if return_info:
        return coords, {
            "montage": montage,
            "bipolar_channels": bipolar_channels,
            "missing": missing,
        }
    return coords
