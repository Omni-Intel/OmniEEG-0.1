"""Unit tests for OmniEEG inference, Brain_Atlas spatial encoding, preprocessing, and heads."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from omnieeg import (
    AttentivePoolHead,
    OmniEEG,
    OmniEEGConfig,
    PatchFlattenHead,
    normalize_channel_name,
    normalize_eeg,
    resolve_channel_positions,
)


def _tiny_config() -> OmniEEGConfig:
    return OmniEEGConfig(
        sfreq=200.0,
        patch_size=100,
        patch_seconds=0.5,
        d_model=64,
        n_heads=4,
        depth=2,
        mlp_ratio=2.0,
        dropout=0.0,
        atlas_name="Brain_Atlas",
        n_rois=166,
        spatial_encoder_mode="fusion",
        default_layer_idx=1,
    )


def test_channel_name_normalization_and_montage_resolution() -> None:
    assert normalize_channel_name("EEG Fp1-REF") == "FP1"
    assert normalize_channel_name("T3[1]") == "T3"

    coords, info = resolve_channel_positions(
        ["Fp1", "T3", "Cz", "Fp1-F7", "EEG Fp1-F7-REF", "EEG Fp1-EEG F7", "CFC3"],
        return_info=True,
    )
    assert coords.shape == (7, 3)
    assert torch.isfinite(coords).all()
    assert info["missing"] == []
    assert info["bipolar_channels"] == ["Fp1-F7", "EEG Fp1-F7-REF", "EEG Fp1-EEG F7"]
    assert torch.allclose(coords[3], coords[4])
    assert torch.allclose(coords[3], coords[5])

    with pytest.raises(ValueError):
        resolve_channel_positions(["Fp1", "UNKNOWN_CH_999"], strict=True)


def test_normalize_eeg_dead_channel_and_short_clip() -> None:
    eeg = torch.randn(2, 4, 250)  # 2 complete patches + 50 trailing samples
    eeg[0, 2, :] = 3.14  # flat dead channel
    tokens, ch_valid, time_valid, tok_valid = normalize_eeg(eeg, patch_size=100)
    assert tokens.shape == (2, 4 * 2, 100)
    assert not ch_valid[0, 2]
    assert ch_valid[0, 0] and ch_valid[1].all()
    assert time_valid.shape == (2, 2) and time_valid.all()
    assert not tok_valid[0, 4] and not tok_valid[0, 5]

    # Short clip (< 1 patch) pads to 1 patch
    short = torch.randn(1, 3, 60)
    s_tokens, s_ch, s_time, s_tok = normalize_eeg(short, patch_size=100)
    assert s_tokens.shape == (1, 3, 100)
    assert s_ch.all() and s_time.all() and s_tok.all()
    assert torch.all(s_tokens[0, :, 60:] == 0.0)


def test_tiny_encoder_and_heads_forward_backward() -> None:
    cfg = _tiny_config()
    model = OmniEEG(config=cfg).eval()
    b, c, t = 2, 5, 400
    eeg = torch.randn(b, c, t)
    eeg[1, 3, :] = 0.0  # dead channel
    pos_mri = torch.randn(c, 3) * 0.08
    atlas_prior = torch.rand(c, cfg.n_rois)

    tokens, mask = model(eeg, pos_mri=pos_mri, atlas_prior=atlas_prior, return_mask=True)
    assert tokens.shape == (b, c, 4, cfg.d_model)
    assert mask.shape == (b, c, 4)
    assert not mask[1, 3].any()
    assert torch.all(tokens[1, 3] == 0.0)
    assert torch.isfinite(tokens).all()

    # Intermediate layer vs final layer
    tokens_l0 = model(eeg, pos_mri=pos_mri, atlas_prior=atlas_prior, layer_idx=0)
    assert tokens_l0.shape == tokens.shape
    assert not torch.allclose(tokens_l0, tokens)

    # Pooled features
    pooled = model.extract_features(eeg, pos_mri=pos_mri, atlas_prior=atlas_prior, pool="mean")
    assert pooled.shape == (b, cfg.d_model)
    assert torch.isfinite(pooled).all()

    # Readout heads forward + backward
    attn_head = AttentivePoolHead(d_model=cfg.d_model, num_classes=3, n_heads=4)
    flat_head = PatchFlattenHead(n_channels=c, n_patches=4, d_model=cfg.d_model, num_classes=3)
    logits_a = attn_head(tokens, mask)
    logits_f = flat_head(tokens, mask)
    assert logits_a.shape == (b, 3) and logits_f.shape == (b, 3)
    (logits_a.sum() + logits_f.sum()).backward()
    assert all(p.grad is not None for p in attn_head.parameters())
    assert all(p.grad is not None for p in flat_head.parameters())


def test_normalize_eeg_volt_scale_and_valid_lengths() -> None:
    # Volt-scaled MNE EEG (0.5 uV = 5e-7 V) must stay live under scale-invariant threshold
    volt_eeg = torch.randn(1, 4, 200) * 5e-7
    tokens, ch_valid, time_valid, tok_valid = normalize_eeg(volt_eeg, patch_size=100)
    assert ch_valid.all() and time_valid.all() and tok_valid.all()
    assert torch.isfinite(tokens).all()
    assert tokens.abs().max().item() > 0.1

    # valid_lengths with 0 and < patch_size
    eeg = torch.randn(2, 3, 200)
    v_tokens, v_ch, v_time, v_tok = normalize_eeg(
        eeg, valid_lengths=torch.tensor([0, 60]), patch_size=100
    )
    assert not v_ch[0].any() and not v_time[0].any() and not v_tok[0].any()
    assert v_ch[1].all() and v_time[1, 0] and not v_time[1, 1]
    assert torch.all(v_tokens[0] == 0.0)


def test_bfloat16_and_all_false_batch_row() -> None:
    cfg = _tiny_config()
    model = OmniEEG(config=cfg).to(torch.bfloat16).eval()
    b, c, t = 2, 4, 200
    eeg = torch.randn(b, c, t, dtype=torch.bfloat16)
    eeg[0] = 0.0  # wholly dead batch row
    pos_mri = torch.randn(c, 3) * 0.08
    atlas_prior = torch.rand(c, cfg.n_rois)

    tokens, mask = model(eeg, pos_mri=pos_mri, atlas_prior=atlas_prior, return_mask=True)
    assert tokens.dtype == torch.bfloat16
    assert not mask[0].any() and mask[1].all()
    assert torch.all(tokens[0] == 0.0)
    assert torch.isfinite(tokens).all()

    attn_head = AttentivePoolHead(d_model=cfg.d_model, num_classes=3, n_heads=4).to(torch.bfloat16)
    flat_head = PatchFlattenHead(n_channels=c, n_patches=2, d_model=cfg.d_model, num_classes=3).to(torch.bfloat16)
    la = attn_head(tokens, mask)
    lf = flat_head(tokens, mask)
    assert torch.isfinite(la).all() and torch.isfinite(lf).all()


def test_shared_coords_3d_with_asymmetric_channel_mask_and_nan() -> None:
    class _DummyAtlas:
        def map_layout(self, pos_3d, valid_mask=None, coordinate_frame="auto"):
            c = pos_3d.shape[0]
            valid = torch.ones(c, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
            assert torch.isfinite(pos_3d[valid]).all()
            pos_out = torch.zeros_like(pos_3d)
            pos_out[valid] = pos_3d[valid]
            prior = torch.zeros((c, 166), dtype=torch.float32)
            prior[valid, 0] = 1.0
            return pos_out, prior, {"frame": coordinate_frame}

    cfg = _tiny_config()
    model = OmniEEG(config=cfg, brain_atlas=_DummyAtlas()).eval()  # type: ignore[arg-type]
    coords = torch.randn(4, 3) * 0.08
    coords[3] = float("nan")  # masked out across entire batch -> must not raise
    eeg = torch.randn(2, 4, 200)
    # Channel 0 dead in item 0 but live in item 1; channel 3 masked in both
    ch_mask = torch.tensor([[False, True, True, False], [True, True, True, False]])
    tokens, mask = model(
        eeg,
        coords_3d=coords,
        channel_valid_mask=ch_mask,
        return_mask=True,
    )
    assert torch.isfinite(tokens).all()
    assert not mask[0, 0].any() and mask[1, 0].all()
    assert not mask[:, 3].any()
    assert tokens[1, 0].abs().sum().item() > 0.0


def test_nan_padding_and_nonfinite_channel_handling() -> None:
    eeg = torch.randn(2, 3, 200)
    # NaN in padded tail (ignored when valid_lengths=[100, 200])
    eeg[0, :, 100:] = float("nan")
    # Single non-finite channel in item 1 alongside two healthy channels
    eeg[1, 1, 10] = float("nan")
    valid_lengths = torch.tensor([100, 200])

    tokens, ch_valid, time_valid, tok_valid = normalize_eeg(eeg, valid_lengths=valid_lengths, patch_size=100)
    assert torch.isfinite(tokens).all()
    assert ch_valid[0].all()
    assert time_valid[0, 0] and not time_valid[0, 1]
    assert ch_valid[1, 0] and (not ch_valid[1, 1]) and ch_valid[1, 2]
    assert not tok_valid[1, 2:4].any()

    # Non-normalized path also ignores NaN padding and masks the broken channel
    cfg = _tiny_config()
    model = OmniEEG(config=cfg).eval()
    pos_mri = torch.randn(3, 3) * 0.08
    atlas_prior = torch.rand(3, cfg.n_rois)
    out, mask = model(
        eeg,
        pos_mri=pos_mri,
        atlas_prior=atlas_prior,
        valid_lengths=valid_lengths,
        normalize=False,
        return_mask=True,
    )
    assert torch.isfinite(out).all()
    assert mask[0, :, 0].all() and not mask[0, :, 1].any()
    assert not mask[1, 1].any() and mask[1, 0].all()


def test_batched_coords_with_1d_mask_and_head_shape_dtype_guards() -> None:
    class _DummyAtlas:
        def map_layout(self, pos_3d, valid_mask=None, coordinate_frame="auto"):
            c = pos_3d.shape[0]
            assert valid_mask is None or valid_mask.shape == (c,)
            valid = torch.ones(c, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
            pos_out = torch.zeros_like(pos_3d)
            pos_out[valid] = pos_3d[valid]
            prior = torch.zeros((c, 166), dtype=torch.float32)
            prior[valid, 0] = 1.0
            return pos_out, prior, {"frame": coordinate_frame}

    cfg = _tiny_config()
    model = OmniEEG(config=cfg, brain_atlas=_DummyAtlas()).eval()  # type: ignore[arg-type]
    coords_3d = torch.randn(2, 4, 3) * 0.08
    mask_1d = torch.tensor([True, True, False, True])
    pm, ap = model.encode_layout(coords_3d=coords_3d, channel_valid_mask=mask_1d)
    assert pm.shape == (2, 4, 3) and ap.shape == (2, 4, 166)
    assert torch.all(pm[:, 2] == 0.0) and (ap[:, 0, 0] == 1.0).all()

    # PatchFlattenHead rejects mismatched (C, H) even when C*H is unchanged
    flat_head = PatchFlattenHead(n_channels=4, n_patches=2, d_model=cfg.d_model, num_classes=3)
    with pytest.raises(ValueError):
        flat_head(torch.randn(2, 2, 4, cfg.d_model))

    # FP32 AttentivePoolHead accepts cached BF16 tokens outside autocast
    attn_head = AttentivePoolHead(d_model=cfg.d_model, num_classes=3, n_heads=4)
    bf16_tokens = torch.randn(2, 4, 2, cfg.d_model, dtype=torch.bfloat16)
    logits = attn_head(bf16_tokens)
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()


def test_config_from_pretrained_local(tmp_path: Path) -> None:
    cfg = _tiny_config()
    cfg.to_json(tmp_path / "config.json")
    loaded = OmniEEGConfig.from_pretrained(tmp_path)
    assert loaded == cfg


def test_from_pretrained_modelscope_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from safetensors.torch import save_file

    cfg = _tiny_config()
    cfg.to_json(tmp_path / "config.json")
    ref = OmniEEG(config=cfg)
    save_file(ref.state_dict(), str(tmp_path / "model.safetensors"))

    calls: list[tuple[str, str]] = []

    def fake_model_file_download(model_id: str, file_path: str, revision=None, cache_dir=None, local_files_only=False):
        calls.append((model_id, file_path))
        return str(tmp_path / file_path)

    ms_mod = types.ModuleType("modelscope")
    hub_mod = types.ModuleType("modelscope.hub")
    fd_mod = types.ModuleType("modelscope.hub.file_download")
    fd_mod.model_file_download = fake_model_file_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modelscope", ms_mod)
    monkeypatch.setitem(sys.modules, "modelscope.hub", hub_mod)
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", fd_mod)

    loaded_cfg = OmniEEGConfig.from_pretrained("omni-intel/OmniEEG-0.1", source="modelscope")
    assert loaded_cfg == cfg

    loaded_model = OmniEEG.from_pretrained(
        "omni-intel/OmniEEG-0.1",
        source="modelscope",
        load_brain_atlas=False,
    )
    assert len(loaded_model.state_dict()) == len(ref.state_dict())
    assert ("omni-intel/OmniEEG-0.1", "config.json") in calls
    assert ("omni-intel/OmniEEG-0.1", "model.safetensors") in calls

    with pytest.raises(ValueError):
        OmniEEGConfig.from_pretrained("omni-intel/OmniEEG-0.1", source="invalid")  # type: ignore[arg-type]


def test_from_pretrained_local_if_provided() -> None:
    local_dir = os.environ.get("OMNIEEG_LOCAL_WEIGHTS")
    if not local_dir:
        pytest.skip("Set OMNIEEG_LOCAL_WEIGHTS to run full checkpoint smoke test.")
    path = Path(local_dir)
    model = OmniEEG.from_pretrained(path).eval()
    channels = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]
    eeg = torch.randn(1, len(channels), 400)
    with torch.inference_mode():
        tokens, mask = model(eeg, channel_names=channels, return_mask=True)
    assert tokens.shape == (1, len(channels), 4, 1024)
    assert mask.all()
    assert torch.isfinite(tokens).all()
