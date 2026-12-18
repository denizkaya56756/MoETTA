"""Checkpoint loading utilities supporting both timm and torchvision ViT state dicts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn
from loguru import logger

_TV_LAYER_RE = re.compile(r"^encoder\.layers\.encoder_layer_(\d+)\.(.+)$")


def is_torchvision_vit_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    keys = set(state_dict.keys())
    return "conv_proj.weight" in keys or "encoder.pos_embedding" in keys


def remap_torchvision_vit_to_timm(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remap a `torchvision.models.vit_*` state_dict 1-to-1 into `timm` ViT parameter names."""
    remapped: dict[str, torch.Tensor] = {}
    top_level_map = {
        "class_token": "cls_token",
        "encoder.pos_embedding": "pos_embed",
        "conv_proj.weight": "patch_embed.proj.weight",
        "conv_proj.bias": "patch_embed.proj.bias",
        "encoder.ln.weight": "norm.weight",
        "encoder.ln.bias": "norm.bias",
        "heads.head.weight": "head.weight",
        "heads.head.bias": "head.bias",
    }
    block_suffix_map = {
        "ln_1.weight": "norm1.weight",
        "ln_1.bias": "norm1.bias",
        "self_attention.in_proj_weight": "attn.qkv.weight",
        "self_attention.in_proj_bias": "attn.qkv.bias",
        "self_attention.out_proj.weight": "attn.proj.weight",
        "self_attention.out_proj.bias": "attn.proj.bias",
        "ln_2.weight": "norm2.weight",
        "ln_2.bias": "norm2.bias",
        "mlp.0.weight": "mlp.fc1.weight",
        "mlp.0.bias": "mlp.fc1.bias",
        "mlp.3.weight": "mlp.fc2.weight",
        "mlp.3.bias": "mlp.fc2.bias",
    }

    for key, tensor in state_dict.items():
        if key in top_level_map:
            remapped[top_level_map[key]] = tensor
            continue
        match = _TV_LAYER_RE.match(key)
        if match:
            block_idx, suffix = match.group(1), match.group(2)
            if suffix not in block_suffix_map:
                raise KeyError(f"Unrecognized torchvision ViT block key: {key}")
            remapped[f"blocks.{block_idx}.{block_suffix_map[suffix]}"] = tensor
            continue
        raise KeyError(f"Unrecognized torchvision ViT parameter key: {key}")

    return remapped


def extract_state_dict(checkpoint_obj) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_obj, Mapping):
        for candidate_key in ("model_state_dict", "state_dict", "model"):
            if candidate_key in checkpoint_obj and isinstance(
                checkpoint_obj[candidate_key], Mapping
            ):
                raw = checkpoint_obj[candidate_key]
                break
        else:
            raw = checkpoint_obj
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(checkpoint_obj)}")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        clean_k = k[len("module.") :] if k.startswith("module.") else k
        cleaned[clean_k] = v
    return cleaned


def load_finetuned_checkpoint(model: nn.Module, checkpoint_path: str | Path) -> dict:
    """Load a fine-tuned source checkpoint (timm or torchvision ViT) into `model`."""
    ckpt_file = Path(checkpoint_path).expanduser()
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    try:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    state_dict = extract_state_dict(payload)
    source_format = "timm"
    if is_torchvision_vit_state_dict(state_dict):
        source_format = "torchvision->timm"
        state_dict = remap_torchvision_vit_to_timm(state_dict)

    model.load_state_dict(state_dict, strict=True)
    meta = {
        "checkpoint_path": str(ckpt_file),
        "format": source_format,
        "epoch": payload.get("epoch") if isinstance(payload, Mapping) else None,
        "val_acc": payload.get("val_acc") if isinstance(payload, Mapping) else None,
        "seed": payload.get("seed") if isinstance(payload, Mapping) else None,
    }
    logger.info(
        f"Loaded fine-tuned checkpoint ({source_format}) from {ckpt_file} "
        f"[epoch={meta['epoch']}, val_acc={meta['val_acc']}, seed={meta['seed']}]"
    )
    return meta
