"""Camelyon17-WILDS binary histopathology configuration preset for CMP784 experiments.

Note on ViT-B/16 (`vit_base_patch16_224`) LayerNorm indices in `timm`:
  - `0..23`: `blocks.{0..11}.norm1` (even) and `blocks.{0..11}.norm2` (odd)
  - `24`: final `model.norm` before classification head
  - Default MoETTA (`disabled_layer="0-0"`): freezes index 0 and routes indices `1..24` (24 MoE-LN layers)
  - Final-norm-only MoE ablation: `--algo.moetta.disabled_layer 0-23` (routes only index 24)
  - Final-norm-only standard LN ablation: `--algo.moetta.disabled_layer 0-23 --algo.moetta.normal_layer 24`
"""

from dataclasses import replace
from pathlib import Path

from ..config import CONFIG, Config

_base = Config()
config_camelyon17 = replace(
    _base,
    env=replace(
        _base.env,
        project="MoETTA-Camelyon17",
        local=True,
        job_type="test",
        wandb_mode="disabled",
        camelyon17_data_path=Path("/content/camelyon17_local"),
    ),
    train=replace(
        _base.train,
        batch_size=32,
        seed=42,
        workers=4,
    ),
    model=replace(
        _base.model,
        model="vit_base_patch16_224",
    ),
    data=replace(
        _base.data,
        num_class=2,
        shuffle=False,
        corruption="camelyon17",
        max_per_hospital=15000,
        ece_bins=15,
        trajectory_window=1000,
    ),
    algo=replace(
        _base.algo,
        algorithm="moetta",
        freda=replace(
            _base.algo.freda,
            lr=1e-4,
            n_clusters=4,
            d_margin=0.85,
        ),
    ),
)

CONFIG["camelyon17"] = (
    "Camelyon17-WILDS multi-center histopathology TTA configuration",
    config_camelyon17,
)
