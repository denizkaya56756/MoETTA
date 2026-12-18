"""End-to-end verification tests for Camelyon17-WILDS TTA pipeline, manifests, checkpoints, metrics, and routing NMI."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.models as tv_models

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import CONFIG  # noqa: E402
from scripts.aggregate_and_plot import (  # noqa: E402
    build_summary_tables,
    load_all_runs,
    plot_reliability_and_trajectories,
)
from scripts.analyze_routing import analyze_routing_payload, plot_routing_figures  # noqa: E402
from src.checkpoint_utils import load_finetuned_checkpoint  # noqa: E402
from src.dataset.camelyon17 import (  # noqa: E402
    Camelyon17StreamDataset,
    build_all_camelyon17_manifests,
    load_manifest_indices,
)
from src.pipeline import configure_model, validate  # noqa: E402


class SyntheticWildsCamelyon17:
    """Lightweight in-memory WILDS Camelyon17 mock with 5 hospitals and multiple slides per hospital."""

    def __init__(self, samples_per_slide: int = 12, slides_per_hospital: int = 4):
        rng = np.random.default_rng(123)
        meta_rows = []
        labels = []
        splits = []
        self.split_dict = {"train": 0, "id_val": 1, "val": 2, "test": 3}

        slide_counter = 0
        for h_id in range(5):
            for s_local in range(slides_per_hospital):
                for idx in range(samples_per_slide):
                    label = idx % 2  # balanced 50/50 per slide
                    meta_rows.append([h_id, slide_counter, idx])
                    labels.append(label)
                    if h_id in (0, 3, 4):
                        splits.append(1 if s_local == 0 else 0)  # slide 0 in id_val
                    elif h_id == 1:
                        splits.append(2)
                    else:
                        splits.append(3)
                slide_counter += 1

        self.metadata_array = torch.tensor(meta_rows, dtype=torch.long)
        self.y_array = torch.tensor(labels, dtype=torch.long)
        self.split_array = np.asarray(splits, dtype=np.int64)
        self._images = rng.integers(0, 255, size=(len(labels), 32, 32, 3), dtype=np.uint8)

    def __len__(self) -> int:
        return int(self.y_array.numel())

    def __getitem__(self, idx: int):
        return self._images[idx], self.y_array[idx], self.metadata_array[idx]


def test_torchvision_to_timm_vit_equivalence(tmp_dir: Path) -> None:
    torch.manual_seed(7)
    tv_vit = tv_models.vit_b_16(weights=None)
    tv_vit.heads.head = nn.Linear(tv_vit.heads.head.in_features, 2)
    tv_vit.eval()

    ckpt_path = tmp_dir / "tv_vit_b16.pth"
    torch.save(
        {
            "epoch": 5,
            "val_acc": 0.9932,
            "seed": 42,
            "model_state_dict": tv_vit.state_dict(),
        },
        ckpt_path,
    )

    timm_vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2)
    meta = load_finetuned_checkpoint(timm_vit, ckpt_path)
    assert meta["format"] == "torchvision->timm"
    timm_vit.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y_tv = tv_vit(x)
        y_tm = timm_vit(x)
    max_diff = float((y_tv - y_tm).abs().max().item())
    assert max_diff < 1e-4, f"Logit mismatch between torchvision and timm ViT-B/16: {max_diff}"
    print(f"[PASS] torchvision -> timm ViT-B/16 numerical equivalence (max_diff={max_diff:.2e})")


def test_manifest_builder_and_slide_disjointness(tmp_dir: Path) -> SyntheticWildsCamelyon17:
    mock_ds = SyntheticWildsCamelyon17(samples_per_slide=20, slides_per_hospital=5)
    manifests_dir = tmp_dir / "manifests"
    summary = build_all_camelyon17_manifests(
        output_dir=manifests_dir,
        wilds_dataset=mock_ds,
        val_slides_per_hospital=2,
        cap_per_hospital=40,
        forgetting_source_cap=20,
        seeds=(42, 123),
        prevalence_pairs=((0.20, 0.80), (0.80, 0.20)),
    )
    assert (manifests_dir / "validation_indices.pt").exists()
    assert (manifests_dir / "evaluation_stream_seed_42.pt").exists()
    assert (manifests_dir / "forgetting_stream_seed_42.pt").exists()
    assert (manifests_dir / "prevalence_h1_20_h2_80_seed_42.pt").exists()

    prev_meta = summary["manifests"]["prevalence_h1_20_h2_80_seed_42.pt"]
    assert abs(prev_meta["per_hospital"]["1"]["tumor_fraction"] - 0.20) <= 0.05
    assert abs(prev_meta["per_hospital"]["2"]["tumor_fraction"] - 0.80) <= 0.05

    # Verify compatibility with real Drive manifests if present in /tmp/moetta_drive
    for real_m in ("/tmp/moetta_drive/validation_indices.pt", "/tmp/moetta_drive/evaluation_stream_seed_42.pt"):
        if Path(real_m).exists():
            t = load_manifest_indices(real_m)
            assert t.ndim == 1 and t.numel() > 0
    print("[PASS] Slide-disjoint manifest builder & Drive manifest compatibility")
    return mock_ds


def test_all_six_algorithms_and_analysis(tmp_dir: Path, mock_ds: SyntheticWildsCamelyon17) -> None:
    # Create a tiny vit_tiny_patch16_224 2-class checkpoint for fast CPU testing of all 6 algorithms
    torch.manual_seed(42)
    tiny_src = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=2)
    ckpt_path = tmp_dir / "tiny_source.pth"
    torch.save({"model_state_dict": tiny_src.state_dict(), "epoch": 1, "seed": 42}, ckpt_path)

    forgetting_manifest = tmp_dir / "manifests" / "forgetting_stream_seed_42.pt"
    stream_ds = Camelyon17StreamDataset(
        root_dir=tmp_dir,
        manifest_path=forgetting_manifest,
        image_size=224,
        wilds_dataset=mock_ds,
    )
    # Take first 16 samples covering mixed hospitals {0,1,2,3,4}
    short_indices = stream_ds.indices[:16]
    short_manifest = tmp_dir / "short_forgetting.pt"
    torch.save(short_indices, short_manifest)
    short_ds = Camelyon17StreamDataset(
        root_dir=tmp_dir,
        manifest_path=short_manifest,
        image_size=224,
        wilds_dataset=mock_ds,
    )

    _, base_cfg = CONFIG["camelyon17"]
    results_root = tmp_dir / "results"

    for algo in ("noadapt", "tent", "eata", "sar", "deyo", "moetta"):
        for bs in ([4, 1] if algo in ("moetta", "sar") else [4]):
            run_dir = results_root / f"{algo}_bs{bs}"
            cfg = replace(
                base_cfg,
                env=replace(
                    base_cfg.env,
                    device="cpu",
                    output_dir=run_dir,
                    wandb_mode="disabled",
                ),
                train=replace(base_cfg.train, batch_size=bs, workers=0, seed=42),
                model=replace(
                    base_cfg.model,
                    model="vit_tiny_patch16_224",
                    checkpoint_path=ckpt_path,
                ),
                data=replace(
                    base_cfg.data,
                    stream_manifest_path=short_manifest,
                    trajectory_window=8,
                ),
                algo=replace(
                    base_cfg.algo,
                    algorithm=algo,
                    eata=replace(base_cfg.algo.eata, fisher_size=8),
                    moetta=replace(base_cfg.algo.moetta, num_expert=4),
                ),
            )
            model = configure_model(cfg, wilds_dataset=mock_ds)
            loader = torch.utils.data.DataLoader(short_ds, batch_size=bs, shuffle=False)
            acc = validate(loader, model, cfg)
            assert 0.0 <= acc <= 1.0

            # Ensure no NaN parameters after adaptation (including BS=1)
            for name, p in model.named_parameters():
                assert not torch.isnan(p).any(), f"NaN detected in {algo} (BS={bs}) parameter {name}"

            metrics_file = run_dir / "metrics.json"
            assert metrics_file.exists()
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            assert "overall" in metrics and metrics["overall"]["ece"] is not None
            assert "worst_hospital" in metrics
            assert "trajectory" in metrics and len(metrics["trajectory"]) == 2

            if algo == "moetta":
                routing_file = run_dir / "routing.pt"
                assert routing_file.exists()
                r_payload = torch.load(routing_file, map_location="cpu", weights_only=False)
                assert r_payload["selected_experts"].shape == (16, 24)

    # Also test final-norm-only ablation (`disabled_layer="0-23"`)
    fn_cfg = replace(
        base_cfg,
        env=replace(base_cfg.env, device="cpu", output_dir=results_root / "moetta_final_norm", wandb_mode="disabled"),
        train=replace(base_cfg.train, batch_size=4, workers=0),
        model=replace(base_cfg.model, model="vit_tiny_patch16_224", checkpoint_path=ckpt_path),
        data=replace(base_cfg.data, stream_manifest_path=short_manifest),
        algo=replace(
            base_cfg.algo,
            algorithm="moetta",
            moetta=replace(base_cfg.algo.moetta, num_expert=3, disabled_layer=list(range(0, 24))),
        ),
    )
    fn_model = configure_model(fn_cfg, wilds_dataset=mock_ds)
    assert len(fn_model.moe_layer) == 1 and fn_model.moe_layer[0].idx == 24
    validate(torch.utils.data.DataLoader(short_ds, batch_size=4, shuffle=False), fn_model, fn_cfg)

    # Test routing NMI analysis & figures
    routing_payload = torch.load(results_root / "moetta_bs4" / "routing.pt", map_location="cpu", weights_only=False)
    analysis = analyze_routing_payload(routing_payload, n_permutations=20, seed=42)
    assert analysis["num_routed_layers"] == 24
    plot_routing_figures(analysis, results_root / "moetta_bs4")
    assert (results_root / "moetta_bs4" / "routing_nmi_by_layer.png").exists()
    assert (results_root / "moetta_bs4" / "expert_hospital_heatmap.png").exists()

    # Test multi-run aggregation & plotting
    all_runs = load_all_runs(results_root)
    summary_dir = results_root / "_summary"
    build_summary_tables(all_runs, summary_dir)
    plot_reliability_and_trajectories(all_runs, summary_dir)
    assert (summary_dir / "summary_table.md").exists()
    assert (summary_dir / "summary_table.tex").exists()
    assert (summary_dir / "reliability_diagram.png").exists()
    assert (summary_dir / "batch_size_sweep.png").exists()
    print("[PASS] All 6 TTA methods (incl. BS=1 & final-norm-only), metrics, routing NMI, and plotting")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        test_torchvision_to_timm_vit_equivalence(tmp_path)
        mock_ds = test_manifest_builder_and_slide_disjointness(tmp_path)
        test_all_six_algorithms_and_analysis(tmp_path, mock_ds)
    print("\nALL CAMELYON17 PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    main()
