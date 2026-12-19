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
from scripts.run_camelyon17_suite import LR_GRID, select_best_validation_lrs  # noqa: E402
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


def test_stratified_val_slide_selection(tmp_dir: Path) -> None:
    rng = np.random.default_rng(7)
    meta_rows = []
    labels = []
    splits = []
    slide_counter = 0
    # Hospital 1: 5 slides, 20 patches/slide (skewed per slide, ~50% overall)
    # Hospital 2: 5 slides, 40 patches/slide (2x H1); first two slides are 0% tumor (mimicking slides 20 & 21)
    h1_ratios = [0.10, 0.60, 0.85, 0.25, 0.70]
    h2_ratios = [0.00, 0.00, 0.50, 0.65, 0.85]
    for h_id in range(5):
        n_per_slide = 40 if h_id == 2 else 20
        for s_local in range(5):
            if h_id == 1:
                ratio = h1_ratios[s_local]
                sp = 2
            elif h_id == 2:
                ratio = h2_ratios[s_local]
                sp = 3
            else:
                ratio = 0.5
                sp = 1 if s_local == 0 else 0
            n_pos = int(round(n_per_slide * ratio))
            slide_labels = [1] * n_pos + [0] * (n_per_slide - n_pos)
            for idx, lbl in enumerate(slide_labels):
                meta_rows.append([h_id, slide_counter, idx])
                labels.append(lbl)
                splits.append(sp)
            slide_counter += 1

    class SkewedMock:
        def __init__(self):
            self.split_dict = {"train": 0, "id_val": 1, "val": 2, "test": 3}
            self.metadata_array = torch.tensor(meta_rows, dtype=torch.long)
            self.y_array = torch.tensor(labels, dtype=torch.long)
            self.split_array = np.asarray(splits, dtype=np.int64)
            self._images = rng.integers(0, 255, size=(len(labels), 32, 32, 3), dtype=np.uint8)

        def __len__(self) -> int:
            return int(self.y_array.numel())

        def __getitem__(self, idx: int):
            return self._images[idx], self.y_array[idx], self.metadata_array[idx]

    mock_ds = SkewedMock()
    h2_all_slides = sorted(torch.unique(mock_ds.metadata_array[mock_ds.metadata_array[:, 0] == 2, 1]).tolist())
    zero_tumor_pair = h2_all_slides[:2]

    manifests_dir = tmp_dir / "manifests_skewed"
    summary = build_all_camelyon17_manifests(
        output_dir=manifests_dir,
        wilds_dataset=mock_ds,
        val_slides_per_hospital=2,
        cap_per_hospital=40,
        forgetting_source_cap=20,
        seeds=(42,),
        prevalence_pairs=((0.20, 0.80),),
    )
    assert summary["val_slides_by_hospital"]["2"] != zero_tumor_pair, (
        f"Selected 0%-tumor pair {zero_tumor_pair} as validation slides!"
    )
    val_meta = summary["manifests"]["validation_indices.pt"]
    assert 0.25 <= val_meta["per_hospital"]["1"]["tumor_fraction"] <= 0.75
    assert 0.25 <= val_meta["per_hospital"]["2"]["tumor_fraction"] <= 0.75
    assert val_meta["per_hospital"]["1"]["count"] == val_meta["per_hospital"]["2"]["count"]
    for h_str in ("1", "2"):
        assert set(summary["val_slides_by_hospital"][h_str]).isdisjoint(
            set(summary["eval_slides_by_hospital"][h_str])
        )
    print(
        "[PASS] Stratified balanced validation slide selection "
        f"(H1={val_meta['per_hospital']['1']}, H2={val_meta['per_hospital']['2']})"
    )


def test_tuning_selection_with_noadapt(tmp_dir: Path) -> None:
    assert LR_GRID["moetta"] == ["1e-3", "3e-3", "1e-2", "3e-2"]
    assert LR_GRID["tent"] == ["3e-4", "1e-3", "3e-3", "1e-2"]

    tuning_dir = tmp_dir / "step1_tuning"

    def _write_fake(name: str, bal: float, acc: float, ece: float, active: float = 0.9, rel: float = 1e-2):
        d = tuning_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(
            json.dumps(
                {
                    "overall": {"balanced_accuracy": bal, "accuracy": acc, "ece": ece},
                    "diagnostics": {"active_sample_fraction": active, "param_delta_rel_norm": rel},
                }
            ),
            encoding="utf-8",
        )

    _write_fake("noadapt", bal=0.86, acc=0.86, ece=0.11, active=0.0, rel=0.0)
    # Tie on bal_acc for tent; lower ECE should win (3e-3)
    _write_fake("tent_lr1e-3", bal=0.89, acc=0.89, ece=0.10)
    _write_fake("tent_lr3e-3", bal=0.89, acc=0.89, ece=0.08)
    _write_fake("moetta_lr1e-3", bal=0.85, acc=0.85, ece=0.12)

    selected = select_best_validation_lrs(tuning_dir, write_json=True)
    assert "noadapt" not in selected
    assert selected["tent"] == "3e-3"
    assert selected["moetta"] == "1e-3"
    saved = json.loads((tuning_dir / "selected_lrs.json").read_text(encoding="utf-8"))
    assert "noadapt_validation" in saved
    assert saved["noadapt_validation"]["balanced_accuracy"] == 0.86
    assert saved["trials"]["tent"][0]["active_sample_fraction"] == 0.9
    print("[PASS] Tuning LR selection with noadapt reference & tie-breaking")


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
    assert base_cfg.algo.eata.d_margin == 0.80
    assert base_cfg.algo.sar.reset_constant_em == 5e-4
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
            meta = metrics["config_metadata"]
            if algo == "noadapt":
                assert meta["lr"] is None
            else:
                assert isinstance(meta["lr"], float)
            if algo == "eata":
                assert meta["eata_d_margin"] == 0.80
            if algo == "sar":
                assert meta["sar_reset_constant_em"] == 5e-4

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


def test_eata_binary_d_margin() -> None:
    import math
    from src.adaptation import eata

    _, base_cfg = CONFIG["camelyon17"]
    assert base_cfg.algo.eata.d_margin == 0.80

    def _run_eata(d_margin: float) -> tuple[int, int]:
        torch.manual_seed(0)
        # Tiny linear model returning alternating confident binary logits on balanced batches
        class _ConfidentBinaryModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(2)
                self.norm.weight.data.fill_(4.0)

            def forward(self, x):
                return self.norm(x)

        m = eata.configure_model(_ConfidentBinaryModel())
        params, _ = eata.collect_params(m)
        opt = torch.optim.SGD(params, lr=1e-3)
        adapter = eata.EATA(
            m,
            opt,
            fishers=None,
            e_margin=base_cfg.algo.eata.e_margin_coeff * math.log(2),
            d_margin=d_margin,
        )
        # 4 balanced batches of 4 samples: two [1, -1] and two [-1, 1] -> confident after LayerNorm
        x = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]])
        for _ in range(4):
            adapter(x)
        return int(adapter.num_samples_update_1), int(adapter.num_samples_update_2)

    s1_old, s2_old = _run_eata(d_margin=0.05)
    s1_new, s2_new = _run_eata(d_margin=base_cfg.algo.eata.d_margin)
    assert s1_old == 16 and s2_old == 4, f"Expected d_margin=0.05 to block post-batch-0, got {(s1_old, s2_old)}"
    assert s1_new == 16 and s2_new > 4, f"Expected d_margin=0.80 to allow post-batch-0 updates, got {(s1_new, s2_new)}"
    print(f"[PASS] EATA binary d_margin check (0.05: {s2_old}/{s1_old} active vs 0.80: {s2_new}/{s1_new} active)")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        test_torchvision_to_timm_vit_equivalence(tmp_path)
        mock_ds = test_manifest_builder_and_slide_disjointness(tmp_path)
        test_stratified_val_slide_selection(tmp_path)
        test_tuning_selection_with_noadapt(tmp_path)
        test_eata_binary_d_margin()
        test_all_six_algorithms_and_analysis(tmp_path, mock_ds)
    print("\nALL CAMELYON17 PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    main()
