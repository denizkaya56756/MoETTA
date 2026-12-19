"""End-to-end verification test for FreDA on Camelyon17-WILDS (BS=4, BS=1, communication, NMI export & multi-dir plotting)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

import timm
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import CONFIG  # noqa: E402
from scripts.aggregate_and_plot import build_summary_tables, load_all_runs, plot_reliability_and_trajectories  # noqa: E402
from scripts.analyze_routing import analyze_routing_payload, plot_routing_figures  # noqa: E402
from src.dataset.camelyon17 import Camelyon17StreamDataset, build_all_camelyon17_manifests  # noqa: E402
from src.pipeline import configure_model, validate  # noqa: E402
from tests.test_camelyon17_pipeline import SyntheticWildsCamelyon17  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mock_ds = SyntheticWildsCamelyon17()

        manifests_dir = tmp_path / "manifests"
        build_all_camelyon17_manifests(
            output_dir=manifests_dir,
            wilds_dataset=mock_ds,
            val_slides_per_hospital=1,
            cap_per_hospital=8,
            forgetting_source_cap=8,
            seeds=(42,),
        )
        eval_manifest = manifests_dir / "evaluation_stream_seed_42.pt"

        tiny_ckpt = tmp_path / "tiny_vit.pth"
        tiny_model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=2)
        torch.save({"model_state_dict": tiny_model.state_dict(), "epoch": 1, "seed": 42}, tiny_ckpt)

        _, base_cam_cfg = CONFIG["camelyon17"]
        stream_ds = Camelyon17StreamDataset(
            root_dir=tmp_path,
            manifest_path=eval_manifest,
            wilds_dataset=mock_ds,
            image_size=224,
        )

        # 1. Test FreDA standard batch (BS=4, K=3, comm_interval=2 so periodic global sync triggers!)
        freda_root = tmp_path / "results_freda" / "step2_main_comparison"
        for tag, bs, comm, aug_w in [
            ("model1_freda_seed42", 4, 2, 0.5),
            ("model1_freda_bs1_seed42", 1, 4, 0.5),
            ("model1_freda_noaug_seed42", 4, 2, 0.0),
        ]:
            run_dir = freda_root / tag
            cfg = replace(
                base_cam_cfg,
                env=replace(
                    base_cam_cfg.env,
                    device="cpu",
                    output_dir=run_dir,
                    wandb_mode="disabled",
                ),
                train=replace(base_cam_cfg.train, batch_size=bs, workers=0, seed=42),
                model=replace(
                    base_cam_cfg.model,
                    model="vit_tiny_patch16_224",
                    checkpoint_path=tiny_ckpt,
                ),
                data=replace(base_cam_cfg.data, stream_manifest_path=eval_manifest, trajectory_window=8),
                algo=replace(
                    base_cam_cfg.algo,
                    algorithm="freda",
                    freda=replace(
                        base_cam_cfg.algo.freda,
                        n_clusters=3,
                        comm_interval=comm,
                        aug_weight=aug_w,
                        kmeans_size=16,
                    ),
                ),
            )
            loader = torch.utils.data.DataLoader(stream_ds, batch_size=bs, shuffle=False, num_workers=0)
            adapted = configure_model(cfg, wilds_dataset=mock_ds)
            acc = validate(loader, adapted, cfg)
            assert 0.0 <= acc <= 1.0

            metrics_file = run_dir / "metrics.json"
            routing_file = run_dir / "routing.pt"
            assert metrics_file.exists(), f"Missing metrics.json for {tag}"
            assert routing_file.exists(), f"Missing FreDA routing.pt for {tag}"

            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            assert m["config_metadata"]["algorithm"] == "freda"
            assert m["config_metadata"]["freda_n_clusters"] == 3

            payload = torch.load(routing_file, map_location="cpu", weights_only=False)
            assert payload["method"] == "freda_fourier_kmeans"
            assert payload["selected_experts"].shape == (16, 1)
            analysis = analyze_routing_payload(payload, n_permutations=10, seed=42)
            assert len(analysis["per_layer"]) == 1
            plot_routing_figures(analysis, run_dir)
            assert (run_dir / "routing_nmi_by_layer.png").exists()
            assert (run_dir / "expert_hospital_heatmap.png").exists()

        # 2. Test multi-directory aggregation (merging baseline run + FreDA runs)
        base_root = tmp_path / "results_v2" / "step2_main_comparison" / "model1_noadapt_seed42"
        cfg_no = replace(
            base_cam_cfg,
            env=replace(base_cam_cfg.env, device="cpu", output_dir=base_root, wandb_mode="disabled"),
            train=replace(base_cam_cfg.train, batch_size=4, workers=0, seed=42),
            model=replace(base_cam_cfg.model, model="vit_tiny_patch16_224", checkpoint_path=tiny_ckpt),
            data=replace(base_cam_cfg.data, stream_manifest_path=eval_manifest, trajectory_window=8),
            algo=replace(base_cam_cfg.algo, algorithm="noadapt"),
        )
        loader4 = torch.utils.data.DataLoader(stream_ds, batch_size=4, shuffle=False, num_workers=0)
        validate(loader4, configure_model(cfg_no, wilds_dataset=mock_ds), cfg_no)

        combined_runs = load_all_runs(tmp_path / "results_v2") + load_all_runs(tmp_path / "results_freda")
        out_summary = tmp_path / "combined_summary"
        agg = build_summary_tables(combined_runs, out_summary)
        assert "freda_bs4" in agg and "noadapt_bs4" in agg
        plot_reliability_and_trajectories(combined_runs, out_summary)
        assert (out_summary / "reliability_diagram.png").exists()

    print("[PASS] FreDA BS=4, BS=1, w/o-aug, global communication, Fourier-cluster NMI, and multi-dir aggregation!")


if __name__ == "__main__":
    main()
