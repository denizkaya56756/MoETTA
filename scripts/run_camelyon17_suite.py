"""Resumable experiment runner for CMP784 Camelyon17-WILDS timeline milestones.

Stages correspond directly to Phase B of the project roadmap:
  - `sanity`:          No-adaptation sanity check across source models 1..3
  - `tuning`:          Hyperparameter validation sweep on `validation_indices.pt` (Model 1)
  - `single_hospital`: Single-hospital unmixed reference streams (Hosp. 1 alone, Hosp. 2 alone)
  - `main_model1`:     Main mixed-stream comparison (`noadapt,tent,eata,sar,deyo,moetta` x 3 seeds on Model 1)
  - `main_models23`:   Source-model variance runs (all 6 methods x seed 42 on Models 2 & 3)
  - `forgetting`:      `potpourri+` forgetting streams with inserted `id_val` source patches
  - `batch_sweep`:     Small batch-size sweep (`BS in {1, 4, 8, 16, 32}`)
  - `prevalence`:      Synthetic tumor-prevalence shifted streams (`20/80`, `80/20`, `10/90`, `90/10`)
  - `ablations`:       MoETTA ablations (`num_expert`, `lb_coeff`, routed LayerNorm subset, hospital-grouped order)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

METHODS_ALL = ("noadapt", "tent", "eata", "sar", "deyo", "moetta")
METHODS_ADAPT = ("tent", "eata", "sar", "deyo", "moetta")


def run_job(
    repo_root: Path,
    python_exe: str,
    run_dir: Path,
    data_root: Path,
    checkpoint: Path,
    manifest: Path,
    algorithm: str,
    batch_size: int = 32,
    seed: int = 42,
    extra_args: list[str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> None:
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists() and not overwrite:
        print(f"[SKIP] Completed run found: {metrics_file}")
        return

    cmd = [
        python_exe,
        str(repo_root / "main.py"),
        "camelyon17",
        "--env.camelyon17_data_path",
        str(data_root),
        "--env.output_dir",
        str(run_dir),
        "--model.checkpoint_path",
        str(checkpoint),
        "--data.stream_manifest_path",
        str(manifest),
        "--algo.algorithm",
        algorithm,
        "--train.batch_size",
        str(batch_size),
        "--train.seed",
        str(seed),
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(f"[RUN] {' '.join(cmd)}")
    if not dry_run:
        subprocess.run(cmd, cwd=repo_root, check=True)


def resolve_checkpoint(checkpoints_dir: Path, model_idx: int) -> Path:
    model_folder = checkpoints_dir / f"source_model_{model_idx}"
    for candidate in ("best_source_model_timm.pth", "best_source_model.pth"):
        p = model_folder / candidate
        if p.exists():
            return p
    return model_folder / "best_source_model.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "sanity",
            "tuning",
            "single_hospital",
            "main_model1",
            "main_models23",
            "forgetting",
            "batch_sweep",
            "prevalence",
            "ablations",
        ],
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Camelyon17 root dir (containing camelyon17_v1.0).")
    parser.add_argument("--manifests-dir", type=Path, required=True, help="Folder containing .pt stream manifests.")
    parser.add_argument("--checkpoints-dir", type=Path, required=True, help="Folder containing source_model_{1,2,3}/.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Output root directory for run artifacts.")
    parser.add_argument("--batch-size", type=int, default=32, help="Default batch size for standard runs (32 or 64).")
    parser.add_argument(
        "--fast-cut",
        action="store_true",
        help="Apply proposal budget cut order: shorten batch-size sweep to {1,4,16,32} x 1 seed and ablations to 1 seed.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable
    ckpt1 = resolve_checkpoint(args.checkpoints_dir, 1)
    seeds_full = [42] if args.fast_cut else [42, 123, 999]

    if args.stage == "sanity":
        manifest = args.manifests_dir / "evaluation_stream_seed_42.pt"
        for m_idx in (1, 2, 3):
            ckpt = resolve_checkpoint(args.checkpoints_dir, m_idx)
            run_job(
                repo_root,
                py,
                args.results_dir / "step1_sanity" / f"model{m_idx}_noadapt_seed42",
                args.data_root,
                ckpt,
                manifest,
                "noadapt",
                batch_size=args.batch_size,
                seed=42,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    elif args.stage == "tuning":
        val_manifest = args.manifests_dir / "validation_indices.pt"
        lr_grid = {
            "tent": ["1e-4", "5e-4", "1e-3"],
            "eata": ["1e-4", "5e-4", "1e-3"],
            "sar": ["1e-4", "5e-4", "1e-3"],
            "deyo": ["5e-5", "1e-4", "5e-4"],
            "moetta": ["3e-4", "1e-3", "3e-3"],
        }
        for algo, lrs in lr_grid.items():
            for lr in lrs:
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step1_tuning" / f"{algo}_lr{lr}",
                    args.data_root,
                    ckpt1,
                    val_manifest,
                    algo,
                    batch_size=args.batch_size,
                    seed=42,
                    extra_args=[f"--algo.{algo}.lr", lr],
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "single_hospital":
        for h_id in (1, 2):
            manifest = args.manifests_dir / f"single_hospital_{h_id}_seed_42.pt"
            for algo in METHODS_ALL:
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step1_single_hospital" / f"hosp{h_id}_{algo}_seed42",
                    args.data_root,
                    ckpt1,
                    manifest,
                    algo,
                    batch_size=args.batch_size,
                    seed=42,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "main_model1":
        # Main comparison is NEVER cut per proposal rule
        for seed in (42, 123, 999):
            manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            for algo in METHODS_ALL:
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step2_main_comparison" / f"model1_{algo}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    manifest,
                    algo,
                    batch_size=args.batch_size,
                    seed=seed,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "main_models23":
        manifest = args.manifests_dir / "evaluation_stream_seed_42.pt"
        for m_idx in (2, 3):
            ckpt = resolve_checkpoint(args.checkpoints_dir, m_idx)
            for algo in METHODS_ALL:
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step2_main_comparison" / f"model{m_idx}_{algo}_seed42",
                    args.data_root,
                    ckpt,
                    manifest,
                    algo,
                    batch_size=args.batch_size,
                    seed=42,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "forgetting":
        for seed in seeds_full:
            manifest = args.manifests_dir / f"forgetting_stream_seed_{seed}.pt"
            for algo in METHODS_ALL:
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step3_forgetting" / f"model1_{algo}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    manifest,
                    algo,
                    batch_size=args.batch_size,
                    seed=seed,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "batch_sweep":
        bs_list = [1, 4, 16, 32] if args.fast_cut else [1, 4, 8, 16, 32]
        for seed in seeds_full:
            manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            for bs in bs_list:
                for algo in METHODS_ADAPT:
                    run_job(
                        repo_root,
                        py,
                        args.results_dir / "step3_batch_sweep" / f"bs{bs}_{algo}_seed{seed}",
                        args.data_root,
                        ckpt1,
                        manifest,
                        algo,
                        batch_size=bs,
                        seed=seed,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                    )

    elif args.stage == "prevalence":
        tags = ["h1_20_h2_80", "h1_80_h2_20", "h1_10_h2_90", "h1_90_h2_10"]
        for seed in seeds_full:
            for tag in tags:
                manifest = args.manifests_dir / f"prevalence_{tag}_seed_{seed}.pt"
                for algo in METHODS_ALL:
                    run_job(
                        repo_root,
                        py,
                        args.results_dir / "step4_prevalence" / f"{tag}_{algo}_seed{seed}",
                        args.data_root,
                        ckpt1,
                        manifest,
                        algo,
                        batch_size=args.batch_size,
                        seed=seed,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                    )

    elif args.stage == "ablations":
        for seed in seeds_full:
            mixed_manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            # 1. Number of experts
            for k in (2, 4, 9, 16):
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"experts_{k}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    mixed_manifest,
                    "moetta",
                    batch_size=args.batch_size,
                    seed=seed,
                    extra_args=["--algo.moetta.num_expert", str(k)],
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            # 2. Load-balancing weight
            for lb in ("0.0", "0.05", "0.2", "1.0"):
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"lb_{lb}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    mixed_manifest,
                    "moetta",
                    batch_size=args.batch_size,
                    seed=seed,
                    extra_args=["--algo.moetta.lb_coeff", lb],
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            # 3. Routed LayerNorm subsets (early 1..12, late 13..24, final-norm-only 24)
            layer_variants = {
                "early_blocks_only": ["--algo.moetta.disabled_layer", "13-24"],
                "late_blocks_only": ["--algo.moetta.disabled_layer", "0-12"],
                "final_norm_only_moe": ["--algo.moetta.disabled_layer", "0-23"],
                "final_norm_only_ln": [
                    "--algo.moetta.disabled_layer",
                    "0-23",
                    "--algo.moetta.normal_layer",
                    "24",
                ],
            }
            for v_name, v_args in layer_variants.items():
                run_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"layers_{v_name}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    mixed_manifest,
                    "moetta",
                    batch_size=args.batch_size,
                    seed=seed,
                    extra_args=v_args,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            # 4. Hospital-grouped sequential stream order vs interleaved
            for order_tag in ("h1_then_h2", "h2_then_h1"):
                grouped_manifest = args.manifests_dir / f"hospital_grouped_{order_tag}_seed_{seed}.pt"
                for algo in ("tent", "eata", "sar", "deyo", "moetta"):
                    run_job(
                        repo_root,
                        py,
                        args.results_dir / "step4_ablations" / f"grouped_{order_tag}_{algo}_seed{seed}",
                        args.data_root,
                        ckpt1,
                        grouped_manifest,
                        algo,
                        batch_size=args.batch_size,
                        seed=seed,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                    )


if __name__ == "__main__":
    main()
