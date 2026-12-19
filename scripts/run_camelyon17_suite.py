"""Resumable experiment runner for CMP784 Camelyon17-WILDS timeline milestones.

Stages correspond directly to Phase B of the project roadmap:
  - `sanity`:          No-adaptation sanity check across source models 1..3
  - `tuning`:          Hyperparameter validation sweep on `validation_indices.pt` (Model 1) + writes `selected_lrs.json`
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
import json
from pathlib import Path
import subprocess
import sys

METHODS_ALL = ("noadapt", "tent", "eata", "sar", "deyo", "moetta")
METHODS_ADAPT = ("tent", "eata", "sar", "deyo", "moetta")

LR_GRID: dict[str, list[str]] = {
    "tent": ["3e-4", "1e-3", "3e-3", "1e-2"],
    "eata": ["3e-4", "1e-3", "3e-3", "1e-2"],
    "sar": ["3e-4", "1e-3", "3e-3", "1e-2"],
    "deyo": ["1e-4", "5e-4", "1e-3"],
    "moetta": ["1e-3", "3e-3", "1e-2", "3e-2"],
}


def select_best_validation_lrs(tuning_dir: Path, write_json: bool = True) -> dict[str, str]:
    """Select best validation LR per method by highest balanced_accuracy (tie-break: lowest ECE)."""
    selected: dict[str, str] = {}
    details: dict[str, list[dict]] = {}
    if not tuning_dir.exists():
        return selected

    noadapt_val: dict[str, float] | None = None
    noadapt_path = tuning_dir / "noadapt" / "metrics.json"
    if noadapt_path.exists():
        with open(noadapt_path, "r", encoding="utf-8") as f:
            noadapt_data = json.load(f)
        na_ov = noadapt_data.get("overall", {})
        if na_ov.get("balanced_accuracy") is not None:
            noadapt_val = {
                "balanced_accuracy": float(na_ov["balanced_accuracy"]),
                "accuracy": float(na_ov["accuracy"]) if na_ov.get("accuracy") is not None else 0.0,
                "ece": float(na_ov["ece"]) if na_ov.get("ece") is not None else 1.0,
            }

    for algo, lrs in LR_GRID.items():
        candidates: list[dict] = []
        for lr in lrs:
            m_path = tuning_dir / f"{algo}_lr{lr}" / "metrics.json"
            if not m_path.exists():
                continue
            with open(m_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            overall = data.get("overall", {})
            diagnostics = data.get("diagnostics", {})
            bal_acc = overall.get("balanced_accuracy")
            ece = overall.get("ece")
            acc = overall.get("accuracy")
            if bal_acc is None:
                continue
            candidates.append(
                {
                    "lr": lr,
                    "balanced_accuracy": float(bal_acc),
                    "accuracy": float(acc) if acc is not None else 0.0,
                    "ece": float(ece) if ece is not None else 1.0,
                    "active_sample_fraction": diagnostics.get("active_sample_fraction"),
                    "param_delta_rel_norm": diagnostics.get("param_delta_rel_norm"),
                }
            )
        if candidates:
            candidates.sort(key=lambda c: (c["balanced_accuracy"], -c["ece"]), reverse=True)
            best = candidates[0]
            selected[algo] = best["lr"]
            details[algo] = candidates
            if noadapt_val is not None and best["balanced_accuracy"] < noadapt_val["balanced_accuracy"]:
                print(
                    f"[WARN] Best validation balanced_accuracy for `{algo}` "
                    f"(lr={best['lr']}: {best['balanced_accuracy']*100:.2f}%) is below "
                    f"`noadapt` ({noadapt_val['balanced_accuracy']*100:.2f}%)."
                )

    if write_json and selected:
        tuning_dir.mkdir(parents=True, exist_ok=True)
        out_file = tuning_dir / "selected_lrs.json"
        payload: dict = {"selected_lrs": selected, "trials": details}
        if noadapt_val is not None:
            payload["noadapt_validation"] = noadapt_val
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return selected


def load_tuned_lrs(results_dir: Path, use_default_lrs: bool = False) -> dict[str, str]:
    if use_default_lrs:
        return {}
    tuning_dir = results_dir / "step1_tuning"
    saved_file = tuning_dir / "selected_lrs.json"
    if saved_file.exists():
        with open(saved_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "selected_lrs" in payload:
            return {str(k): str(v) for k, v in payload["selected_lrs"].items()}
    return select_best_validation_lrs(tuning_dir, write_json=False)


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
    tuned_lrs: dict[str, str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> None:
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists() and not overwrite:
        print(f"[SKIP] Completed run found: {metrics_file}")
        return

    merged_extra = list(extra_args) if extra_args else []
    lr_flag = f"--algo.{algorithm}.lr"
    if (
        tuned_lrs
        and algorithm in tuned_lrs
        and lr_flag not in merged_extra
    ):
        merged_extra = [lr_flag, tuned_lrs[algorithm], *merged_extra]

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
    if merged_extra:
        cmd.extend(merged_extra)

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
    parser.add_argument(
        "--use-default-lrs",
        action="store_true",
        help="Ignore step1_tuning/selected_lrs.json and use config.py default learning rates.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable
    ckpt1 = resolve_checkpoint(args.checkpoints_dir, 1)
    seeds_full = [42] if args.fast_cut else [42, 123, 999]
    tuned_lrs = (
        {}
        if args.stage in ("sanity", "tuning")
        else load_tuned_lrs(args.results_dir, use_default_lrs=args.use_default_lrs)
    )
    if tuned_lrs:
        print(f"[INFO] Active validation-tuned learning rates: {tuned_lrs}")
    elif args.stage not in ("sanity", "tuning"):
        print("[INFO] No step1_tuning/selected_lrs.json found; falling back to config.py default LRs.")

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
        tuning_dir = args.results_dir / "step1_tuning"
        run_job(
            repo_root,
            py,
            tuning_dir / "noadapt",
            args.data_root,
            ckpt1,
            val_manifest,
            "noadapt",
            batch_size=args.batch_size,
            seed=42,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        for algo, lrs in LR_GRID.items():
            for lr in lrs:
                run_job(
                    repo_root,
                    py,
                    tuning_dir / f"{algo}_lr{lr}",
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
        if not args.dry_run:
            selected = select_best_validation_lrs(tuning_dir, write_json=True)
            print(f"[TUNING COMPLETE] Selected best validation LRs -> {tuning_dir / 'selected_lrs.json'}:")
            print(json.dumps(selected, indent=2))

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
                    tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                        tuned_lrs=tuned_lrs,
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
                        tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                    tuned_lrs=tuned_lrs,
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
                        tuned_lrs=tuned_lrs,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                    )


if __name__ == "__main__":
    main()
