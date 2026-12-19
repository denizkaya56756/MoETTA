"""Dedicated resumable experiment runner for FreDA on Camelyon17-WILDS (`feat/add-freda-experiments`).

Keeps existing `run_camelyon17_suite.py` and existing `camelyon17_v2` outputs untouched while evaluating FreDA
across the exact same regenerated `manifests_v2` streams:
  - `tuning`:          Validation sweep over `lr in {5e-5, 1e-4, 5e-4} x n_clusters in {2, 4}` -> `selected_freda.json`
  - `single_hospital`: Unmixed Hospital 1 and Hospital 2 streams (seed 42, Model 1)
  - `main_model1`:     Main mixed-stream evaluation across seeds `42, 123, 999` on Model 1 (never cut)
  - `main_models23`:   Source-checkpoint variance on Models 2 & 3 (seed 42)
  - `forgetting`:      `potpourri+` 45k target + `id_val` source stream
  - `batch_sweep`:     Small-batch sweep (`BS in {1, 4, 8, 16, 32}`)
  - `prevalence`:      Asymmetric tumor-prevalence streams (`20/80`, `80/20`, `10/90`, `90/10`)
  - `ablations`:       FreDA ablations (`n_clusters`, `comm_interval`, w/o Fourier aug, `d_margin`, grouped order)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

FREDA_LR_GRID = ("5e-5", "1e-4", "5e-4")
FREDA_CLUSTER_GRID = (2, 4)


def select_best_freda_config(tuning_dir: Path, write_json: bool = True) -> dict:
    """Select best validation (lr, n_clusters) by highest balanced_accuracy (tie-break: lowest ECE)."""
    candidates: list[dict] = []
    if tuning_dir.exists():
        for k in FREDA_CLUSTER_GRID:
            for lr in FREDA_LR_GRID:
                m_path = tuning_dir / f"freda_k{k}_lr{lr}" / "metrics.json"
                if not m_path.exists():
                    continue
                with open(m_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                ov = data.get("overall", {})
                bal_acc = ov.get("balanced_accuracy")
                acc = ov.get("accuracy")
                ece = ov.get("ece")
                if bal_acc is None:
                    continue
                candidates.append(
                    {
                        "lr": lr,
                        "n_clusters": k,
                        "balanced_accuracy": float(bal_acc),
                        "accuracy": float(acc) if acc is not None else 0.0,
                        "ece": float(ece) if ece is not None else 1.0,
                    }
                )

    if not candidates:
        return {}

    candidates.sort(key=lambda c: (c["balanced_accuracy"], -c["ece"]), reverse=True)
    best = {"lr": candidates[0]["lr"], "n_clusters": candidates[0]["n_clusters"]}
    payload = {"selected": best, "trials": candidates}
    if write_json:
        tuning_dir.mkdir(parents=True, exist_ok=True)
        with open(tuning_dir / "selected_freda.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return best


def load_tuned_freda(results_dir: Path, use_defaults: bool = False) -> dict:
    if use_defaults:
        return {}
    tuning_dir = results_dir / "step1_tuning"
    saved = tuning_dir / "selected_freda.json"
    if saved.exists():
        with open(saved, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "selected" in payload:
            return payload["selected"]
    return select_best_freda_config(tuning_dir, write_json=False)


def resolve_checkpoint(checkpoints_dir: Path, model_idx: int) -> Path:
    model_folder = checkpoints_dir / f"source_model_{model_idx}"
    for candidate in ("best_source_model_timm.pth", "best_source_model.pth"):
        p = model_folder / candidate
        if p.exists():
            return p
    return model_folder / "best_source_model.pth"


def run_freda_job(
    repo_root: Path,
    python_exe: str,
    run_dir: Path,
    data_root: Path,
    checkpoint: Path,
    manifest: Path,
    batch_size: int = 32,
    seed: int = 42,
    extra_args: list[str] | None = None,
    tuned: dict | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> None:
    metrics_file = run_dir / "metrics.json"
    if metrics_file.exists() and not overwrite:
        print(f"[SKIP] Completed run found: {metrics_file}")
        return

    merged_extra = list(extra_args) if extra_args else []
    if tuned:
        if "lr" in tuned and "--algo.freda.lr" not in merged_extra:
            merged_extra = ["--algo.freda.lr", str(tuned["lr"]), *merged_extra]
        if "n_clusters" in tuned and "--algo.freda.n_clusters" not in merged_extra:
            merged_extra = ["--algo.freda.n_clusters", str(tuned["n_clusters"]), *merged_extra]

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
        "freda",
        "--train.batch_size",
        str(batch_size),
        "--train.seed",
        str(seed),
        *merged_extra,
    ]
    print(f"[RUN] {' '.join(cmd)}")
    if not dry_run:
        subprocess.run(cmd, cwd=repo_root, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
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
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast-cut", action="store_true")
    parser.add_argument("--use-default-hparams", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable
    ckpt1 = resolve_checkpoint(args.checkpoints_dir, 1)
    seeds_full = [42] if args.fast_cut else [42, 123, 999]
    tuned = {} if args.stage == "tuning" else load_tuned_freda(args.results_dir, use_defaults=args.use_default_hparams)
    if tuned:
        print(f"[INFO] Active validation-tuned FreDA config: {tuned}")
    elif args.stage != "tuning":
        print("[INFO] No step1_tuning/selected_freda.json found; using camelyon17 FreDA defaults (lr=1e-4, n_clusters=4).")

    if args.stage == "tuning":
        val_manifest = args.manifests_dir / "validation_indices.pt"
        tuning_dir = args.results_dir / "step1_tuning"
        for k in FREDA_CLUSTER_GRID:
            for lr in FREDA_LR_GRID:
                run_freda_job(
                    repo_root,
                    py,
                    tuning_dir / f"freda_k{k}_lr{lr}",
                    args.data_root,
                    ckpt1,
                    val_manifest,
                    batch_size=args.batch_size,
                    seed=42,
                    extra_args=["--algo.freda.n_clusters", str(k), "--algo.freda.lr", lr],
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
        if not args.dry_run:
            selected = select_best_freda_config(tuning_dir, write_json=True)
            print(f"[FREDA TUNING COMPLETE] Selected -> {tuning_dir / 'selected_freda.json'}: {selected}")

    elif args.stage == "single_hospital":
        for h_id in (1, 2):
            manifest = args.manifests_dir / f"single_hospital_{h_id}_seed_42.pt"
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step1_single_hospital" / f"hosp{h_id}_freda_seed42",
                args.data_root,
                ckpt1,
                manifest,
                batch_size=args.batch_size,
                seed=42,
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    elif args.stage == "main_model1":
        for seed in (42, 123, 999):
            manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step2_main_comparison" / f"model1_freda_seed{seed}",
                args.data_root,
                ckpt1,
                manifest,
                batch_size=args.batch_size,
                seed=seed,
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    elif args.stage == "main_models23":
        manifest = args.manifests_dir / "evaluation_stream_seed_42.pt"
        for m_idx in (2, 3):
            ckpt = resolve_checkpoint(args.checkpoints_dir, m_idx)
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step2_main_comparison" / f"model{m_idx}_freda_seed42",
                args.data_root,
                ckpt,
                manifest,
                batch_size=args.batch_size,
                seed=42,
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    elif args.stage == "forgetting":
        for seed in seeds_full:
            manifest = args.manifests_dir / f"forgetting_stream_seed_{seed}.pt"
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step3_forgetting" / f"model1_freda_seed{seed}",
                args.data_root,
                ckpt1,
                manifest,
                batch_size=args.batch_size,
                seed=seed,
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    elif args.stage == "batch_sweep":
        bs_list = [1, 4, 16, 32] if args.fast_cut else [1, 4, 8, 16, 32]
        for seed in seeds_full:
            manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            for bs in bs_list:
                run_freda_job(
                    repo_root,
                    py,
                    args.results_dir / "step3_batch_sweep" / f"bs{bs}_freda_seed{seed}",
                    args.data_root,
                    ckpt1,
                    manifest,
                    batch_size=bs,
                    seed=seed,
                    tuned=tuned,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "prevalence":
        tags = ["h1_20_h2_80", "h1_80_h2_20", "h1_10_h2_90", "h1_90_h2_10"]
        for seed in seeds_full:
            for tag in tags:
                manifest = args.manifests_dir / f"prevalence_{tag}_seed_{seed}.pt"
                run_freda_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_prevalence" / f"{tag}_freda_seed{seed}",
                    args.data_root,
                    ckpt1,
                    manifest,
                    batch_size=args.batch_size,
                    seed=seed,
                    tuned=tuned,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )

    elif args.stage == "ablations":
        for seed in seeds_full:
            mixed_manifest = args.manifests_dir / f"evaluation_stream_seed_{seed}.pt"
            # 1. Cluster count K
            for k in (2, 4, 8):
                run_freda_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"freda_clusters_{k}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    mixed_manifest,
                    batch_size=args.batch_size,
                    seed=seed,
                    extra_args=["--algo.freda.n_clusters", str(k)],
                    tuned=tuned,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            # 2. Global communication interval f
            for comm in (1, 10, 50):
                run_freda_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"freda_comm_{comm}_seed{seed}",
                    args.data_root,
                    ckpt1,
                    mixed_manifest,
                    batch_size=args.batch_size,
                    seed=seed,
                    extra_args=["--algo.freda.comm_interval", str(comm)],
                    tuned=tuned,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
            # 3. Without Fourier amplitude augmentation (aug_weight=0.0)
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step4_ablations" / f"freda_no_fourier_aug_seed{seed}",
                args.data_root,
                ckpt1,
                mixed_manifest,
                batch_size=args.batch_size,
                seed=seed,
                extra_args=["--algo.freda.aug_weight", "0.0"],
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            # 4. ImageNet cosine redundancy margin d_margin=0.05 vs binary 0.85
            run_freda_job(
                repo_root,
                py,
                args.results_dir / "step4_ablations" / f"freda_dmargin_0.05_seed{seed}",
                args.data_root,
                ckpt1,
                mixed_manifest,
                batch_size=args.batch_size,
                seed=seed,
                extra_args=["--algo.freda.d_margin", "0.05"],
                tuned=tuned,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            # 5. Hospital-grouped sequential order
            for order_tag in ("h1_then_h2", "h2_then_h1"):
                grouped_manifest = args.manifests_dir / f"hospital_grouped_{order_tag}_seed_{seed}.pt"
                run_freda_job(
                    repo_root,
                    py,
                    args.results_dir / "step4_ablations" / f"grouped_{order_tag}_freda_seed{seed}",
                    args.data_root,
                    ckpt1,
                    grouped_manifest,
                    batch_size=args.batch_size,
                    seed=seed,
                    tuned=tuned,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )


if __name__ == "__main__":
    main()
