"""Diagnostic runner for Camelyon17-WILDS TTA active-sample fraction, ||Δθ||/||θ||, tuning split audit, and higher-LR checks.

Writes all outputs to a separate `--results-dir` (e.g. `MoETTA_Project/results/camelyon17_diagnostics`)
so existing `camelyon17_v2` outputs are never modified.

Stages:
  - `audit`:        Check 2 — Print class/hospital balance from `manifests_summary.json` + run `noadapt` on `validation_indices.pt`
  - `baseline_diag`: Check 1 — Measure `active_sample_fraction` and `||Δθ||/||θ||` at the original tuned LRs on `evaluation_stream_seed_42.pt`
  - `unblock_lr`:   Checks 1b & 3 — Test `eata` with binary-compatible `d_margin=0.85` and higher LRs for `tent`, `sar`, and `moetta`
                    (compensating for `~1/K` per-expert gradient scaling in MoETTA) on `evaluation_stream_seed_42.pt`
  - `all`:          Run all three stages in order and print the combined Markdown summary table
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def resolve_checkpoint(checkpoints_dir: Path, model_idx: int = 1) -> Path:
    model_folder = checkpoints_dir / f"source_model_{model_idx}"
    for candidate in ("best_source_model_timm.pth", "best_source_model.pth"):
        p = model_folder / candidate
        if p.exists():
            return p
    return model_folder / "best_source_model.pth"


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


def print_manifest_audit(manifests_dir: Path) -> None:
    summary_file = manifests_dir / "manifests_summary.json"
    if not summary_file.exists():
        print(f"[WARN] No manifests_summary.json found at {summary_file}")
        return
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    print("\n=== Check 2: Manifest Class/Hospital Balance Audit ===")
    print("Validation slides:", summary.get("val_slides_by_hospital"))
    print("Evaluation slides:", summary.get("eval_slides_by_hospital"))
    for key in ("validation_indices.pt", "evaluation_stream_seed_42.pt", "evaluation_stream_seed_123.pt", "evaluation_stream_seed_999.pt"):
        rec = summary.get("manifests", {}).get(key)
        if not rec:
            continue
        print(f"  - {key}: total={rec['total']}, overall_tumor={rec['overall_tumor_fraction']*100:.2f}%, per_hospital={rec['per_hospital']}")


def summarize_diagnostics(results_dir: Path) -> str:
    rows = [
        "| Run | Method | Acc (%) | Bal. Acc (%) | AUROC | ECE | H1 Acc (%) | H2 Acc (%) | Active (%) | Stage-1 (%) | ‖Δθ‖ / ‖θ‖ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mf in sorted(results_dir.rglob("metrics.json")):
        d = json.loads(mf.read_text(encoding="utf-8"))
        ov = d.get("overall", {})
        h1 = d.get("hospital_1", {})
        h2 = d.get("hospital_2", {})
        diag = d.get("diagnostics", {})
        meta = d.get("config_metadata", {})

        def _pct(val) -> str:
            return f"{float(val) * 100:.2f}" if val is not None else "—"

        def _num(val, dec: int = 3) -> str:
            return f"{float(val):.{dec}f}" if val is not None else "—"

        rel_norm = diag.get("param_delta_rel_norm")
        rel_str = f"{float(rel_norm):.2e}" if rel_norm is not None else "—"
        rows.append(
            f"| `{mf.parent.name}` | `{meta.get('algorithm', '?')}` | "
            f"{_pct(ov.get('accuracy'))} | {_pct(ov.get('balanced_accuracy'))} | "
            f"{_num(ov.get('auroc'), 4)} | {_num(ov.get('ece'), 3)} | "
            f"{_pct(h1.get('accuracy'))} | {_pct(h2.get('accuracy'))} | "
            f"{_pct(diag.get('active_sample_fraction'))} | {_pct(diag.get('stage1_sample_fraction'))} | "
            f"{rel_str} |"
        )
    table = "\n".join(rows) + "\n"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "diagnostics_summary.md").write_text(table, encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stage",
        required=True,
        choices=["audit", "baseline_diag", "unblock_lr", "all"],
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    py = sys.executable
    ckpt1 = resolve_checkpoint(args.checkpoints_dir, 1)
    val_manifest = args.manifests_dir / "validation_indices.pt"
    eval_manifest = args.manifests_dir / "evaluation_stream_seed_42.pt"

    if args.stage in ("audit", "all"):
        print_manifest_audit(args.manifests_dir)
        run_job(
            repo_root, py,
            args.results_dir / "01_audit" / "val_noadapt_seed42",
            args.data_root, ckpt1, val_manifest, "noadapt",
            batch_size=args.batch_size, seed=42,
            overwrite=args.overwrite, dry_run=args.dry_run,
        )

    if args.stage in ("baseline_diag", "all"):
        baseline_jobs = [
            ("eval_noadapt", "noadapt", []),
            ("eval_tent_lr1e-4", "tent", ["--algo.tent.lr", "1e-4"]),
            ("eval_eata_d0.05_lr1e-4", "eata", ["--algo.eata.lr", "1e-4", "--algo.eata.d_margin", "0.05"]),
            ("eval_sar_lr1e-4", "sar", ["--algo.sar.lr", "1e-4"]),
            ("eval_deyo_lr5e-4", "deyo", ["--algo.deyo.lr", "5e-4"]),
            ("eval_moetta_lr3e-4", "moetta", ["--algo.moetta.lr", "3e-4"]),
        ]
        for tag, algo, extra in baseline_jobs:
            run_job(
                repo_root, py,
                args.results_dir / "02_baseline_diag" / tag,
                args.data_root, ckpt1, eval_manifest, algo,
                batch_size=args.batch_size, seed=42, extra_args=extra,
                overwrite=args.overwrite, dry_run=args.dry_run,
            )

    if args.stage in ("unblock_lr", "all"):
        unblock_jobs = [
            # Check 1b: EATA with binary-simplex-compatible d_margin=0.85
            ("eata_d0.85_lr1e-4", "eata", ["--algo.eata.lr", "1e-4", "--algo.eata.d_margin", "0.85"]),
            ("eata_d0.85_lr5e-4", "eata", ["--algo.eata.lr", "5e-4", "--algo.eata.d_margin", "0.85"]),
            ("eata_d0.85_lr1e-3", "eata", ["--algo.eata.lr", "1e-3", "--algo.eata.d_margin", "0.85"]),
            # Higher LRs for Tent & SAR to test LR starvation at BS=32
            ("tent_lr1e-3", "tent", ["--algo.tent.lr", "1e-3"]),
            ("tent_lr3e-3", "tent", ["--algo.tent.lr", "3e-3"]),
            ("tent_lr1e-2", "tent", ["--algo.tent.lr", "1e-2"]),
            ("sar_lr1e-3", "sar", ["--algo.sar.lr", "1e-3"]),
            ("sar_lr3e-3", "sar", ["--algo.sar.lr", "3e-3"]),
            ("sar_lr1e-2", "sar", ["--algo.sar.lr", "1e-2"]),
            # Check 3: Higher LRs for MoETTA (compensating for ~1/K per-expert gradient scaling)
            ("moetta_lr3e-3", "moetta", ["--algo.moetta.lr", "3e-3"]),
            ("moetta_lr1e-2", "moetta", ["--algo.moetta.lr", "1e-2"]),
            ("moetta_lr3e-2", "moetta", ["--algo.moetta.lr", "3e-2"]),
        ]
        for tag, algo, extra in unblock_jobs:
            run_job(
                repo_root, py,
                args.results_dir / "03_unblock_lr" / tag,
                args.data_root, ckpt1, eval_manifest, algo,
                batch_size=args.batch_size, seed=42, extra_args=extra,
                overwrite=args.overwrite, dry_run=args.dry_run,
            )

    if not args.dry_run:
        print("\n=== Combined Diagnostic Summary ===")
        print(summarize_diagnostics(args.results_dir))


if __name__ == "__main__":
    main()
