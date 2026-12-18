"""Aggregate `metrics.json` runs across seeds/models into Markdown & LaTeX tables and reliability/sweep plots."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _fmt_mean_std(vals: list[float], scale: float = 1.0, decimals: int = 2) -> str:
    clean = [v * scale for v in vals if v is not None and not np.isnan(v)]
    if not clean:
        return "—"
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return f"{mean:.{decimals}f}"
    std = float(np.std(clean, ddof=1))
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def load_all_runs(results_root: Path) -> list[dict]:
    runs = []
    for metrics_file in sorted(results_root.rglob("metrics.json")):
        with open(metrics_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_run_dir"] = str(metrics_file.parent)
        data["_run_name"] = metrics_file.parent.name
        runs.append(data)
    return runs


def build_summary_tables(runs: list[dict], output_dir: Path) -> dict:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in runs:
        meta = r.get("config_metadata", {})
        algo = meta.get("algorithm", "unknown")
        bs = int(meta.get("batch_size", -1))
        grouped[(algo, bs)].append(r)

    md_lines = [
        "| Algorithm | BS | Runs | Overall Acc (%) | Overall Bal. Acc (%) | Overall AUROC | Overall ECE | Hosp. 1 Acc (%) | Hosp. 2 Acc (%) | Worst Hosp. Bal. Acc (%) | Forgetting Src Acc (%) | Peak VRAM (GB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        "\\begin{tabular}{lcrrrrrrrr}",
        "\\toprule",
        "Method & BS & Acc (\\%) & Bal.\\ Acc (\\%) & AUROC & ECE & H1 Acc (\\%) & H2 Acc (\\%) & Worst (\\%) & ECE$_{\\max}$ \\\\",
        "\\midrule",
    ]

    aggregated_json = {}
    for (algo, bs), group in sorted(grouped.items()):
        def _collect(section: str, key: str) -> list[float]:
            vals = []
            for item in group:
                sec = item.get(section)
                if isinstance(sec, dict) and sec.get(key) is not None:
                    vals.append(float(sec[key]))
            return vals

        acc = _collect("overall", "accuracy")
        bal = _collect("overall", "balanced_accuracy")
        auc = _collect("overall", "auroc")
        ece = _collect("overall", "ece")
        h1_acc = _collect("hospital_1", "accuracy")
        h2_acc = _collect("hospital_2", "accuracy")
        worst_bal = _collect("worst_hospital", "balanced_accuracy")
        worst_ece = _collect("worst_hospital", "ece")
        src_acc = _collect("source_forgetting", "accuracy")
        vram = _collect("compute", "peak_vram_gb")

        aggregated_json[f"{algo}_bs{bs}"] = {
            "num_runs": len(group),
            "overall_acc": acc,
            "overall_bal_acc": bal,
            "overall_auroc": auc,
            "overall_ece": ece,
            "hospital_1_acc": h1_acc,
            "hospital_2_acc": h2_acc,
            "worst_hospital_bal_acc": worst_bal,
            "source_forgetting_acc": src_acc,
        }

        md_lines.append(
            f"| `{algo}` | {bs} | {len(group)} | "
            f"{_fmt_mean_std(acc, 100, 2)} | {_fmt_mean_std(bal, 100, 2)} | "
            f"{_fmt_mean_std(auc, 1, 4)} | {_fmt_mean_std(ece, 1, 3)} | "
            f"{_fmt_mean_std(h1_acc, 100, 2)} | {_fmt_mean_std(h2_acc, 100, 2)} | "
            f"{_fmt_mean_std(worst_bal, 100, 2)} | {_fmt_mean_std(src_acc, 100, 2)} | "
            f"{_fmt_mean_std(vram, 1, 2)} |"
        )
        tex_lines.append(
            f"{algo} & {bs} & {_fmt_mean_std(acc, 100, 2).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(bal, 100, 2).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(auc, 1, 4).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(ece, 1, 3).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(h1_acc, 100, 2).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(h2_acc, 100, 2).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(worst_bal, 100, 2).replace('±', '$\\pm$')} & "
            f"{_fmt_mean_std(worst_ece, 1, 3).replace('±', '$\\pm$')} \\\\"
        )

    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (output_dir / "summary_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    with open(output_dir / "aggregated_metrics.json", "w", encoding="utf-8") as f:
        json.dump(aggregated_json, f, indent=2)
    return aggregated_json


def plot_reliability_and_trajectories(runs: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pick first representative run per algorithm for reliability diagram & online trajectory
    rep_by_algo: dict[str, dict] = {}
    for r in runs:
        algo = r.get("config_metadata", {}).get("algorithm", "unknown")
        if algo not in rep_by_algo:
            rep_by_algo[algo] = r

    # 1. Reliability Diagram
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    plotted = False
    for algo, r in sorted(rep_by_algo.items()):
        bins = r.get("overall", {}).get("reliability_bins")
        if not bins:
            continue
        confs = [c for c, a in zip(bins["bin_conf"], bins["bin_acc"]) if c is not None and a is not None]
        accs = [a for c, a in zip(bins["bin_conf"], bins["bin_acc"]) if c is not None and a is not None]
        if confs:
            ece_val = r.get("overall", {}).get("ece", float("nan"))
            ax.plot(confs, accs, marker="o", linewidth=2, label=f"{algo} (ECE={ece_val:.3f})")
            plotted = True
    if plotted:
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title("Reliability Diagram on Mixed Target Stream (Hospitals 1 & 2)")
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.45, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "reliability_diagram.png", dpi=200)
    plt.close(fig)

    # 2. Sliding-window online trajectory
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    traj_plotted = False
    for algo, r in sorted(rep_by_algo.items()):
        traj = r.get("trajectory", [])
        if len(traj) < 2:
            continue
        xs = [t["end_idx"] for t in traj]
        ys_acc = [t["balanced_accuracy"] * 100 for t in traj if t["balanced_accuracy"] is not None]
        ys_ece = [t["ece"] for t in traj if t["ece"] is not None]
        if len(xs) == len(ys_acc):
            ax1.plot(xs, ys_acc, marker=".", linewidth=1.8, label=algo)
            ax2.plot(xs, ys_ece, marker=".", linewidth=1.8, label=algo)
            traj_plotted = True
    if traj_plotted:
        ax1.set_ylabel("Window Balanced Acc (%)")
        ax1.set_title("Online Adaptation Trajectory Across Mixed Pathology Stream")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax2.set_xlabel("Stream Samples Seen")
        ax2.set_ylabel("Window ECE")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "online_trajectory.png", dpi=200)
    plt.close(fig)

    # 3. Batch-size sweep plot (if >1 batch size is present for any method)
    bs_by_algo: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        meta = r.get("config_metadata", {})
        algo = meta.get("algorithm", "unknown")
        bs = int(meta.get("batch_size", -1))
        bal = r.get("overall", {}).get("balanced_accuracy")
        ece = r.get("overall", {}).get("ece")
        if bs > 0 and bal is not None and ece is not None:
            bs_by_algo[algo][bs].append((float(bal) * 100.0, float(ece)))

    if any(len(bs_map) >= 2 for bs_map in bs_by_algo.values()):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for algo, bs_map in sorted(bs_by_algo.items()):
            if len(bs_map) < 2:
                continue
            bss = sorted(bs_map.keys())
            mean_bal = [float(np.mean([x[0] for x in bs_map[b]])) for b in bss]
            mean_ece = [float(np.mean([x[1] for x in bs_map[b]])) for b in bss]
            ax1.plot(bss, mean_bal, marker="o", linewidth=2, label=algo)
            ax2.plot(bss, mean_ece, marker="s", linewidth=2, label=algo)
        ax1.set_xscale("log", base=2)
        ax1.set_xlabel("Batch Size")
        ax1.set_ylabel("Balanced Accuracy (%)")
        ax1.set_title("Small-Batch Robustness: Balanced Accuracy")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.set_xscale("log", base=2)
        ax2.set_xlabel("Batch Size")
        ax2.set_ylabel("ECE (15 bins)")
        ax2.set_title("Small-Batch Robustness: Calibration Error")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "batch_size_sweep.png", dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Root folder containing run subdirectories.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to save tables and plots.")
    args = parser.parse_args()

    out_dir = args.output_dir or (args.results_dir / "_summary")
    runs = load_all_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"No metrics.json files found under {args.results_dir}")
    build_summary_tables(runs, out_dir)
    plot_reliability_and_trajectories(runs, out_dir)
    print(f"Aggregated {len(runs)} runs into {out_dir}")
    print((out_dir / "summary_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
