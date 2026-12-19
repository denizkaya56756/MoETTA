"""Aggregate `metrics.json` runs across seeds/models into stage-separated Markdown & LaTeX tables and figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALGO_ORDER = ("noadapt", "tent", "eata", "sar", "deyo", "freda", "moetta")


def _algo_sort_key(algo: str) -> tuple[int, str]:
    return (ALGO_ORDER.index(algo) if algo in ALGO_ORDER else 99, algo)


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
        rel_parts = metrics_file.relative_to(results_root).parts
        data["_run_dir"] = str(metrics_file.parent)
        data["_run_name"] = metrics_file.parent.name
        data["_stage"] = rel_parts[0] if len(rel_parts) >= 3 else "flat"
        runs.append(data)
    return runs


def build_summary_tables(
    runs: list[dict],
    output_dir: Path,
    file_prefix: str = "summary_table",
    group_by_key=None,
    group_header: str = "Algorithm",
) -> dict:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        meta = r.get("config_metadata", {})
        algo = meta.get("algorithm", "unknown")
        bs = int(meta.get("batch_size", -1))
        key = group_by_key(r) if group_by_key is not None else (algo, bs)
        grouped[key].append(r)

    md_lines = [
        f"| {group_header} | BS | Runs | Overall Acc (%) | Overall Bal. Acc (%) | Overall AUROC | Overall ECE | Hosp. 1 Acc (%) | Hosp. 2 Acc (%) | Worst Hosp. Bal. Acc (%) | Forgetting Src Acc (%) | Peak VRAM (GB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        "\\begin{tabular}{lcrrrrrrrr}",
        "\\toprule",
        f"{group_header} & BS & Acc (\\%) & Bal.\\ Acc (\\%) & AUROC & ECE & H1 Acc (\\%) & H2 Acc (\\%) & Worst (\\%) & ECE$_{{\\max}}$ \\\\",
        "\\midrule",
    ]

    def _row_sort_key(item):
        (label, bs), _ = item
        base_algo = label.split(" ")[0]
        return (_algo_sort_key(base_algo), label, bs)

    aggregated_json = {}
    for (label, bs), group in sorted(grouped.items(), key=_row_sort_key):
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

        aggregated_json[f"{label}_bs{bs}"] = {
            "num_runs": len(group),
            "overall_acc": acc,
            "overall_bal_acc": bal,
            "overall_auroc": auc,
            "overall_ece": ece,
            "hospital_1_acc": h1_acc,
            "hospital_2_acc": h2_acc,
            "worst_hospital_bal_acc": worst_bal,
            "worst_hospital_ece": worst_ece,
            "source_forgetting_acc": src_acc,
        }

        md_lines.append(
            f"| `{label}` | {bs} | {len(group)} | "
            f"{_fmt_mean_std(acc, 100, 2)} | {_fmt_mean_std(bal, 100, 2)} | "
            f"{_fmt_mean_std(auc, 1, 4)} | {_fmt_mean_std(ece, 1, 3)} | "
            f"{_fmt_mean_std(h1_acc, 100, 2)} | {_fmt_mean_std(h2_acc, 100, 2)} | "
            f"{_fmt_mean_std(worst_bal, 100, 2)} | {_fmt_mean_std(src_acc, 100, 2)} | "
            f"{_fmt_mean_std(vram, 1, 2)} |"
        )
        tex_label = str(label).replace("_", "\\_")
        tex_lines.append(
            f"{tex_label} & {bs} & {_fmt_mean_std(acc, 100, 2).replace('±', '$\\pm$')} & "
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
    (output_dir / f"{file_prefix}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (output_dir / f"{file_prefix}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    if file_prefix == "summary_table":
        with open(output_dir / "aggregated_metrics.json", "w", encoding="utf-8") as f:
            json.dump(aggregated_json, f, indent=2)
    return aggregated_json


def plot_reliability_and_trajectories(
    runs: list[dict],
    output_dir: Path,
    all_runs: list[dict] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_runs = all_runs if all_runs is not None else runs

    # Prefer seed 42 Model 1 from main comparison for clean 1-to-1 reliability & trajectory curves
    rep_pool = [r for r in runs if "seed42" in r.get("_run_name", "")] or runs or all_runs
    rep_by_algo: dict[str, dict] = {}
    for r in rep_pool:
        algo = r.get("config_metadata", {}).get("algorithm", "unknown")
        if algo not in rep_by_algo:
            rep_by_algo[algo] = r

    # 1. Reliability Diagram
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    plotted = False
    for algo in sorted(rep_by_algo.keys(), key=_algo_sort_key):
        r = rep_by_algo[algo]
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
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True)
    traj_plotted = False
    for algo in sorted(rep_by_algo.keys(), key=_algo_sort_key):
        r = rep_by_algo[algo]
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

    # 3. Batch-size sweep plot (prefer step3_batch_sweep runs if present)
    sweep_pool = [r for r in all_runs if r.get("_stage") == "step3_batch_sweep"] or all_runs
    bs_by_algo: dict[str, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in sweep_pool:
        meta = r.get("config_metadata", {})
        algo = meta.get("algorithm", "unknown")
        bs = int(meta.get("batch_size", -1))
        bal = r.get("overall", {}).get("balanced_accuracy")
        ece = r.get("overall", {}).get("ece")
        if bs > 0 and bal is not None and ece is not None:
            bs_by_algo[algo][bs].append((float(bal) * 100.0, float(ece)))

    if any(len(bs_map) >= 2 for bs_map in bs_by_algo.values()):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        for algo in sorted(bs_by_algo.keys(), key=_algo_sort_key):
            bs_map = bs_by_algo[algo]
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

    # 4. Prevalence-shift plot (if step4_prevalence runs exist)
    prev_runs = [r for r in all_runs if r.get("_stage") == "step4_prevalence"]
    if prev_runs:
        tag_order = ["h1_10_h2_90", "h1_20_h2_80", "h1_80_h2_20", "h1_90_h2_10"]
        tag_labels = {
            "h1_10_h2_90": "H1:10% / H2:90%",
            "h1_20_h2_80": "H1:20% / H2:80%",
            "h1_80_h2_20": "H1:80% / H2:20%",
            "h1_90_h2_10": "H1:90% / H2:10%",
        }
        prev_by_algo: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
        for r in prev_runs:
            name = r.get("_run_name", "")
            algo = r.get("config_metadata", {}).get("algorithm", "unknown")
            bal = r.get("overall", {}).get("balanced_accuracy")
            ece = r.get("worst_hospital", {}).get("ece") or r.get("overall", {}).get("ece")
            for t in tag_order:
                if name.startswith(t) and bal is not None and ece is not None:
                    prev_by_algo[algo][t].append((float(bal) * 100.0, float(ece)))

        active_tags = [t for t in tag_order if any(t in m for m in prev_by_algo.values())]
        if active_tags:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
            xs = list(range(len(active_tags)))
            for algo in sorted(prev_by_algo.keys(), key=_algo_sort_key):
                t_map = prev_by_algo[algo]
                pts_x = [i for i, t in enumerate(active_tags) if t in t_map]
                if not pts_x:
                    continue
                ys_bal = [float(np.mean([v[0] for v in t_map[active_tags[i]]])) for i in pts_x]
                ys_ece = [float(np.mean([v[1] for v in t_map[active_tags[i]]])) for i in pts_x]
                ax1.plot(pts_x, ys_bal, marker="o", linewidth=2, label=algo)
                ax2.plot(pts_x, ys_ece, marker="s", linewidth=2, label=algo)
            for ax in (ax1, ax2):
                ax.set_xticks(xs)
                ax.set_xticklabels([tag_labels[t] for t in active_tags], rotation=18)
                ax.grid(True, alpha=0.3)
            ax1.set_ylabel("Balanced Accuracy (%)")
            ax1.set_title("Asymmetric Tumor Prevalence: Balanced Accuracy")
            ax1.legend()
            ax2.set_ylabel("Worst-Hospital ECE")
            ax2.set_title("Asymmetric Tumor Prevalence: Worst-Hospital Calibration")
            ax2.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "prevalence_shift.png", dpi=200)
            plt.close(fig)

    # 5. Forgetting comparison plot (Target vs Inserted Source id_val accuracy)
    forg_runs = [r for r in all_runs if r.get("_stage") == "step3_forgetting"]
    if forg_runs:
        forg_by_algo: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for r in forg_runs:
            algo = r.get("config_metadata", {}).get("algorithm", "unknown")
            w_bal = r.get("worst_hospital", {}).get("balanced_accuracy")
            s_acc = r.get("source_forgetting", {}).get("accuracy")
            if w_bal is not None and s_acc is not None:
                forg_by_algo[algo].append((float(w_bal) * 100.0, float(s_acc) * 100.0))
        if forg_by_algo:
            algos = sorted(forg_by_algo.keys(), key=_algo_sort_key)
            xs = np.arange(len(algos))
            width = 0.36
            target_means = [float(np.mean([v[0] for v in forg_by_algo[a]])) for a in algos]
            source_means = [float(np.mean([v[1] for v in forg_by_algo[a]])) for a in algos]
            fig, ax = plt.subplots(figsize=(8.5, 4.6))
            ax.bar(xs - width / 2, target_means, width, label="Worst Target Hosp. Bal. Acc (%)")
            ax.bar(xs + width / 2, source_means, width, label="Source (id_val) Retention Acc (%)")
            ax.set_xticks(xs)
            ax.set_xticklabels(algos)
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(max(0.0, min(target_means + source_means) - 10.0), 101.0)
            ax.set_title("Adaptation vs. Source-Domain Forgetting (potpourri+ Stream)")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "forgetting_comparison.png", dpi=200)
            plt.close(fig)


def _strip_seed_suffix(run_name: str) -> str:
    return re.sub(r"_seed\d+$", "", run_name)


def _run_name_group_key(r: dict) -> tuple[str, int]:
    return (
        _strip_seed_suffix(r["_run_name"]),
        int(r.get("config_metadata", {}).get("batch_size", -1)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more root folders containing run subdirectories (e.g. camelyon17_v2 camelyon17_freda).",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to save tables and plots.")
    args = parser.parse_args()

    out_dir = args.output_dir or (args.results_dir[0] / "_summary")
    runs: list[dict] = []
    for r_dir in args.results_dir:
        if r_dir.exists():
            runs.extend(load_all_runs(r_dir))
    if not runs:
        raise SystemExit(f"No metrics.json files found under {args.results_dir}")

    stages_present = {r["_stage"] for r in runs}
    has_stage_layout = stages_present != {"flat"}

    if has_stage_layout:
        main_runs = [r for r in runs if r["_stage"] == "step2_main_comparison"]
        main_m1_runs = [r for r in main_runs if r["_run_name"].startswith("model1_")]
        primary_table_runs = main_m1_runs or main_runs or runs
        build_summary_tables(primary_table_runs, out_dir, file_prefix="summary_table")

        if main_runs:
            build_summary_tables(
                main_runs,
                out_dir,
                file_prefix="main_all_models_table",
                group_by_key=lambda r: (
                    f"{r['_run_name'].split('_')[0]} {r.get('config_metadata', {}).get('algorithm', 'unknown')}",
                    int(r.get("config_metadata", {}).get("batch_size", -1)),
                ),
                group_header="Model & Method",
            )

        stage_specs = [
            ("step1_tuning", "tuning_table", "Trial"),
            ("step1_single_hospital", "single_hospital_table", "Hospital & Method"),
            ("step3_forgetting", "forgetting_table", "Algorithm"),
            ("step3_batch_sweep", "batch_sweep_table", "Algorithm"),
            ("step4_prevalence", "prevalence_table", "Prevalence & Method"),
            ("step4_ablations", "ablations_table", "Ablation Variant"),
        ]
        for stage_dir, prefix, header in stage_specs:
            s_runs = [r for r in runs if r["_stage"] == stage_dir]
            if not s_runs:
                continue
            key_fn = None if stage_dir in ("step3_forgetting", "step3_batch_sweep") else _run_name_group_key
            build_summary_tables(
                s_runs,
                out_dir,
                file_prefix=prefix,
                group_by_key=key_fn,
                group_header=header,
            )
    else:
        primary_table_runs = runs
        build_summary_tables(runs, out_dir, file_prefix="summary_table")

    plot_reliability_and_trajectories(primary_table_runs, out_dir, all_runs=runs)
    print(f"Aggregated {len(runs)} total runs into {out_dir}")
    print((out_dir / "summary_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
