"""Offline MoE-LayerNorm routing specialization analysis for CMP784 (RQ4).

Computes per-layer:
  - NMI(expert_id, hospital_id)
  - NMI(expert_id, tumor_label)          [image-content control]
  - NMI(expert_id, shuffled_hospital_id) [finite-sample chance baseline over N permutations]
  - Normalized expert load entropy H(load) / log(K)
  - Per-expert hospital assignment matrix
  - Pairwise cosine similarity between learned expert affine shifts [Delta_gamma, Delta_beta]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import normalized_mutual_info_score
import torch
import torch.nn.functional as F


def _off_diagonal_cosine_mean(vectors: torch.Tensor) -> tuple[float | None, list[list[float]]]:
    """Compute mean off-diagonal pairwise cosine similarity across `[K, D]` vectors."""
    k = vectors.shape[0]
    if k <= 1:
        return None, [[1.0]] * k
    norms = vectors.norm(p=2, dim=-1, keepdim=True)
    nonzero_mask = (norms.squeeze(-1) > 1e-12)
    if int(nonzero_mask.sum().item()) <= 1:
        # Unadapted / zero-initialized shift vectors
        return None, torch.zeros((k, k)).tolist()
    normed = F.normalize(vectors, p=2, dim=-1, eps=1e-12)
    sim = (normed @ normed.T).clamp(-1.0, 1.0)
    tril_mask = torch.tril(torch.ones((k, k), dtype=torch.bool), diagonal=-1)
    # Only average pairs where both experts received non-zero updates
    active_pairs = tril_mask & (nonzero_mask.unsqueeze(1) & nonzero_mask.unsqueeze(0))
    mean_val = float(sim[active_pairs].mean().item()) if active_pairs.any() else None
    return mean_val, sim.tolist()


def analyze_routing_payload(
    routing_payload: dict,
    target_hospitals: tuple[int, ...] = (1, 2),
    n_permutations: int = 100,
    seed: int = 42,
) -> dict:
    selected = routing_payload["selected_experts"].numpy()  # [N, L]
    hospitals = routing_payload["hospital_ids"].numpy()     # [N]
    targets = routing_payload["targets"].numpy()            # [N]
    layer_indices = list(routing_payload["layer_indices"])
    num_expert = int(routing_payload["num_expert"])

    if selected.ndim != 2 or selected.shape[0] == 0:
        raise ValueError(f"Empty or invalid selected_experts tensor with shape {selected.shape}")

    # Filter to target hospitals if present so source forgetting patches don't confound hospital NMI
    target_mask = np.isin(hospitals, list(target_hospitals))
    if target_mask.any():
        selected_eval = selected[target_mask]
        hospitals_eval = hospitals[target_mask]
        targets_eval = targets[target_mask]
    else:
        selected_eval = selected
        hospitals_eval = hospitals
        targets_eval = targets

    unique_hospitals = sorted(int(h) for h in np.unique(hospitals_eval))
    rng = np.random.default_rng(seed)
    shuffled_hospital_trials = [
        rng.permutation(hospitals_eval) for _ in range(n_permutations)
    ]

    experts_weight = routing_payload.get("experts_weight")
    experts_bias = routing_payload.get("experts_bias")
    shared_weight = routing_payload.get("shared_weight")
    shared_bias = routing_payload.get("shared_bias")

    per_layer_results: list[dict] = []
    for col_idx, layer_idx in enumerate(layer_indices):
        exp_col = selected_eval[:, col_idx].astype(np.int64)

        nmi_hosp = float(normalized_mutual_info_score(hospitals_eval, exp_col))
        nmi_label = float(normalized_mutual_info_score(targets_eval, exp_col))
        chance_vals = np.array(
            [normalized_mutual_info_score(shuf_h, exp_col) for shuf_h in shuffled_hospital_trials],
            dtype=np.float64,
        )
        nmi_chance_mean = float(chance_vals.mean())
        nmi_chance_std = float(chance_vals.std(ddof=1)) if n_permutations > 1 else 0.0

        counts = np.bincount(exp_col, minlength=num_expert).astype(np.float64)
        probs = counts / max(counts.sum(), 1.0)
        nz = probs[probs > 0]
        entropy = float(-(nz * np.log(nz)).sum())
        norm_load_entropy = float(entropy / math.log(num_expert)) if num_expert > 1 else 1.0

        # [num_expert, len(unique_hospitals)] contingency table
        hosp_matrix = np.zeros((num_expert, len(unique_hospitals)), dtype=np.int64)
        for j, h_id in enumerate(unique_hospitals):
            h_exp = exp_col[hospitals_eval == h_id]
            hosp_matrix[:, j] = np.bincount(h_exp, minlength=num_expert)

        delta_cos_mean = None
        effective_cos_mean = None
        if (
            isinstance(experts_weight, torch.Tensor)
            and experts_weight.ndim >= 3
            and col_idx < experts_weight.shape[0]
        ):
            dw = experts_weight[col_idx].float().reshape(num_expert, -1)
            db = experts_bias[col_idx].float().reshape(num_expert, -1)
            delta_vec = torch.cat([dw, db], dim=-1)
            delta_cos_mean, _ = _off_diagonal_cosine_mean(delta_vec)

            if isinstance(shared_weight, torch.Tensor) and shared_weight.ndim >= 2:
                sw = shared_weight[col_idx].float().reshape(1, -1)
                sb = shared_bias[col_idx].float().reshape(1, -1)
                eff_vec = torch.cat([sw + dw, sb + db], dim=-1)
                effective_cos_mean, _ = _off_diagonal_cosine_mean(eff_vec)

        per_layer_results.append(
            {
                "layer_idx": int(layer_idx),
                "nmi_hospital": nmi_hosp,
                "nmi_tumor_label": nmi_label,
                "nmi_shuffled_hospital_mean": nmi_chance_mean,
                "nmi_shuffled_hospital_std": nmi_chance_std,
                "nmi_hospital_excess_over_chance": nmi_hosp - nmi_chance_mean,
                "active_experts": int((counts > 0).sum()),
                "normalized_load_entropy": norm_load_entropy,
                "expert_counts": [int(c) for c in counts],
                "hospital_ids": unique_hospitals,
                "expert_by_hospital_counts": hosp_matrix.tolist(),
                "delta_param_cosine_similarity_mean": delta_cos_mean,
                "effective_param_cosine_similarity_mean": effective_cos_mean,
            }
        )

    mean_nmi_hosp = float(np.mean([r["nmi_hospital"] for r in per_layer_results]))
    mean_nmi_label = float(np.mean([r["nmi_tumor_label"] for r in per_layer_results]))
    mean_nmi_chance = float(np.mean([r["nmi_shuffled_hospital_mean"] for r in per_layer_results]))
    peak_layer = max(per_layer_results, key=lambda r: r["nmi_hospital_excess_over_chance"])

    return {
        "num_evaluated_samples": int(selected_eval.shape[0]),
        "num_routed_layers": len(per_layer_results),
        "num_expert": num_expert,
        "evaluated_hospitals": unique_hospitals,
        "n_permutations": n_permutations,
        "summary": {
            "mean_nmi_hospital": mean_nmi_hosp,
            "mean_nmi_tumor_label": mean_nmi_label,
            "mean_nmi_shuffled_chance": mean_nmi_chance,
            "peak_hospital_specialization_layer": int(peak_layer["layer_idx"]),
            "peak_nmi_hospital": float(peak_layer["nmi_hospital"]),
            "peak_nmi_excess_over_chance": float(peak_layer["nmi_hospital_excess_over_chance"]),
            "mean_normalized_load_entropy": float(
                np.mean([r["normalized_load_entropy"] for r in per_layer_results])
            ),
        },
        "per_layer": per_layer_results,
    }


def plot_routing_figures(analysis: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = [r["layer_idx"] for r in analysis["per_layer"]]
    nmi_h = [r["nmi_hospital"] for r in analysis["per_layer"]]
    nmi_y = [r["nmi_tumor_label"] for r in analysis["per_layer"]]
    nmi_c = [r["nmi_shuffled_hospital_mean"] for r in analysis["per_layer"]]
    load_ent = [r["normalized_load_entropy"] for r in analysis["per_layer"]]

    # 1. Layer-wise NMI specialization & load entropy figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(layers, nmi_h, marker="o", linewidth=2, label="NMI(Expert, Hospital ID)")
    ax1.plot(layers, nmi_y, marker="s", linewidth=1.8, linestyle="--", label="NMI(Expert, Tumor Label) [Control]")
    ax1.plot(layers, nmi_c, marker="^", linewidth=1.5, linestyle=":", label="NMI(Expert, Shuffled Hospital) [Chance]")
    ax1.set_ylabel("Normalized Mutual Information")
    ax1.set_title("MoETTA Layer-Wise Routing Specialization on Camelyon17")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(layers, load_ent, marker="d", color="tab:green", linewidth=2, label="Normalized Load Entropy H / log(K)")
    ax2.set_xlabel("ViT LayerNorm Index")
    ax2.set_ylabel("Load Balance (0=Collapse, 1=Uniform)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "routing_nmi_by_layer.png", dpi=200)
    plt.close(fig)

    # 2. Expert-by-Hospital heatmap at peak hospital-specialization layer
    peak_idx = analysis["summary"]["peak_hospital_specialization_layer"]
    peak_rec = next(r for r in analysis["per_layer"] if r["layer_idx"] == peak_idx)
    mat = np.asarray(peak_rec["expert_by_hospital_counts"], dtype=np.float64)  # [K, H]
    col_sums = np.maximum(mat.sum(axis=0, keepdims=True), 1.0)
    mat_frac = mat / col_sums

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat_frac, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(0.5, float(mat_frac.max())))
    ax.set_xticks(range(len(peak_rec["hospital_ids"])))
    ax.set_xticklabels([f"Hospital {h}" for h in peak_rec["hospital_ids"]])
    ax.set_yticks(range(analysis["num_expert"]))
    ax.set_yticklabels([f"Expert {e}" for e in range(analysis["num_expert"])])
    ax.set_title(f"Expert Routing Fraction by Hospital (Layer {peak_idx})")
    for i in range(mat_frac.shape[0]):
        for j in range(mat_frac.shape[1]):
            ax.text(j, i, f"{mat_frac[i, j]*100:.1f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Fraction of Hospital Stream")
    fig.tight_layout()
    fig.savefig(output_dir / "expert_hospital_heatmap.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-path", type=Path, required=True, help="Path to routing.pt saved by MoETTA run.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for routing_analysis.json and plots.")
    parser.add_argument("--permutations", type=int, default=100, help="Shuffled-hospital permutations for chance NMI.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.output_dir or args.routing_path.parent
    payload = torch.load(args.routing_path, map_location="cpu", weights_only=False)
    analysis = analyze_routing_payload(
        routing_payload=payload,
        n_permutations=args.permutations,
        seed=args.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "routing_analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    plot_routing_figures(analysis, out_dir)
    print(json.dumps(analysis["summary"], indent=2))


if __name__ == "__main__":
    main()
