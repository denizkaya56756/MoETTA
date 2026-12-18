"""Online pathology evaluation metrics (Accuracy, Balanced Accuracy, ROC-AUC, 15-bin ECE) and artifact saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch

from src.dataset.camelyon17 import (
    CAMELYON17_SOURCE_HOSPITALS,
    CAMELYON17_TARGET_HOSPITALS,
)


def compute_ece(
    confidences: np.ndarray,
    correctness: np.ndarray,
    num_bins: int = 15,
) -> tuple[float, dict]:
    """Compute Expected Calibration Error (Guo et al., ICML 2017) with `num_bins` equal-width bins in [0, 1]."""
    if confidences.size == 0:
        return float("nan"), {"bin_edges": [], "bin_acc": [], "bin_conf": [], "bin_count": []}

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = float(confidences.size)
    bin_acc: list[float | None] = []
    bin_conf: list[float | None] = []
    bin_count: list[int] = []

    for b in range(num_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        cnt = int(in_bin.sum())
        bin_count.append(cnt)
        if cnt > 0:
            acc_b = float(correctness[in_bin].mean())
            conf_b = float(confidences[in_bin].mean())
            ece += (cnt / n) * abs(acc_b - conf_b)
            bin_acc.append(acc_b)
            bin_conf.append(conf_b)
        else:
            bin_acc.append(None)
            bin_conf.append(None)

    return float(ece), {
        "bin_edges": [float(x) for x in bin_edges],
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_count": bin_count,
    }


def compute_binary_classification_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
    pos_probs: np.ndarray,
    confidences: np.ndarray,
    ece_bins: int = 15,
    include_reliability_bins: bool = False,
) -> dict:
    """Compute Accuracy, Balanced Accuracy, ROC-AUC, and ECE on a subset of samples."""
    n = int(targets.size)
    if n == 0:
        return {
            "num_samples": 0,
            "tumor_fraction": None,
            "accuracy": None,
            "balanced_accuracy": None,
            "auroc": None,
            "ece": None,
        }

    correct = (preds == targets).astype(np.float64)
    acc = float(correct.mean())

    unique_classes = np.unique(targets)
    if unique_classes.size >= 2:
        bal_acc = float(balanced_accuracy_score(targets, preds))
        auroc = float(roc_auc_score(targets, pos_probs))
    else:
        bal_acc = acc
        auroc = None

    ece, bin_data = compute_ece(confidences, correct, num_bins=ece_bins)
    out = {
        "num_samples": n,
        "tumor_fraction": float((targets == 1).mean()),
        "predicted_tumor_fraction": float((preds == 1).mean()),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "auroc": auroc,
        "ece": ece,
    }
    if include_reliability_bins:
        out["reliability_bins"] = bin_data
    return out


class OnlinePathologyEvaluator:
    """Accumulates strictly pre-adaptation online predictions, hospital metadata, and step latencies."""

    def __init__(self, num_classes: int = 2, ece_bins: int = 15, window_size: int = 1000):
        self.num_classes = num_classes
        self.ece_bins = ece_bins
        self.window_size = window_size
        self._logits: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._hospitals: list[torch.Tensor] = []
        self._slides: list[torch.Tensor] = []
        self.step_times_sec: list[float] = []

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        hospital_ids: torch.Tensor | None = None,
        slide_ids: torch.Tensor | None = None,
        step_time_sec: float | None = None,
    ) -> None:
        b = logits.shape[0]
        self._logits.append(logits.detach().cpu().float())
        self._targets.append(targets.detach().cpu().long())
        if hospital_ids is not None:
            self._hospitals.append(torch.as_tensor(hospital_ids, dtype=torch.long).cpu())
        else:
            self._hospitals.append(torch.full((b,), -1, dtype=torch.long))
        if slide_ids is not None:
            self._slides.append(torch.as_tensor(slide_ids, dtype=torch.long).cpu())
        else:
            self._slides.append(torch.full((b,), -1, dtype=torch.long))
        if step_time_sec is not None:
            self.step_times_sec.append(float(step_time_sec))

    def summarize(
        self,
        total_wall_time_sec: float | None = None,
        peak_vram_bytes: int | None = None,
        target_hospitals: Sequence[int] = CAMELYON17_TARGET_HOSPITALS,
        source_hospitals: Sequence[int] = CAMELYON17_SOURCE_HOSPITALS,
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        if not self._logits:
            return {}, {}

        logits_all = torch.cat(self._logits, dim=0)
        targets_t = torch.cat(self._targets, dim=0)
        hospitals_t = torch.cat(self._hospitals, dim=0)
        slides_t = torch.cat(self._slides, dim=0)

        probs_all = torch.softmax(logits_all, dim=1)
        conf_t, preds_t = probs_all.max(dim=1)

        targets_np = targets_t.numpy()
        preds_np = preds_t.numpy()
        conf_np = conf_t.numpy()
        hospitals_np = hospitals_t.numpy()

        if self.num_classes == 2:
            pos_probs_np = probs_all[:, 1].numpy()

            def _eval_mask(mask: np.ndarray, with_bins: bool = False) -> dict:
                return compute_binary_classification_metrics(
                    targets=targets_np[mask],
                    preds=preds_np[mask],
                    pos_probs=pos_probs_np[mask],
                    confidences=conf_np[mask],
                    ece_bins=self.ece_bins,
                    include_reliability_bins=with_bins,
                )

            all_mask = np.ones_like(targets_np, dtype=bool)
            summary: dict = {
                "stream_overall": _eval_mask(all_mask, with_bins=True),
            }

            has_hospital_meta = bool((hospitals_np >= 0).any())
            if has_hospital_meta:
                target_mask = np.isin(hospitals_np, list(target_hospitals))
                source_mask = np.isin(hospitals_np, list(source_hospitals))

                if target_mask.any():
                    summary["overall"] = _eval_mask(target_mask, with_bins=True)
                else:
                    summary["overall"] = summary["stream_overall"]

                per_hosp_metrics: dict[str, dict] = {}
                for h_id in sorted(int(x) for x in np.unique(hospitals_np) if x >= 0):
                    h_metrics = _eval_mask(hospitals_np == h_id, with_bins=True)
                    summary[f"hospital_{h_id}"] = h_metrics
                    if h_id in target_hospitals:
                        per_hosp_metrics[f"hospital_{h_id}"] = h_metrics

                if per_hosp_metrics:
                    valid_acc = [m["accuracy"] for m in per_hosp_metrics.values() if m["accuracy"] is not None]
                    valid_bal = [
                        m["balanced_accuracy"]
                        for m in per_hosp_metrics.values()
                        if m["balanced_accuracy"] is not None
                    ]
                    valid_auc = [m["auroc"] for m in per_hosp_metrics.values() if m["auroc"] is not None]
                    valid_ece = [m["ece"] for m in per_hosp_metrics.values() if m["ece"] is not None]
                    worst_h = min(
                        per_hosp_metrics.keys(),
                        key=lambda k: per_hosp_metrics[k]["balanced_accuracy"]
                        if per_hosp_metrics[k]["balanced_accuracy"] is not None
                        else float("inf"),
                    )
                    summary["worst_hospital"] = {
                        "hospital": worst_h,
                        "accuracy": min(valid_acc) if valid_acc else None,
                        "balanced_accuracy": min(valid_bal) if valid_bal else None,
                        "auroc": min(valid_auc) if valid_auc else None,
                        "ece": max(valid_ece) if valid_ece else None,
                    }

                if source_mask.any():
                    summary["source_forgetting"] = _eval_mask(source_mask, with_bins=True)
            else:
                summary["overall"] = summary["stream_overall"]

            # Sliding-window online trajectory across the stream
            if self.window_size > 0 and targets_np.size > 0:
                trajectory = []
                for start in range(0, targets_np.size, self.window_size):
                    end = min(start + self.window_size, targets_np.size)
                    w_mask = np.zeros_like(targets_np, dtype=bool)
                    w_mask[start:end] = True
                    w_metrics = _eval_mask(w_mask, with_bins=False)
                    w_metrics["start_idx"] = int(start)
                    w_metrics["end_idx"] = int(end)
                    trajectory.append(w_metrics)
                summary["trajectory"] = trajectory
        else:
            correct = (preds_np == targets_np).astype(np.float64)
            ece, bins = compute_ece(conf_np, correct, num_bins=self.ece_bins)
            summary = {
                "overall": {
                    "num_samples": int(targets_np.size),
                    "accuracy": float(correct.mean()),
                    "ece": ece,
                    "reliability_bins": bins,
                }
            }

        step_arr = np.asarray(self.step_times_sec, dtype=np.float64)
        total_samples = int(targets_np.size)
        compute_stats = {
            "num_steps": int(step_arr.size),
            "num_samples": total_samples,
            "median_step_sec": float(np.median(step_arr)) if step_arr.size > 0 else None,
            "mean_step_sec": float(np.mean(step_arr)) if step_arr.size > 0 else None,
            "warmup_excluded_median_step_sec": (
                float(np.median(step_arr[5:])) if step_arr.size > 5 else (float(np.median(step_arr)) if step_arr.size > 0 else None)
            ),
            "total_wall_time_sec": float(total_wall_time_sec) if total_wall_time_sec is not None else (float(step_arr.sum()) if step_arr.size > 0 else None),
            "throughput_patches_per_sec": (
                float(total_samples / total_wall_time_sec)
                if (total_wall_time_sec and total_wall_time_sec > 0)
                else None
            ),
            "peak_vram_mb": float(peak_vram_bytes / (1024**2)) if peak_vram_bytes is not None else None,
            "peak_vram_gb": float(peak_vram_bytes / (1024**3)) if peak_vram_bytes is not None else None,
        }
        summary["compute"] = compute_stats

        prediction_tensors = {
            "logits": logits_all,
            "probs": probs_all,
            "preds": preds_t,
            "targets": targets_t,
            "hospital_ids": hospitals_t,
            "slide_ids": slides_t,
        }
        return summary, prediction_tensors


def save_run_artifacts(
    output_dir: str | Path,
    metrics: dict,
    predictions: dict[str, torch.Tensor] | None = None,
    routing: dict | None = None,
    save_predictions: bool = True,
) -> Path:
    """Persist structured `metrics.json`, `predictions.pt`, and `routing.pt` for a single adaptation run."""
    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if save_predictions and predictions:
        torch.save(predictions, out_path / "predictions.pt")

    if routing is not None:
        torch.save(routing, out_path / "routing.pt")

    return out_path
