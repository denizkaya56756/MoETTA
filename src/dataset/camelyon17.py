from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

CAMELYON17_SOURCE_HOSPITALS: tuple[int, ...] = (0, 3, 4)
CAMELYON17_TARGET_HOSPITALS: tuple[int, ...] = (1, 2)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_camelyon17_transform(image_size: int = 224) -> transforms.Compose:
    """Exact preprocessing used during source ViT-B/16 training on Camelyon17-WILDS."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_wilds_camelyon17(root_dir: str | Path, download: bool = False):
    from wilds import get_dataset

    return get_dataset(
        dataset="camelyon17",
        root_dir=str(Path(root_dir).expanduser()),
        download=download,
    )


def load_manifest_indices(manifest_path: str | Path) -> torch.Tensor:
    """Load a 1D int64 tensor of global Camelyon17-WILDS dataset indices."""
    path = Path(manifest_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Camelyon17 stream manifest not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        if "indices" not in payload:
            raise KeyError(f"Manifest dict at {path} has no 'indices' key: {list(payload.keys())}")
        indices = torch.as_tensor(payload["indices"], dtype=torch.long)
    elif isinstance(payload, (torch.Tensor, list, tuple)):
        indices = torch.as_tensor(payload, dtype=torch.long)
    else:
        raise TypeError(f"Unsupported manifest type {type(payload)} at {path}")

    if indices.ndim != 1 or indices.numel() == 0:
        raise ValueError(f"Manifest indices at {path} must be non-empty 1D tensor, got shape {tuple(indices.shape)}")
    return indices.long()


class Camelyon17StreamDataset(Dataset):
    """Deterministic online evaluation stream over Camelyon17-WILDS global patch indices.

    Each item yields `(image, label, hospital_id, slide_id)` where:
      - `hospital_id` in `{1, 2}` denotes held-out target hospitals
      - `hospital_id` in `{0, 3, 4}` denotes source hospitals (e.g. inserted id_val patches for forgetting)
    """

    def __init__(
        self,
        root_dir: str | Path,
        manifest_path: str | Path | None = None,
        indices: Sequence[int] | torch.Tensor | None = None,
        seed: int = 42,
        max_per_hospital: int = 15000,
        target_hospitals: Sequence[int] = CAMELYON17_TARGET_HOSPITALS,
        image_size: int = 224,
        transform: transforms.Compose | None = None,
        wilds_dataset=None,
    ):
        self.dataset = (
            wilds_dataset
            if wilds_dataset is not None
            else load_wilds_camelyon17(root_dir=root_dir, download=False)
        )
        self.transform = (
            transform
            if transform is not None
            else build_camelyon17_transform(image_size=image_size)
        )

        metadata = self.dataset.metadata_array
        num_total = len(self.dataset)

        if manifest_path is not None and str(manifest_path) != "":
            self.indices = load_manifest_indices(manifest_path)
        elif indices is not None:
            self.indices = torch.as_tensor(indices, dtype=torch.long)
        else:
            # Default mixed target stream (capped per target hospital and interleaved)
            gen = torch.Generator().manual_seed(seed)
            hospital_ids = metadata[:, 0].long()
            sampled_parts = []
            for h_id in target_hospitals:
                h_indices = torch.where(hospital_ids == int(h_id))[0]
                perm = torch.randperm(len(h_indices), generator=gen)
                cap = min(len(h_indices), max_per_hospital) if max_per_hospital > 0 else len(h_indices)
                sampled_parts.append(h_indices[perm[:cap]])
            combined = torch.cat(sampled_parts, dim=0)
            self.indices = combined[torch.randperm(len(combined), generator=gen)]

        if int(self.indices.min().item()) < 0 or int(self.indices.max().item()) >= num_total:
            raise IndexError(
                f"Manifest index out of range [0, {num_total - 1}]: "
                f"min={self.indices.min().item()}, max={self.indices.max().item()}"
            )

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, index: int):
        global_idx = int(self.indices[index].item())
        image, label, metadata = self.dataset[global_idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = self.transform(image)
        hospital_id = int(metadata[0].item())
        slide_id = int(metadata[1].item())
        return image, int(label.item()), hospital_id, slide_id


class Camelyon17FisherDataset(Dataset):
    """Source-domain (`id_val`) dataset used by EATA to estimate Fisher diagonal importance."""

    def __init__(
        self,
        root_dir: str | Path,
        fisher_size: int = 2000,
        seed: int = 42,
        image_size: int = 224,
        transform: transforms.Compose | None = None,
        wilds_dataset=None,
    ):
        base_dataset = (
            wilds_dataset
            if wilds_dataset is not None
            else load_wilds_camelyon17(root_dir=root_dir, download=False)
        )
        self.transform = (
            transform
            if transform is not None
            else build_camelyon17_transform(image_size=image_size)
        )

        if hasattr(base_dataset, "split_dict") and "id_val" in base_dataset.split_dict:
            split_mask = base_dataset.split_array == base_dataset.split_dict["id_val"]
            source_indices = torch.where(torch.as_tensor(split_mask))[0]
        else:
            hospital_ids = base_dataset.metadata_array[:, 0].long()
            mask = torch.zeros_like(hospital_ids, dtype=torch.bool)
            for h_id in CAMELYON17_SOURCE_HOSPITALS:
                mask |= hospital_ids == h_id
            source_indices = torch.where(mask)[0]

        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(source_indices), generator=gen)
        take = min(fisher_size, len(source_indices))
        self.indices = source_indices[perm[:take]]
        self.dataset = base_dataset

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, index: int):
        global_idx = int(self.indices[index].item())
        image, label, _ = self.dataset[global_idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        return self.transform(image), int(label.item())


def _sample_with_prevalence(
    pool_indices: torch.Tensor,
    labels: torch.Tensor,
    tumor_ratio: float,
    max_samples: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Subsample `pool_indices` to achieve target `tumor_ratio` without replacement."""
    if not (0.0 < tumor_ratio < 1.0):
        raise ValueError(f"tumor_ratio must be in (0, 1), got {tumor_ratio}")
    pool_labels = labels[pool_indices]
    pos_pool = pool_indices[pool_labels == 1]
    neg_pool = pool_indices[pool_labels == 0]

    # Largest total N <= max_samples such that round(N * r) <= |pos| and N - round(N * r) <= |neg|
    max_by_pos = int(len(pos_pool) / tumor_ratio)
    max_by_neg = int(len(neg_pool) / (1.0 - tumor_ratio))
    total = min(max_samples, max_by_pos, max_by_neg)
    n_pos = min(int(round(total * tumor_ratio)), len(pos_pool))
    n_neg = min(total - n_pos, len(neg_pool))

    pos_pick = pos_pool[torch.randperm(len(pos_pool), generator=generator)[:n_pos]]
    neg_pick = neg_pool[torch.randperm(len(neg_pool), generator=generator)[:n_neg]]
    combined = torch.cat([pos_pick, neg_pick], dim=0)
    return combined[torch.randperm(len(combined), generator=generator)]


def _select_balanced_val_slides(
    all_h_slides: list[int],
    slide_ids_h: torch.Tensor,
    labels_h: torch.Tensor,
    val_slides_per_hospital: int,
    cap_per_hospital: int,
) -> list[int]:
    """Select `val_slides_per_hospital` slides whose combined tumor prevalence matches the hospital prior (~0.50)."""
    n_slides = len(all_h_slides)
    if n_slides <= val_slides_per_hospital:
        raise ValueError(
            f"Hospital has only {n_slides} slides; cannot hold out {val_slides_per_hospital}."
        )
    total_h = int(labels_h.numel())
    hosp_prev = float(labels_h.float().mean().item()) if total_h > 0 else 0.5
    ideal_val_size = (val_slides_per_hospital / n_slides) * total_h
    min_eval_required = min(cap_per_hospital, int(0.5 * total_h))

    slide_counts: dict[int, tuple[int, int]] = {}
    for s_id in all_h_slides:
        m = slide_ids_h == s_id
        slide_counts[s_id] = (int(m.sum().item()), int(labels_h[m].sum().item()))

    total_pos = sum(pos for _, pos in slide_counts.values())
    candidates: list[tuple[bool, float, tuple[int, ...]]] = []
    for combo in itertools.combinations(all_h_slides, val_slides_per_hospital):
        v_cnt = sum(slide_counts[s][0] for s in combo)
        v_pos = sum(slide_counts[s][1] for s in combo)
        e_cnt = total_h - v_cnt
        e_pos = total_pos - v_pos
        if v_cnt == 0 or e_cnt == 0:
            continue
        v_prev = v_pos / v_cnt
        e_prev = e_pos / e_cnt
        is_infeasible = not (0.25 <= v_prev <= 0.75 and e_cnt >= min_eval_required)
        size_penalty = 0.05 * abs(v_cnt - ideal_val_size) / max(ideal_val_size, 1.0)
        score = abs(v_prev - hosp_prev) + abs(e_prev - hosp_prev) + size_penalty
        candidates.append((is_infeasible, round(score, 12), combo))

    if not candidates:
        return list(all_h_slides[:val_slides_per_hospital])
    candidates.sort()
    return list(candidates[0][2])


def build_all_camelyon17_manifests(
    output_dir: str | Path,
    root_dir: str | Path | None = None,
    wilds_dataset=None,
    existing_val_manifest: str | Path | None = None,
    val_slides_per_hospital: int = 2,
    balance_val_hospitals: bool = True,
    cap_per_hospital: int = 15000,
    forgetting_source_cap: int = 15000,
    seeds: Sequence[int] = (42, 123, 999),
    prevalence_pairs: Sequence[tuple[float, float]] = (
        (0.20, 0.80),
        (0.80, 0.20),
        (0.10, 0.90),
        (0.90, 0.10),
    ),
) -> dict:
    """Build slide-disjoint validation and evaluation stream `.pt` manifests for all CMP784 experiments."""
    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    dataset = (
        wilds_dataset
        if wilds_dataset is not None
        else load_wilds_camelyon17(root_dir=root_dir, download=False)
    )
    metadata = dataset.metadata_array.long()
    hospital_ids = metadata[:, 0]
    slide_ids = metadata[:, 1]
    labels = dataset.y_array.long()

    # 1. Determine validation slides vs strictly disjoint evaluation slides per target hospital
    val_slides_by_hosp: dict[int, list[int]] = {}
    eval_slides_by_hosp: dict[int, list[int]] = {}

    if existing_val_manifest is not None and Path(existing_val_manifest).expanduser().exists():
        val_indices = load_manifest_indices(existing_val_manifest)
        for h_id in CAMELYON17_TARGET_HOSPITALS:
            all_h_slides = sorted(torch.unique(slide_ids[hospital_ids == h_id]).tolist())
            used_val_slides = sorted(
                torch.unique(slide_ids[val_indices][hospital_ids[val_indices] == h_id]).tolist()
            )
            val_slides_by_hosp[h_id] = used_val_slides
            eval_slides_by_hosp[h_id] = [s for s in all_h_slides if s not in used_val_slides]
    else:
        val_parts = []
        for h_id in CAMELYON17_TARGET_HOSPITALS:
            h_mask = hospital_ids == h_id
            all_h_slides = sorted(torch.unique(slide_ids[h_mask]).tolist())
            val_slides = _select_balanced_val_slides(
                all_h_slides=all_h_slides,
                slide_ids_h=slide_ids[h_mask],
                labels_h=labels[h_mask],
                val_slides_per_hospital=val_slides_per_hospital,
                cap_per_hospital=cap_per_hospital,
            )
            eval_slides = [s for s in all_h_slides if s not in val_slides]
            val_slides_by_hosp[h_id] = val_slides
            eval_slides_by_hosp[h_id] = eval_slides
            mask = h_mask & torch.isin(slide_ids, torch.tensor(val_slides, dtype=torch.long))
            val_parts.append(torch.where(mask)[0])
        val_gen = torch.Generator().manual_seed(0)
        if balance_val_hospitals and len(val_parts) > 1:
            val_cap = min(int(p.numel()) for p in val_parts)
            val_parts = [
                p[torch.randperm(len(p), generator=val_gen)[:val_cap]]
                for p in val_parts
            ]
        val_raw = torch.cat(val_parts, dim=0)
        val_indices = val_raw[torch.randperm(len(val_raw), generator=val_gen)]

    # Strict slide-disjoint assertion across validation and evaluation pools
    eval_pool_by_hosp: dict[int, torch.Tensor] = {}
    for h_id in CAMELYON17_TARGET_HOSPITALS:
        overlap = set(val_slides_by_hosp[h_id]) & set(eval_slides_by_hosp[h_id])
        assert not overlap, f"Slide leakage detected in hospital {h_id}: {overlap}"
        mask = (hospital_ids == h_id) & torch.isin(
            slide_ids, torch.tensor(eval_slides_by_hosp[h_id], dtype=torch.long)
        )
        eval_pool_by_hosp[h_id] = torch.where(mask)[0]

    # Source id_val pool for forgetting (`potpourri+` analog)
    if hasattr(dataset, "split_dict") and "id_val" in dataset.split_dict:
        id_val_mask = torch.as_tensor(dataset.split_array == dataset.split_dict["id_val"])
        id_val_pool = torch.where(id_val_mask)[0]
    else:
        src_mask = torch.isin(hospital_ids, torch.tensor(CAMELYON17_SOURCE_HOSPITALS))
        id_val_pool = torch.where(src_mask)[0]

    def _summarize(idx_tensor: torch.Tensor) -> dict:
        h = hospital_ids[idx_tensor]
        y = labels[idx_tensor].float()
        per_h = {}
        for h_val in sorted(torch.unique(h).tolist()):
            m = h == h_val
            per_h[str(h_val)] = {
                "count": int(m.sum().item()),
                "tumor_fraction": round(float(y[m].mean().item()), 4),
            }
        return {
            "total": int(idx_tensor.numel()),
            "unique": int(torch.unique(idx_tensor).numel()),
            "overall_tumor_fraction": round(float(y.mean().item()), 4),
            "per_hospital": per_h,
        }

    manifest_records: dict[str, dict] = {}

    def _save_manifest(filename: str, tensor: torch.Tensor):
        assert tensor.numel() == torch.unique(tensor).numel(), f"Duplicate indices in {filename}"
        # Verify zero overlap with validation slides for target hospitals
        target_mask = torch.isin(hospital_ids[tensor], torch.tensor(CAMELYON17_TARGET_HOSPITALS))
        if filename != "validation_indices.pt" and target_mask.any():
            for h_id in CAMELYON17_TARGET_HOSPITALS:
                h_mask = hospital_ids[tensor] == h_id
                if h_mask.any():
                    used_slides = set(torch.unique(slide_ids[tensor[h_mask]]).tolist())
                    assert used_slides.isdisjoint(set(val_slides_by_hosp[h_id])), (
                        f"Validation slide leaked into {filename} for hospital {h_id}!"
                    )
        target_file = out_path / filename
        torch.save(tensor.long(), target_file)
        manifest_records[filename] = _summarize(tensor)

    # Save validation stream
    _save_manifest("validation_indices.pt", val_indices)

    for seed in seeds:
        gen = torch.Generator().manual_seed(int(seed))
        h1_pool = eval_pool_by_hosp[1]
        h2_pool = eval_pool_by_hosp[2]

        c1 = min(cap_per_hospital, len(h1_pool))
        c2 = min(cap_per_hospital, len(h2_pool))
        h1_pick = h1_pool[torch.randperm(len(h1_pool), generator=gen)[:c1]]
        h2_pick = h2_pool[torch.randperm(len(h2_pool), generator=gen)[:c2]]

        # 2. Main mixed evaluation stream (interleaved at random)
        combined = torch.cat([h1_pick, h2_pick], dim=0)
        mixed_stream = combined[torch.randperm(len(combined), generator=gen)]
        _save_manifest(f"evaluation_stream_seed_{seed}.pt", mixed_stream)

        # 3. Single-hospital streams (unmixed reference)
        _save_manifest(f"single_hospital_1_seed_{seed}.pt", h1_pick)
        _save_manifest(f"single_hospital_2_seed_{seed}.pt", h2_pick)

        # 4. Hospital-grouped sequential streams (stream-order ablation)
        _save_manifest(
            f"hospital_grouped_h1_then_h2_seed_{seed}.pt",
            torch.cat([h1_pick, h2_pick], dim=0),
        )
        _save_manifest(
            f"hospital_grouped_h2_then_h1_seed_{seed}.pt",
            torch.cat([h2_pick, h1_pick], dim=0),
        )

        # 5. Forgetting (`potpourri+` analog: target stream + inserted id_val source patches)
        c_src = min(forgetting_source_cap, len(id_val_pool))
        src_pick = id_val_pool[torch.randperm(len(id_val_pool), generator=gen)[:c_src]]
        forgetting_all = torch.cat([h1_pick, h2_pick, src_pick], dim=0)
        forgetting_stream = forgetting_all[torch.randperm(len(forgetting_all), generator=gen)]
        _save_manifest(f"forgetting_stream_seed_{seed}.pt", forgetting_stream)

        # 6. Synthetic tumor-prevalence shifted streams
        for p1, p2 in prevalence_pairs:
            gen_prev = torch.Generator().manual_seed(int(seed) + int(round(p1 * 1000)) * 31 + int(round(p2 * 100)))
            h1_prev = _sample_with_prevalence(h1_pool, labels, p1, cap_per_hospital, gen_prev)
            h2_prev = _sample_with_prevalence(h2_pool, labels, p2, cap_per_hospital, gen_prev)
            prev_all = torch.cat([h1_prev, h2_prev], dim=0)
            prev_stream = prev_all[torch.randperm(len(prev_all), generator=gen_prev)]
            tag = f"h1_{int(round(p1 * 100)):02d}_h2_{int(round(p2 * 100)):02d}"
            _save_manifest(f"prevalence_{tag}_seed_{seed}.pt", prev_stream)

    summary = {
        "val_slides_by_hospital": {str(k): v for k, v in val_slides_by_hosp.items()},
        "eval_slides_by_hospital": {str(k): v for k, v in eval_slides_by_hosp.items()},
        "manifests": manifest_records,
    }
    with open(out_path / "manifests_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
