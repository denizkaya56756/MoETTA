"""Frequency-based Decentralized Adaptation (FreDA) for heterogeneous/mixed TTA streams.

Reference:
  Su et al., "Un-mixing Test-time Adaptation under Heterogeneous Data Streams" (arXiv:2411.15173)
  Official repository reference: https://github.com/kiwi12138/FreDA

Adapted for ViT/CNN normalization-layer online test-time adaptation in MoETTA:
  - Performs 2D FFT high-frequency amplitude extraction and Fourier amplitude perturbation in [0, 1] pixel space
    (unnormalizing ImageNet-normalized tensors before FFT and re-normalizing before backbone forward).
  - Shares the frozen backbone weights across K local cluster models while maintaining independent per-cluster
    normalization affine parameters and optimizers (mathematically identical to K full model clones at ~1/K VRAM).
  - Strictly returns pre-update predictions on each incoming batch (online evaluation protocol).
  - Exports per-sample Fourier cluster assignments (`export_routing_and_experts`) for direct NMI comparison
    against MoETTA's learned LayerNorm routers via `scripts/analyze_routing.py`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def extract_high_freq_features(x_01: torch.Tensor) -> torch.Tensor:
    """Extract flattened high-frequency 2D FFT amplitude spectrum features (Eq. 1-2 of FreDA).

    Mask M(u, v) = 1[(u < H/4 or u >= 3H/4) or (v < W/4 or v >= 3W/4)] after `fftshift`,
    zeroing the central low-frequency [H/4 : 3H/4, W/4 : 3W/4] region.
    Omitting the identically-zero central entries preserves exact pairwise L2 distances.
    """
    b, c, h, w = x_01.shape
    fft_amp = torch.fft.fftshift(
        torch.fft.fft2(x_01.float(), dim=(-2, -1)),
        dim=(-2, -1),
    ).abs()

    h_low, h_high = h // 4, (3 * h) // 4
    w_low, w_high = w // 4, (3 * w) // 4

    mask = torch.ones((h, w), dtype=torch.bool, device=x_01.device)
    mask[h_low:h_high, w_low:w_high] = False
    hf_only = fft_amp[:, :, mask]  # [B, C, N_hf]
    return hf_only.reshape(b, -1)


def initialize_centroids(
    features: torch.Tensor,
    n_clusters: int,
    perturbation_scale: float = 0.1,
) -> torch.Tensor:
    """K-Means++ centroid initialization with small-batch fallback (BS < K)."""
    n_samples, n_features = features.shape
    device = features.device

    if n_samples >= n_clusters:
        centroids = torch.zeros((n_clusters, n_features), device=device, dtype=features.dtype)
        first_idx = int(torch.randint(0, n_samples, (1,), device=device).item())
        centroids[0] = features[first_idx]
        for i in range(1, n_clusters):
            dists = torch.cdist(features, centroids[:i], p=2.0).min(dim=1).values
            dist_sum = dists.sum()
            if float(dist_sum.item()) > 1e-12:
                probs = (dists / dist_sum).clamp_min(0.0)
                next_idx = int(torch.multinomial(probs, 1).item())
            else:
                next_idx = int(torch.randint(0, n_samples, (1,), device=device).item())
            centroids[i] = features[next_idx]
        return centroids

    indices = torch.randint(0, n_samples, (n_clusters,), device=device)
    centroids = features[indices].clone()
    if n_clusters > 1:
        scale = perturbation_scale * (features.std().clamp_min(1e-3))
        noise = torch.randn_like(centroids) * scale
        noise[0].zero_()
        centroids = centroids + noise
    return centroids


def kmeans_torch(
    features: torch.Tensor,
    centroids: torch.Tensor,
    n_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Iterative K-Means clustering in PyTorch matching `kiwi12138/FreDA`."""
    n_clusters = centroids.shape[0]
    updated = centroids.clone()
    labels = torch.zeros(features.shape[0], dtype=torch.long, device=features.device)

    for _ in range(n_iters):
        distances = torch.cdist(features, updated, p=2.0)
        labels = torch.argmin(distances, dim=1)
        for k in range(n_clusters):
            mask = labels == k
            if mask.any():
                updated[k] = features[mask].mean(dim=0)

    return labels, updated


def synthesize_fourier_augmented(
    samples_01: torch.Tensor,
    aug_alpha: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perturb Fourier amplitude spectrum while preserving phase in [0, 1] pixel space (Eq. 8-9)."""
    n = samples_01.shape[0]
    device = samples_01.device
    fft_vals = torch.fft.fft2(samples_01.float(), dim=(-2, -1))
    phases = torch.angle(fft_vals)
    amplitudes = torch.abs(fft_vals)

    rand_indices = torch.randint(0, n, (n,), device=device)
    sel_amp = amplitudes[rand_indices]
    sel_pha = phases[rand_indices]

    perturb = 1.0 + aug_alpha * torch.randn_like(sel_amp)
    combined_amp = perturb * sel_amp
    syn_fft = torch.polar(combined_amp, sel_pha)
    syn_01 = torch.fft.ifft2(syn_fft, dim=(-2, -1)).real.clamp(0.0, 1.0)
    return syn_01.to(samples_01.dtype), rand_indices


def update_model_probs(
    current_probs: torch.Tensor | None,
    new_probs: torch.Tensor,
    momentum: float = 0.9,
) -> torch.Tensor | None:
    if new_probs.size(0) == 0:
        return current_probs
    with torch.no_grad():
        batch_mean = new_probs.mean(0).detach()
        if current_probs is None:
            return batch_mean
        return momentum * current_probs + (1.0 - momentum) * batch_mean


def configure_model(model: nn.Module) -> nn.Module:
    """Configure backbone so only normalization affine parameters are adapted."""
    model.eval()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        elif isinstance(m, nn.BatchNorm1d):
            m.train()
            m.requires_grad_(True)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            m.requires_grad_(True)
    return model


class FreDA(nn.Module):
    """Frequency-based Decentralized Adaptation (FreDA) online TTA wrapper."""

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        lr: float = 1e-4,
        momentum: float = 0.9,
        n_clusters: int = 4,
        cluster_size: int = 0,
        kmeans_size: int = 512,
        kmeans_iters: int = 10,
        comm_interval: int = 10,
        e_margin_coeff: float = 0.4,
        d_margin: float = 0.85,
        aug_alpha: float = 0.1,
        aug_weight: float = 0.5,
        fisher_alpha: float = 0.0,
        fishers: dict | None = None,
        batch_size_hint: int = 32,
        log_routing: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        assert n_clusters >= 1, "n_clusters must be >= 1"
        assert comm_interval >= 1, "comm_interval must be >= 1"

        self.device = torch.device(device)
        self.model = configure_model(model).to(self.device)
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.n_clusters = int(n_clusters)
        self.max_samples_per_cluster = int(cluster_size) if cluster_size > 0 else max(int(batch_size_hint), 1)
        self.kmeans_size = int(kmeans_size)
        self.kmeans_iters = int(kmeans_iters)
        self.comm_interval = int(comm_interval)
        self.e_margin = float(e_margin_coeff) * math.log(self.num_classes)
        self.d_margin = float(d_margin)
        self.aug_alpha = float(aug_alpha)
        self.aug_weight = float(aug_weight)
        self.fisher_alpha = float(fisher_alpha)
        self.fishers = fishers
        self.log_routing = bool(log_routing)

        self.register_buffer(
            "_img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )

        # Collect normalization modules with trainable affine parameters
        self.norm_modules: list[nn.Module] = []
        self.norm_names: list[str] = []
        for nm, mod in self.model.named_modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                if getattr(mod, "weight", None) is not None and getattr(mod, "bias", None) is not None:
                    self.norm_modules.append(mod)
                    self.norm_names.append(nm)

        if not self.norm_modules:
            raise ValueError("FreDA found no normalization layers with affine parameters in backbone.")

        # Frozen source anchor (shared reference for reset & parameter shift analysis)
        self.source_weights = [mod.weight.detach().clone() for mod in self.norm_modules]
        self.source_biases = [mod.bias.detach().clone() for mod in self.norm_modules]

        # Global normalization parameters + optimizer (used during warm-up & periodic aggregation)
        self.global_weights = nn.ParameterList(
            [nn.Parameter(w.clone(), requires_grad=True) for w in self.source_weights]
        )
        self.global_biases = nn.ParameterList(
            [nn.Parameter(b.clone(), requires_grad=True) for b in self.source_biases]
        )
        self.global_optimizer = torch.optim.SGD(
            [*self.global_weights, *self.global_biases],
            lr=self.lr,
            momentum=self.momentum,
        )

        # K decentralized local cluster parameter sets + independent optimizers
        self.cluster_weights = nn.ModuleList(
            [
                nn.ParameterList([nn.Parameter(w.clone(), requires_grad=True) for w in self.source_weights])
                for _ in range(self.n_clusters)
            ]
        )
        self.cluster_biases = nn.ModuleList(
            [
                nn.ParameterList([nn.Parameter(b.clone(), requires_grad=True) for b in self.source_biases])
                for _ in range(self.n_clusters)
            ]
        )
        self.cluster_optimizers = [
            torch.optim.SGD(
                [*self.cluster_weights[k], *self.cluster_biases[k]],
                lr=self.lr,
                momentum=self.momentum,
            )
            for k in range(self.n_clusters)
        ]

        # Dynamic state
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self.step_count = 0
        self.fedcount = 1
        self.centroids: torch.Tensor | None = None
        self.memory_pool_features: torch.Tensor | None = None
        self.cluster_sample_dict: dict[int, list[tuple[torch.Tensor, int]]] = {
            k: [] for k in range(self.n_clusters)
        }
        self.global_model_probs: torch.Tensor | None = None
        self.cluster_model_probs: list[torch.Tensor | None] = [None for _ in range(self.n_clusters)]
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0
        self.seen_cnt = 0
        self.cluster_load_counts = torch.zeros(self.n_clusters, dtype=torch.long)
        self.selected_cluster_history: list[torch.Tensor] = []

    def reset(self) -> None:
        with torch.no_grad():
            for idx, (sw, sb) in enumerate(zip(self.source_weights, self.source_biases)):
                self.global_weights[idx].copy_(sw)
                self.global_biases[idx].copy_(sb)
                for k in range(self.n_clusters):
                    self.cluster_weights[k][idx].copy_(sw)
                    self.cluster_biases[k][idx].copy_(sb)
        self.global_optimizer = torch.optim.SGD(
            [*self.global_weights, *self.global_biases],
            lr=self.lr,
            momentum=self.momentum,
        )
        self.cluster_optimizers = [
            torch.optim.SGD(
                [*self.cluster_weights[k], *self.cluster_biases[k]],
                lr=self.lr,
                momentum=self.momentum,
            )
            for k in range(self.n_clusters)
        ]
        self._activate_params(self.global_weights, self.global_biases)
        self._init_runtime_state()

    def _activate_params(self, weights: nn.ParameterList, biases: nn.ParameterList) -> None:
        """Bind a cluster's (or global) normalization Parameters onto the shared backbone."""
        for mod, w, b in zip(self.norm_modules, weights, biases):
            mod._parameters["weight"] = w
            mod._parameters["bias"] = b

    def _unnormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return (x_norm * self._img_std + self._img_mean).clamp(0.0, 1.0)

    def _normalize(self, x_01: torch.Tensor) -> torch.Tensor:
        return (x_01 - self._img_mean) / self._img_std

    def _update_kmeans_clusters(self, hf_features: torch.Tensor) -> torch.Tensor:
        if self.memory_pool_features is None:
            self.memory_pool_features = hf_features.detach()
        else:
            self.memory_pool_features = torch.cat(
                [self.memory_pool_features, hf_features.detach()], dim=0
            )[-self.kmeans_size :]

        if self.centroids is None:
            self.centroids = initialize_centroids(self.memory_pool_features, self.n_clusters)

        labels, updated_centroids = kmeans_torch(
            self.memory_pool_features,
            self.centroids,
            n_iters=self.kmeans_iters,
        )
        self.centroids = updated_centroids.detach()
        return labels[-hf_features.shape[0] :]

    def _compute_ewc_loss(self, weights: nn.ParameterList, biases: nn.ParameterList) -> torch.Tensor:
        if self.fishers is None or self.fisher_alpha <= 0.0:
            return torch.tensor(0.0, device=self.device)
        ewc_loss = torch.tensor(0.0, device=self.device)
        for nm, w, b in zip(self.norm_names, weights, biases):
            w_key = f"{nm}.weight"
            b_key = f"{nm}.bias"
            if w_key in self.fishers:
                ewc_loss = ewc_loss + self.fisher_alpha * (
                    self.fishers[w_key][0] * (w - self.fishers[w_key][1]) ** 2
                ).sum()
            if b_key in self.fishers:
                ewc_loss = ewc_loss + self.fisher_alpha * (
                    self.fishers[b_key][0] * (b - self.fishers[b_key][1]) ** 2
                ).sum()
        return ewc_loss

    def _adapt_on_pool(
        self,
        pool_samples: torch.Tensor,
        logits: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        running_probs: torch.Tensor | None,
        weights: nn.ParameterList,
        biases: nn.ParameterList,
    ) -> torch.Tensor | None:
        """Select reliable non-redundant samples, synthesize Fourier-perturbed views, and update."""
        entropys = softmax_entropy(logits)
        filter_ids_1 = torch.where(entropys < self.e_margin)[0]
        self.num_samples_update_1 += int(filter_ids_1.numel())

        if filter_ids_1.numel() == 0:
            optimizer.zero_grad()
            return running_probs

        probs_1 = logits[filter_ids_1].softmax(1)
        if running_probs is not None:
            cos_sim = F.cosine_similarity(
                running_probs.unsqueeze(0),
                probs_1.detach(),
                dim=1,
            )
            keep_2 = torch.where(torch.abs(cos_sim) < self.d_margin)[0]
            selected_ids = filter_ids_1[keep_2]
        else:
            selected_ids = filter_ids_1

        updated_probs = update_model_probs(running_probs, logits[selected_ids].softmax(1))
        self.num_samples_update_2 += int(selected_ids.numel())

        if selected_ids.numel() == 0:
            optimizer.zero_grad()
            return updated_probs

        selected_entropys = entropys[selected_ids]
        loss = selected_entropys.mean(0)

        if self.aug_weight > 0.0:
            sel_01 = self._unnormalize(pool_samples[selected_ids].detach())
            syn_01, rand_idx = synthesize_fourier_augmented(sel_01, aug_alpha=self.aug_alpha)
            syn_norm = self._normalize(syn_01)
            syn_preds = self.model(syn_norm)
            pseudo_labels = logits[selected_ids][rand_idx].argmax(dim=1).detach()
            syn_loss = F.cross_entropy(syn_preds, pseudo_labels)
            loss = loss + self.aug_weight * syn_loss

        if self.fishers is not None and self.fisher_alpha > 0.0:
            loss = loss + self._compute_ewc_loss(weights, biases)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return updated_probs

    @torch.enable_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        batch_size = x.shape[0]
        self.seen_cnt += batch_size

        # Step 1 & 2: High-frequency Fourier feature extraction + dynamic K-Means clustering
        x_01 = self._unnormalize(x.detach())
        hf_features = extract_high_freq_features(x_01)
        cluster_assignments = self._update_kmeans_clusters(hf_features)  # [B]
        self.step_count += 1

        counts = torch.bincount(cluster_assignments.detach().cpu(), minlength=self.n_clusters)
        self.cluster_load_counts += counts
        if self.log_routing:
            self.selected_cluster_history.append(cluster_assignments.detach().to(torch.uint8).cpu())

        # Push current batch samples into per-cluster FIFO pools (never evicting current-batch items)
        effective_cap = max(self.max_samples_per_cluster, batch_size)
        for idx_in_batch in range(batch_size):
            k = int(cluster_assignments[idx_in_batch].item())
            self.cluster_sample_dict[k].append((x[idx_in_batch].detach(), idx_in_batch))
            while len(self.cluster_sample_dict[k]) > effective_cap:
                self.cluster_sample_dict[k].pop(0)

        decentralized_ready = any(
            len(samples) >= self.max_samples_per_cluster
            for samples in self.cluster_sample_dict.values()
        )

        if decentralized_ready:
            all_preds: list[torch.Tensor] = []
            all_indices: list[int] = []

            for k in range(self.n_clusters):
                pool_entries = self.cluster_sample_dict[k]
                if not pool_entries:
                    continue

                pool_imgs, pool_batch_indices = zip(*pool_entries)
                pool_tensor = torch.stack(pool_imgs, dim=0)

                self._activate_params(self.cluster_weights[k], self.cluster_biases[k])
                local_preds = self.model(pool_tensor)

                # Strict pre-update online protocol: capture current batch predictions BEFORE step()
                batch_numbers = int((cluster_assignments == k).sum().item())
                if batch_numbers > 0:
                    all_preds.append(local_preds[-batch_numbers:].detach())
                    all_indices.extend(pool_batch_indices[-batch_numbers:])

                self.cluster_model_probs[k] = self._adapt_on_pool(
                    pool_samples=pool_tensor,
                    logits=local_preds,
                    optimizer=self.cluster_optimizers[k],
                    running_probs=self.cluster_model_probs[k],
                    weights=self.cluster_weights[k],
                    biases=self.cluster_biases[k],
                )

            # Step 5: Periodic global aggregation & broadcast (Algorithm 1 Lines 23-25, Eq. 5-6)
            if self.fedcount % self.comm_interval == 0:
                total_pool = sum(len(s) for s in self.cluster_sample_dict.values())
                if total_pool > 0:
                    with torch.no_grad():
                        for p_idx in range(len(self.norm_modules)):
                            agg_w = torch.zeros_like(self.global_weights[p_idx])
                            agg_b = torch.zeros_like(self.global_biases[p_idx])
                            for k in range(self.n_clusters):
                                n_k = len(self.cluster_sample_dict[k])
                                if n_k == 0:
                                    # Keep unvisited cluster anchored at previous global weight
                                    continue
                                ratio = n_k / total_pool
                                agg_w.add_(self.cluster_weights[k][p_idx].data, alpha=ratio)
                                agg_b.add_(self.cluster_biases[k][p_idx].data, alpha=ratio)
                            # Account for any empty cluster share using current global anchor
                            active_total = sum(len(self.cluster_sample_dict[k]) for k in range(self.n_clusters))
                            if active_total < total_pool:
                                rem = (total_pool - active_total) / total_pool
                                agg_w.add_(self.global_weights[p_idx].data, alpha=rem)
                                agg_b.add_(self.global_biases[p_idx].data, alpha=rem)

                            self.global_weights[p_idx].data.copy_(agg_w)
                            self.global_biases[p_idx].data.copy_(agg_b)
                            for k in range(self.n_clusters):
                                self.cluster_weights[k][p_idx].data.copy_(agg_w)
                                self.cluster_biases[k][p_idx].data.copy_(agg_b)

            self.fedcount += 1
            preds_cat = torch.cat(all_preds, dim=0)
            order = torch.argsort(torch.tensor(all_indices, device=preds_cat.device, dtype=torch.long))
            sorted_preds = preds_cat[order]
            return sorted_preds.detach()

        # Warm-up fallback when batch_size < max_samples_per_cluster and no cluster buffer is full yet
        self._activate_params(self.global_weights, self.global_biases)
        outputs = self.model(x)
        pre_update_outputs = outputs.detach()

        self.global_model_probs = self._adapt_on_pool(
            pool_samples=x,
            logits=outputs,
            optimizer=self.global_optimizer,
            running_probs=self.global_model_probs,
            weights=self.global_weights,
            biases=self.global_biases,
        )
        # Keep local clusters synchronized with warm-up global updates before decentralization begins
        with torch.no_grad():
            for p_idx in range(len(self.norm_modules)):
                for k in range(self.n_clusters):
                    self.cluster_weights[k][p_idx].data.copy_(self.global_weights[p_idx].data)
                    self.cluster_biases[k][p_idx].data.copy_(self.global_biases[p_idx].data)

        return pre_update_outputs

    @torch.no_grad()
    def export_routing_and_experts(self) -> dict:
        """Export per-sample Fourier cluster assignments & local cluster norm shifts for `analyze_routing.py`."""
        if self.selected_cluster_history:
            selected = torch.cat(self.selected_cluster_history, dim=0).unsqueeze(1)  # [N, 1]
        else:
            selected = torch.empty((0, 1), dtype=torch.uint8)

        # Export final-norm (last normalization module) per-cluster affine shifts [1, K, D]
        last_idx = len(self.norm_modules) - 1
        sw = self.source_weights[last_idx].detach().cpu().float()
        sb = self.source_biases[last_idx].detach().cpu().float()
        delta_w = torch.stack(
            [self.cluster_weights[k][last_idx].detach().cpu().float() - sw for k in range(self.n_clusters)],
            dim=0,
        ).unsqueeze(0)
        delta_b = torch.stack(
            [self.cluster_biases[k][last_idx].detach().cpu().float() - sb for k in range(self.n_clusters)],
            dim=0,
        ).unsqueeze(0)

        return {
            "method": "freda_fourier_kmeans",
            "layer_indices": [0],
            "num_expert": int(self.n_clusters),
            "topk": 1,
            "self_router": False,
            "selected_experts": selected,
            "expert_load_counts": self.cluster_load_counts.unsqueeze(0).clone(),
            "experts_weight": delta_w,
            "experts_bias": delta_b,
            "shared_weight": sw.unsqueeze(0),
            "shared_bias": sb.unsqueeze(0),
            "filtered_cnt": int(self.seen_cnt - self.num_samples_update_2),
            "seen_cnt": int(self.seen_cnt),
            "comm_interval": int(self.comm_interval),
            "kmeans_size": int(self.kmeans_size),
        }
