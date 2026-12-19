import math
import time
import torch
import torch.nn as nn
from torch.utils.data import Subset
import timm
from tqdm import tqdm
import wandb
from loguru import logger

try:
    import ray.tune as tune
except ImportError:
    tune = None

from config import Config
from src.checkpoint_utils import load_finetuned_checkpoint
from src.evaluation import OnlinePathologyEvaluator, save_run_artifacts
from src.utils import (
    wandb_log,
    deterministic,
    show_config,
    timer,
    mem_trace,
    CumulativeTimer,
    count_correct,
    get_logger,
)
from src.adaptation import tent
from src.adaptation import eata
from src.adaptation import sar
from src.adaptation import deyo
from src.adaptation.sam import SAM
from src.dataset.dataset import get_data, prepare_test_data
from src.adaptation.moetta import MoETTA
from src.adaptation.moe_normalization import switch_to_MoE


def resolve_device(requested_device: str) -> torch.device:
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(
            f"Requested device '{requested_device}' is unavailable; falling back to CPU."
        )
        return torch.device("cpu")
    return torch.device(requested_device)


def _snapshot_trainable_params(model) -> dict[str, torch.Tensor]:
    """Snapshot trainable parameter tensors on CPU for end-of-run ||Δθ|| / ||θ|| diagnostics."""
    return {
        name: param.detach().cpu().float().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _compute_adaptation_diagnostics(
    model,
    init_params: dict[str, torch.Tensor],
    algorithm: str,
    total_samples: int,
) -> dict:
    """Compute parameter relative update norm and active-sample fraction across TTA methods."""
    sq_delta = 0.0
    sq_init = 0.0
    n_trainable = 0
    for name, param in model.named_parameters():
        if name in init_params:
            p_final = param.detach().cpu().float()
            p_init = init_params[name]
            sq_delta += float((p_final - p_init).pow(2).sum().item())
            sq_init += float(p_init.pow(2).sum().item())
            n_trainable += int(p_init.numel())

    delta_norm = math.sqrt(sq_delta)
    init_norm = math.sqrt(sq_init)
    rel_norm = delta_norm / max(init_norm, 1e-12) if init_norm > 0.0 else 0.0

    stage1_cnt: int | None = None
    active_cnt: int | None = None
    if algorithm == "noadapt":
        active_cnt = 0
    elif algorithm == "tent":
        active_cnt = int(total_samples)
    elif algorithm == "eata":
        stage1_cnt = int(getattr(model, "num_samples_update_1", 0))
        active_cnt = int(getattr(model, "num_samples_update_2", 0))
    elif algorithm == "sar":
        active_cnt = int(getattr(model, "num_backwards", 0))
    elif algorithm == "deyo":
        stage1_cnt = int(getattr(model, "num_samples_update_1", 0))
        active_cnt = int(getattr(model, "num_samples_update_2", 0))
    elif algorithm == "moetta":
        seen = int(getattr(model, "seen_cnt", total_samples))
        filtered = int(getattr(model, "filtered_cnt", 0))
        active_cnt = max(0, seen - filtered)

    denom = max(int(total_samples), 1)
    return {
        "num_trainable_params": n_trainable,
        "param_init_l2_norm": init_norm,
        "param_delta_l2_norm": delta_norm,
        "param_delta_rel_norm": rel_norm,
        "stage1_sample_count": stage1_cnt,
        "stage1_sample_fraction": (stage1_cnt / denom) if stage1_cnt is not None else None,
        "active_sample_count": active_cnt,
        "active_sample_fraction": (active_cnt / denom) if active_cnt is not None else None,
    }


def _resolve_active_lr(config: Config) -> float | None:
    algo = config.algo.algorithm
    if algo == "noadapt":
        return None
    algo_cfg = getattr(config.algo, algo, None)
    lr = getattr(algo_cfg, "lr", None) if algo_cfg is not None else None
    return float(lr) if lr is not None else None


@CumulativeTimer
def validate(val_loader, model, config: Config):
    device = resolve_device(config.env.device)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    topk = (1, 5) if config.data.num_class >= 5 else (1,)
    evaluator = OnlinePathologyEvaluator(
        num_classes=config.data.num_class,
        ece_bins=config.data.ece_bins,
        window_size=config.data.trajectory_window,
    )
    init_trainable_params = _snapshot_trainable_params(model)

    n_top1, n_top5, n_sample = 0, 0, 0
    wall_start = time.perf_counter()

    for i, batch in enumerate(tqdm(val_loader)):
        images = batch[0].to(device, non_blocking=use_cuda)
        target = batch[1].to(device, non_blocking=use_cuda)
        hospital_ids = batch[2] if len(batch) > 2 else None
        slide_ids = batch[3] if len(batch) > 3 else None

        if use_cuda:
            torch.cuda.synchronize(device)
        step_t0 = time.perf_counter()

        if config.algo.algorithm != "mgtta":
            with torch.no_grad():
                output = model(images)
        else:
            output, _ = model(images)

        if use_cuda:
            torch.cuda.synchronize(device)
        step_dt = time.perf_counter() - step_t0

        evaluator.update(
            logits=output,
            targets=target,
            hospital_ids=hospital_ids,
            slide_ids=slide_ids,
            step_time_sec=step_dt,
        )

        counts = count_correct(output, target, topk=topk)
        acc1 = counts[0]
        n_top1 += acc1
        n_sample += images.shape[0]

        log_payload = {
            "batch_accuracy_1": acc1 / images.shape[0],
            "overall_accuracy_1": n_top1 / n_sample,
        }
        if len(counts) > 1:
            acc5 = counts[1]
            n_top5 += acc5
            log_payload["batch_accuracy_5"] = acc5 / images.shape[0]
            log_payload["overall_accuracy_5"] = n_top5 / n_sample

        if wandb.run is not None:
            wandb.log(log_payload, step=i)
        if config.tune.search_space and tune is not None:
            tune.report({**log_payload, "step": i})

        del output
        del target

    if use_cuda:
        torch.cuda.synchronize(device)
    total_wall_sec = time.perf_counter() - wall_start
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if use_cuda else None

    metrics_summary, prediction_tensors = evaluator.summarize(
        total_wall_time_sec=total_wall_sec,
        peak_vram_bytes=peak_vram_bytes,
    )
    metrics_summary["diagnostics"] = _compute_adaptation_diagnostics(
        model=model,
        init_params=init_trainable_params,
        algorithm=config.algo.algorithm,
        total_samples=n_sample,
    )
    metrics_summary["config_metadata"] = {
        "algorithm": config.algo.algorithm,
        "lr": _resolve_active_lr(config),
        "eata_d_margin": config.algo.eata.d_margin if config.algo.algorithm == "eata" else None,
        "sar_reset_constant_em": config.algo.sar.reset_constant_em if config.algo.algorithm == "sar" else None,
        "model": config.model.model,
        "checkpoint_path": str(config.model.checkpoint_path) if config.model.checkpoint_path else None,
        "corruption": config.data.corruption,
        "stream_manifest_path": str(config.data.stream_manifest_path) if config.data.stream_manifest_path else None,
        "batch_size": config.train.batch_size,
        "seed": config.train.seed,
        "num_class": config.data.num_class,
        "num_expert": config.algo.moetta.num_expert if config.algo.algorithm == "moetta" else None,
        "lb_coeff": config.algo.moetta.lb_coeff if config.algo.algorithm == "moetta" else None,
        "disabled_layer": config.algo.moetta.disabled_layer if config.algo.algorithm == "moetta" else None,
        "normal_layer": config.algo.moetta.normal_layer if config.algo.algorithm == "moetta" else None,
    }

    overall_m = metrics_summary.get("overall", {})
    logger.info(
        f"Evaluation summary [{config.algo.algorithm}]: "
        f"Acc={overall_m.get('accuracy')}, "
        f"BalAcc={overall_m.get('balanced_accuracy')}, "
        f"AUROC={overall_m.get('auroc')}, "
        f"ECE={overall_m.get('ece')}"
    )

    if wandb.run is not None and wandb.run.summary is not None:
        for split_key in ("overall", "hospital_1", "hospital_2", "worst_hospital", "source_forgetting"):
            if split_key in metrics_summary and isinstance(metrics_summary[split_key], dict):
                for metric_k, metric_v in metrics_summary[split_key].items():
                    if isinstance(metric_v, (int, float, str)) or metric_v is None:
                        wandb.run.summary[f"{split_key}/{metric_k}"] = metric_v

    routing_export = None
    if config.algo.algorithm == "moetta" and hasattr(model, "export_routing_and_experts"):
        routing_export = model.export_routing_and_experts()
        routing_export["hospital_ids"] = prediction_tensors.get("hospital_ids")
        routing_export["targets"] = prediction_tensors.get("targets")
        routing_export["slide_ids"] = prediction_tensors.get("slide_ids")

    if config.env.output_dir is not None:
        saved_path = save_run_artifacts(
            output_dir=config.env.output_dir,
            metrics=metrics_summary,
            predictions=prediction_tensors,
            routing=routing_export,
            save_predictions=config.env.save_predictions,
        )
        logger.info(f"Saved run metrics and artifacts to {saved_path}")

    validate.last_summary = metrics_summary
    return n_top1 / max(n_sample, 1)


def configure_model(config: Config, wilds_dataset=None):
    device = resolve_device(config.env.device)
    device_str = str(device)

    if config.model.checkpoint_path is not None:
        net = timm.create_model(
            config.model.model,
            pretrained=False,
            num_classes=config.data.num_class,
        )
        load_finetuned_checkpoint(net, config.model.checkpoint_path)
    else:
        if config.data.corruption == "camelyon17":
            raise ValueError(
                "Camelyon17 evaluation requires `--model.checkpoint_path` pointing to a fine-tuned 2-class checkpoint."
            )
        net = timm.create_model(
            config.model.model,
            pretrained=True,
            num_classes=config.data.num_class,
        )

    net = net.to(device)
    net.eval()
    net.requires_grad_(False)

    match config.algo.algorithm:
        case "tent":
            net = tent.configure_model(net)
            if config.algo.switch_to_MoE:
                switch_to_MoE(net, config)
            params, _ = tent.collect_params(net)
            optimizer = torch.optim.SGD(params, config.algo.tent.lr, momentum=0.9)
            adapt_model = tent.Tent(net, optimizer)
        case "eata":
            # Compute Fisher diagonal on source-domain samples
            if config.data.corruption == "camelyon17":
                from src.dataset.camelyon17 import Camelyon17FisherDataset

                fisher_dataset = Camelyon17FisherDataset(
                    root_dir=config.env.camelyon17_data_path,
                    fisher_size=config.algo.eata.fisher_size,
                    seed=config.train.seed,
                    wilds_dataset=wilds_dataset,
                )
            else:
                base_fisher = get_data("original", config)
                take = min(config.algo.eata.fisher_size, len(base_fisher))
                fisher_dataset = Subset(
                    base_fisher,
                    torch.randperm(len(base_fisher))[:take],
                )
            fisher_loader = torch.utils.data.DataLoader(
                fisher_dataset,
                batch_size=config.train.batch_size,
                shuffle=False,
                num_workers=config.train.workers,
                pin_memory=(device.type == "cuda"),
            )

            net = eata.configure_model(net)
            if config.algo.switch_to_MoE:
                switch_to_MoE(net, config)
            params, _ = eata.collect_params(net)
            ewc_optimizer = torch.optim.SGD(params, 0.001)
            fishers = {}
            train_loss_fn = nn.CrossEntropyLoss().to(device)
            for iter_, batch in enumerate(fisher_loader, start=1):
                images = batch[0].to(device, non_blocking=(device.type == "cuda"))
                outputs = net(images)
                _, pseudo_targets = outputs.max(1)
                loss = train_loss_fn(outputs, pseudo_targets)
                loss.backward()
                for name, param in net.named_parameters():
                    if param.grad is not None:
                        if iter_ > 1 and name in fishers:
                            fisher = (
                                param.grad.data.clone().detach() ** 2 + fishers[name][0]
                            )
                        else:
                            fisher = param.grad.data.clone().detach() ** 2
                        if iter_ == len(fisher_loader):
                            fisher = fisher / iter_
                        fishers.update({name: [fisher, param.data.clone().detach()]})
                ewc_optimizer.zero_grad()
            del ewc_optimizer
            optimizer = torch.optim.SGD(params, config.algo.eata.lr, momentum=0.9)
            adapt_model = eata.EATA(
                net,
                optimizer,
                fishers,
                config.algo.eata.fisher_alpha,
                e_margin=config.algo.eata.e_margin_coeff
                * math.log(config.data.num_class),
                d_margin=config.algo.eata.d_margin,
            )
        case "deyo":
            net = deyo.configure_model(net)
            if config.algo.switch_to_MoE:
                switch_to_MoE(net, config)
            params, _ = deyo.collect_params(net)
            optimizer = torch.optim.SGD(params, config.algo.deyo.lr, momentum=0.9)
            adapt_model = deyo.DeYO(net, config, optimizer)
        case "sar":
            net = sar.configure_model(net)
            if config.algo.switch_to_MoE:
                switch_to_MoE(net, config)
            params, _ = sar.collect_params(net)
            base_optimizer = torch.optim.SGD
            optimizer = SAM(params, base_optimizer, lr=config.algo.sar.lr, momentum=0.9)
            # NOTE: set margin_e0 to 0.4*math.log(200) on ImageNet-R
            adapt_model = sar.SAR(
                net,
                optimizer,
                margin_e0=config.algo.sar.margin_e0_coeff
                * math.log(config.data.num_class),
                reset_constant_em=config.algo.sar.reset_constant_em,
            )
        case "cotta":
            from src.adaptation import cotta

            net = cotta.configure_model(net)
            params, _ = cotta.collect_params(net)
            optimizer = torch.optim.SGD(params, lr=config.algo.cotta.lr, momentum=0.9)
            adapt_model = cotta.CoTTA(net, optimizer, steps=1, episodic=False)
        case "mgtta":
            from src.adaptation import mgtta
            from src.adaptation.vpt import FOAViT

            net = FOAViT(net).to(device)
            mgg = mgtta.create_mgg(
                config.algo.mgtta.mgg_path,
                hidden_size=config.algo.mgtta.ttt_hidden_size,
                num_attention_heads=config.algo.mgtta.num_attention_heads,
            ).to(device)
            adapt_model = mgtta.MGTTA(
                net, mgg, config.algo.mgtta.lr, norm_dim=config.algo.mgtta.norm_dim
            )
            train_set = get_data("original", config)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                batch_size=config.train.batch_size,
                shuffle=config.data.shuffle,
                num_workers=config.train.workers,
                pin_memory=(device.type == "cuda"),
            )
            adapt_model.obtain_origin_stat(
                train_loader, config.algo.mgtta.train_info_path
            )
            adapt_model.configure_model()
        case "becotta":
            from src.adaptation import becotta

            net = becotta.configure_model(net, config)
            params, _ = becotta.collect_params(net)
            optimizer = torch.optim.Adam(
                params, config.algo.becotta.lr, betas=(0.9, 0.999)
            )
            adapt_model = becotta.BECoTTA(net, optimizer)
        case "noadapt":
            adapt_model = net
        case "moetta":
            adapt_model = MoETTA(
                net,
                config,
                num_expert=config.algo.moetta.num_expert,
                topk=config.algo.moetta.topk,
                dynamic_threshold=config.algo.moetta.dynamic_threshold,
                dynamic_lb=config.algo.moetta.dynamic_lb,
                lb_coeff=config.algo.moetta.lb_coeff,
                weight_by_prob=config.algo.moetta.weight_by_prob,
                weight_by_entropy=config.algo.moetta.weight_by_entropy,
                e_margin_coeff=config.algo.moetta.e_margin_coeff,
                randomness=config.algo.moetta.randomness,
                activate_shared_expert=config.algo.moetta.activate_shared_expert,
                route_penalty=config.algo.moetta.route_penalty,
                decay=config.algo.moetta.decay,
                self_router=config.algo.moetta.self_router,
                samplewise=config.algo.moetta.samplewise,
                moe_logger=get_logger(config) if config.env.wandb_mode != "disabled" else None,
                grad_hook=config.algo.moetta.grad_hook,
                disabled_layer=config.algo.moetta.disabled_layer,
                normal_layer=config.algo.moetta.normal_layer,
                pass_through_coeff=config.algo.moetta.pass_through_coeff,
                global_router_idx=config.algo.moetta.global_router_idx,
                device=device_str,
            )
        case _:
            raise ValueError("Invalid algorithm!")

    return adapt_model


@wandb_log
@show_config
@deterministic
@mem_trace
@timer
def pipeline(config: Config):
    model = configure_model(config)
    val_dataset, val_loader = prepare_test_data(config)
    acc = validate(val_loader, model, config)
    return acc
