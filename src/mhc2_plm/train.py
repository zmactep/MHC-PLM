"""Train the core-aware multi-task MHC-II model locally or under torchrun."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .config import as_serializable, load_config
from .dataset import TASK_TO_ID, build_loaders, build_tokenizer
from .engine import compute_loss, cycling, evaluate_all
from .metrics import composite_metric
from .model import CoreInteractionModel
from .runtime import (
    append_jsonl,
    atomic_torch_save,
    build_grad_scaler,
    capture_rng_state,
    checkpoint_model_state,
    cosine_warmup_scheduler,
    finalize_distributed,
    initialize_distributed,
    load_checkpoint_model_state,
    precision_context,
    restore_rng_state,
    seed_everything,
    unwrap_model,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    return parser


def _environment(context) -> dict[str, Any]:
    import scipy
    import sklearn
    import transformers

    value: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(context.device),
        "world_size": context.world_size,
    }
    if torch.cuda.is_available():
        value["cuda"] = torch.version.cuda
        value["gpu"] = torch.cuda.get_device_name(context.local_rank)
        value["gpu_memory_bytes"] = torch.cuda.get_device_properties(
            context.local_rank
        ).total_memory
    return value


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_metric: float,
    bad_epochs: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    model_state, model_partial = checkpoint_model_state(model)
    return {
        "format_version": 2,
        "model": model_state,
        "model_partial": model_partial,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "bad_epochs": bad_epochs,
        "metrics": metrics,
        "config": config,
        "rng_state": capture_rng_state(),
    }


def _save_safetensors(model: nn.Module, path: Path) -> None:
    model_state, _ = checkpoint_model_state(model)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model_state.items()}
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file(state, temporary)
    os.replace(temporary, path)


def _load_resume(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    load_checkpoint_model_state(model, checkpoint)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng_state(checkpoint["rng_state"])
    return checkpoint


def _reduce_training_sums(values: dict[str, float], context) -> dict[str, float]:
    if context.world_size == 1:
        return values
    keys = sorted(values)
    tensor = torch.tensor([values[key] for key in keys], device=context.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {key: float(value) for key, value in zip(keys, tensor.cpu().tolist(), strict=True)}


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    context = initialize_distributed()
    try:
        seed_everything(config.run.seed, context.rank)
        output_dir = config.run.output_dir
        resume_path = args.resume.resolve() if args.resume else config.run.resume
        init_path = (
            args.init_checkpoint.resolve() if args.init_checkpoint else config.run.init_checkpoint
        )
        if resume_path is not None and init_path is not None:
            raise ValueError("resume and init-checkpoint are mutually exclusive")
        if (output_dir / "run-metadata.json").exists() and resume_path is None:
            raise FileExistsError(
                f"{output_dir} already contains a run; use --resume or another run name"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        if context.world_size > 1:
            dist.barrier()

        tokenizer = build_tokenizer(
            config.model.backbone,
            config.model.model_name,
            config.model.cache_dir,
            config.model.model_revision,
        )
        vocab_size = getattr(tokenizer, "vocab_size", None)
        model = CoreInteractionModel(config.model, vocab_size=vocab_size).to(context.device)
        initialization: dict[str, Any] | None = None
        if init_path is not None:
            checkpoint = torch.load(init_path, map_location=context.device, weights_only=False)
            load_checkpoint_model_state(model, checkpoint)
            initialization = {
                "checkpoint": str(init_path),
                "source_epoch": int(checkpoint.get("epoch", -1)),
                "source_global_step": int(checkpoint.get("global_step", 0)),
                "source_best_metric": float(checkpoint.get("best_metric", float("nan"))),
            }
        summary = model.parameter_summary()
        if context.world_size > 1:
            model = DistributedDataParallel(
                model,
                device_ids=[context.local_rank],
                output_device=context.local_rank,
                find_unused_parameters=True,
            )

        parameter_groups = unwrap_model(model).trainable_parameter_groups(
            backbone_lr=config.optimization.learning_rate_backbone,
            head_lr=config.optimization.learning_rate_head,
            weight_decay=config.optimization.weight_decay,
        )
        optimizer = torch.optim.AdamW(
            parameter_groups,
            betas=(
                config.optimization.adam_beta1,
                config.optimization.adam_beta2,
            ),
            eps=config.optimization.adam_eps,
        )
        total_steps = config.optimization.epochs * config.data.steps_per_epoch
        scheduler = cosine_warmup_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_fraction=config.optimization.warmup_fraction,
        )
        scaler = build_grad_scaler(context.device, config.optimization.precision)

        train_loaders = build_loaders(config.data, tokenizer, split="train", seed=config.run.seed)
        eval_loaders = build_loaders(
            config.data, tokenizer, split="eval", seed=config.run.seed + 17
        )
        config_dict = as_serializable(config)
        metadata = {
            "config": config_dict,
            "environment": _environment(context),
            "parameters": summary,
            "started_unix": time.time(),
            "initialization": initialization,
        }
        if context.is_main:
            write_json(metadata, output_dir / "run-metadata.json")

        start_epoch = global_step = bad_epochs = 0
        best_metric = -float("inf")
        if resume_path is not None:
            checkpoint = _load_resume(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=context.device,
            )
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint["global_step"])
            best_metric = float(checkpoint["best_metric"])
            bad_epochs = int(checkpoint["bad_epochs"])

        history_path = output_dir / "history.jsonl"
        for epoch in range(start_epoch, config.optimization.epochs):
            train_loaders.set_epoch(epoch)
            eval_loaders.set_epoch(epoch)
            ba_batches = cycling(train_loaders.ba)
            el_batches = cycling(train_loaders.el)
            task_rng = random.Random(config.run.seed + epoch * 7919)
            training_sums: dict[str, float] = defaultdict(float)
            model.train()
            epoch_started = time.monotonic()
            if context.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(context.device)

            for step_in_epoch in range(config.data.steps_per_epoch):
                optimizer.zero_grad(set_to_none=True)
                for micro_step in range(config.optimization.gradient_accumulation):
                    task = "ba" if task_rng.random() < config.data.ba_fraction else "el"
                    batch = next(ba_batches if task == "ba" else el_batches)
                    expected_task = TASK_TO_ID[task]
                    if not torch.all(batch.tasks == expected_task):
                        raise RuntimeError(f"{task.upper()} loader produced a mixed-task batch")
                    device_batch = batch.to(context.device)
                    sync_context = (
                        model.no_sync()
                        if isinstance(model, DistributedDataParallel)
                        and micro_step + 1 < config.optimization.gradient_accumulation
                        else torch.enable_grad()
                    )
                    with sync_context:
                        with precision_context(context.device, config.optimization.precision):
                            output = model(device_batch)
                            loss, components = compute_loss(
                                output,
                                device_batch,
                                task=task,
                                config=config.optimization,
                            )
                            scaled_loss = loss / config.optimization.gradient_accumulation
                        scaler.scale(scaled_loss).backward()
                    training_sums[f"{task}_loss"] += float(loss.detach().cpu())
                    training_sums[f"{task}_primary"] += components["primary"]
                    training_sums[f"{task}_batches"] += 1.0

                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.optimization.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                training_sums["gradient_norm_sum"] += float(gradient_norm.detach().cpu())
                training_sums["optimizer_steps"] += 1.0

                if (
                    context.is_main
                    and (step_in_epoch + 1) % max(config.data.steps_per_epoch // 10, 1) == 0
                ):
                    print(
                        f"epoch={epoch + 1} step={step_in_epoch + 1}/"
                        f"{config.data.steps_per_epoch} global_step={global_step}",
                        flush=True,
                    )

            training_seconds = time.monotonic() - epoch_started
            training_sums = _reduce_training_sums(training_sums, context)
            evaluation_started = time.monotonic()
            metrics, _ = evaluate_all(
                model,
                eval_loaders,
                context=context,
                precision=config.optimization.precision,
                max_batches=config.data.eval_max_batches,
            )
            evaluation_seconds = time.monotonic() - evaluation_started
            if context.is_main:
                score = composite_metric(metrics)
                improved = score > best_metric
                if improved:
                    best_metric = score
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                examples_seen = int(
                    round(
                        training_sums.get("ba_batches", 0.0) + training_sums.get("el_batches", 0.0)
                    )
                    * config.data.batch_size
                )
                event = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "seconds": time.monotonic() - epoch_started,
                    "training_seconds": training_seconds,
                    "evaluation_seconds": evaluation_seconds,
                    "examples_seen": examples_seen,
                    "training_examples_per_second": examples_seen / max(training_seconds, 1e-9),
                    "learning_rates": [group["lr"] for group in optimizer.param_groups],
                    "training": dict(training_sums),
                    "evaluation": metrics,
                    "composite_metric": score,
                    "best_metric": best_metric,
                    "improved": improved,
                }
                if context.device.type == "cuda":
                    event["cuda_peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(
                        context.device
                    )
                    event["cuda_peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(
                        context.device
                    )
                append_jsonl(event, history_path)
                payload = _checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=epoch,
                    global_step=global_step,
                    best_metric=best_metric,
                    bad_epochs=bad_epochs,
                    metrics=metrics,
                    config=config_dict,
                )
                atomic_torch_save(payload, output_dir / "last.pt")
                write_json(event, output_dir / "last-metrics.json")
                if improved:
                    atomic_torch_save(payload, output_dir / "best.pt")
                    _save_safetensors(model, output_dir / "best.safetensors")
                    write_json(event, output_dir / "best-metrics.json")
                print(json.dumps(event, indent=2, sort_keys=True), flush=True)

            stop = (
                context.is_main
                and config.optimization.early_stopping_patience > 0
                and bad_epochs >= config.optimization.early_stopping_patience
            )
            if context.world_size > 1:
                flag = torch.tensor(int(stop), device=context.device)
                dist.broadcast(flag, src=0)
                stop = bool(flag.item())
            if stop:
                break
    finally:
        finalize_distributed()


if __name__ == "__main__":
    main()
