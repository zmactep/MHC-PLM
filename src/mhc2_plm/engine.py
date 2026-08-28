"""Shared loss and evaluation loops."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import OptimizationConfig
from .dataset import Batch
from .metrics import PredictionRecords, compute_metrics
from .model import ModelOutput, register_entropy
from .runtime import DistributedContext, gather_object, precision_context


def compute_loss(
    output: ModelOutput,
    batch: Batch,
    *,
    task: str,
    config: OptimizationConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    if task == "ba":
        predictions = torch.sigmoid(output.ba_logits)
        if config.ba_loss == "mse":
            primary = F.mse_loss(predictions, batch.targets)
        else:
            primary = F.smooth_l1_loss(predictions, batch.targets, beta=0.1)
    else:
        pos_weight = torch.tensor(config.el_pos_weight, device=batch.targets.device)
        primary = F.binary_cross_entropy_with_logits(
            output.el_logits, batch.targets, pos_weight=pos_weight
        )
    entropy = register_entropy(output, task)
    loss = primary + config.core_entropy_weight * entropy
    return loss, {
        "primary": float(primary.detach().cpu()),
        "register_entropy": float(entropy.detach().cpu()),
    }


def cycling(loader: DataLoader[Batch]) -> Iterator[Batch]:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("A task loader yielded no batches")


def evaluate_task(
    model: nn.Module,
    loader: DataLoader[Batch],
    *,
    task: str,
    context: DistributedContext,
    precision: str,
    max_batches: int | None,
) -> tuple[dict[str, float | int], PredictionRecords]:
    model.eval()
    local = PredictionRecords()
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            device_batch = batch.to(context.device)
            with precision_context(context.device, precision):
                output = model(device_batch)
                logits = output.ba_logits if task == "ba" else output.el_logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        f"Non-finite {task.upper()} logits in evaluation batch {index}"
                    )
                scores = torch.sigmoid(logits)
            local.targets.extend(batch.targets.tolist())
            local.scores.extend(scores.float().cpu().tolist())
            local.peptides.extend(batch.peptides)
            local.alleles.extend([";".join(names) for names in batch.allele_names])

    combined = PredictionRecords()
    for value in gather_object(local.as_dict(), context):
        combined.extend(PredictionRecords.from_dict(value))
    metrics = compute_metrics(task, combined) if context.is_main else {}
    return metrics, combined


def evaluate_all(
    model: nn.Module,
    loaders,
    *,
    context: DistributedContext,
    precision: str,
    max_batches: int | None,
) -> tuple[dict[str, dict[str, float | int]], dict[str, PredictionRecords]]:
    metrics: dict[str, dict[str, float | int]] = {}
    records: dict[str, PredictionRecords] = {}
    for task, loader in (("ba", loaders.ba), ("el", loaders.el)):
        task_metrics, task_records = evaluate_task(
            model,
            loader,
            task=task,
            context=context,
            precision=precision,
            max_batches=max_batches,
        )
        metrics[task] = task_metrics
        records[task] = task_records
    return metrics, records
