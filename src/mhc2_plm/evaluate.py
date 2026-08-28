"""Evaluate a saved checkpoint and write auditable predictions."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import json
from pathlib import Path

import torch

from .config import load_config
from .dataset import build_loaders, build_tokenizer
from .engine import evaluate_all
from .model import CoreInteractionModel
from .runtime import (
    finalize_distributed,
    initialize_distributed,
    load_checkpoint_model_state,
    seed_everything,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    evaluation_scope = parser.add_mutually_exclusive_group()
    evaluation_scope.add_argument(
        "--full-fold",
        action="store_true",
        help="Evaluate the complete held-out partition instead of the fixed subset",
    )
    evaluation_scope.add_argument(
        "--eval-root",
        type=Path,
        help="Evaluate an alternate prepared root without a batch limit",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.full_fold:
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(config.data, eval_root=None, eval_max_batches=None),
        )
    elif args.eval_root is not None:
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(
                config.data,
                eval_root=args.eval_root.resolve(),
                eval_max_batches=None,
            ),
        )
    context = initialize_distributed()
    try:
        seed_everything(config.run.seed, context.rank)
        tokenizer = build_tokenizer(
            config.model.backbone,
            config.model.model_name,
            config.model.cache_dir,
            config.model.model_revision,
        )
        model = CoreInteractionModel(
            config.model, vocab_size=getattr(tokenizer, "vocab_size", None)
        ).to(context.device)
        checkpoint = torch.load(args.checkpoint, map_location=context.device, weights_only=False)
        load_checkpoint_model_state(model, checkpoint)
        loaders = build_loaders(config.data, tokenizer, split="eval", seed=config.run.seed + 17)
        metrics, records = evaluate_all(
            model,
            loaders,
            context=context,
            precision=config.optimization.precision,
            max_batches=config.data.eval_max_batches,
        )
        if context.is_main:
            output_dir = (
                args.output_dir.resolve()
                if args.output_dir
                else config.run.output_dir
                / (
                    "evaluation-full-fold"
                    if args.full_fold
                    else (
                        f"evaluation-{args.eval_root.name}"
                        if args.eval_root is not None
                        else "evaluation"
                    )
                )
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            write_json(metrics, output_dir / "metrics.json")
            with gzip.open(
                output_dir / "predictions.tsv.gz", "wt", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(["task", "peptide", "alleles", "target", "score"])
                for task, task_records in records.items():
                    writer.writerows(
                        zip(
                            [task] * len(task_records.targets),
                            task_records.peptides,
                            task_records.alleles,
                            task_records.targets,
                            task_records.scores,
                            strict=True,
                        )
                    )
            print(json.dumps(metrics, indent=2, sort_keys=True))
    finally:
        finalize_distributed()


if __name__ == "__main__":
    main()
