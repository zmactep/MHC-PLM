"""Verify that the experiment bundle can be moved and run independently."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from .config import load_config
from .data import iter_prepared_file, sha256
from .dataset import ProteinBatchCollator, build_loaders, build_tokenizer
from .model import CoreInteractionModel

TRANSFORMERS_WHEEL_SHA256 = "b77a6288a00b6166599af430c14c7b5d7c5aebe44a8f454ee121ef1730f5ff4c"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path.cwd())
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--model-smoke", action="store_true")
    parser.add_argument("--plm-smoke", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bundle = args.bundle.resolve()
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required but torch.cuda.is_available() is false; check the "
            "NVIDIA driver and the locked PyTorch/CUDA build"
        )
    required = [
        bundle / "pyproject.toml",
        bundle / "uv.lock",
        bundle / "README.md",
        bundle / "vendor" / "transformers-4.57.6-py3-none-any.whl",
        bundle / "data" / "source" / "NetMHCIIpan-4.3-training.tar.gz",
        bundle / "data" / "prepared" / "manifest.json",
        bundle / "data" / "prepared" / "validation-fold1" / "manifest.json",
        bundle / "configs" / "pilot-small.toml",
        bundle / "configs" / "gpu-esmc-300m.toml",
        bundle / "configs" / "gpu-esmc-600m.toml",
        bundle / "models" / "manifest.json",
        bundle / "runs" / "pilot-small" / "best.pt",
        bundle / "runs" / "pilot-small" / "best.safetensors",
        bundle / "runs" / "pilot-small" / "evaluation" / "metrics.json",
        bundle / "runs" / "pilot-small" / "evaluation-full-fold" / "metrics.json",
        bundle / "runs" / "pilot-small" / "evaluation-full-fold" / "predictions.tsv.gz",
    ]
    missing = [str(path.relative_to(bundle)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Bundle is missing: {', '.join(missing)}")

    with (bundle / "data" / "prepared" / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    archive = bundle / "data" / "source" / "NetMHCIIpan-4.3-training.tar.gz"
    actual_archive_sha = sha256(archive)
    expected_archive_sha = manifest["source"]["sha256"]
    if actual_archive_sha != expected_archive_sha:
        raise ValueError(
            f"Source archive SHA mismatch: {actual_archive_sha} != {expected_archive_sha}"
        )

    wheel = bundle / "vendor" / "transformers-4.57.6-py3-none-any.whl"
    actual_wheel_sha = sha256(wheel)
    if actual_wheel_sha != TRANSFORMERS_WHEEL_SHA256:
        raise ValueError(
            f"Vendored Transformers SHA mismatch: {actual_wheel_sha} != {TRANSFORMERS_WHEEL_SHA256}"
        )

    with (bundle / "models" / "manifest.json").open(encoding="utf-8") as stream:
        model_manifest = json.load(stream)
    model_files = 0
    for model_entry in model_manifest["models"]:
        repository = model_entry["model"].replace("/", "--")
        snapshot = (
            bundle
            / "models"
            / "huggingface"
            / f"models--{repository}"
            / "snapshots"
            / model_entry["snapshot_commit"]
        )
        for relative, metadata in model_entry["files"].items():
            path = snapshot / relative
            if not path.is_file():
                raise FileNotFoundError(f"Missing model file: {path.relative_to(bundle)}")
            if path.stat().st_size != metadata["bytes"]:
                raise ValueError(f"Model file size mismatch: {path.relative_to(bundle)}")
            if args.deep and sha256(path) != metadata["sha256"]:
                raise ValueError(f"Model file SHA mismatch: {path.relative_to(bundle)}")
            model_files += 1

    configs = [load_config(path) for path in sorted((bundle / "configs").glob("*.toml"))]
    model_revisions = {entry["model"]: entry["revision"] for entry in model_manifest["models"]}
    for config in configs:
        if config.model.backbone == "hf":
            expected_revision = model_revisions.get(config.model.model_name)
            if expected_revision != config.model.model_revision:
                raise ValueError(f"{config.source.name} model revision is absent or mismatched")

    validation_root = bundle / "data" / "prepared" / "validation-fold1"
    with (validation_root / "manifest.json").open(encoding="utf-8") as stream:
        validation_manifest = json.load(stream)
    prepared_manifest_sha = sha256(bundle / "data" / "prepared" / "manifest.json")
    if validation_manifest["source_manifest_sha256"] != prepared_manifest_sha:
        raise ValueError("Validation subset belongs to another prepared corpus")
    for metadata in validation_manifest["splits"].values():
        split_path = validation_root / metadata["file"]
        if sha256(split_path) != metadata["sha256"]:
            raise ValueError(f"Validation split SHA mismatch: {split_path.name}")

    checked_rows = 0
    checked_partitions: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    if args.deep:
        for path in sorted((bundle / "data" / "prepared" / "partitions").glob("*/*/*.tsv.gz")):
            task = path.parents[1].name
            fold = int(path.parent.name.removeprefix("fold"))
            for example in iter_prepared_file(path):
                checked_rows += 1
                checked_partitions[task][fold] += 1
                example.validate()
        for task, folds in manifest["partitions"].items():
            for fold, metadata in folds.items():
                actual = checked_partitions[task][int(fold)]
                if actual != metadata["rows"]:
                    raise ValueError(
                        f"Prepared {task.upper()} fold {fold}: {actual} != {metadata['rows']}"
                    )

    if args.model_smoke:
        pilot_config = next(config for config in configs if config.run.name == "pilot-small")
        tokenizer = build_tokenizer(
            pilot_config.model.backbone,
            pilot_config.model.model_name,
            pilot_config.model.cache_dir,
            pilot_config.model.model_revision,
        )
        loader = build_loaders(
            pilot_config.data, tokenizer, split="eval", seed=pilot_config.run.seed
        ).ba
        batch = next(iter(loader))
        model = CoreInteractionModel(
            pilot_config.model, vocab_size=getattr(tokenizer, "vocab_size", None)
        )
        with torch.inference_mode():
            output = model(batch)
        if not torch.isfinite(output.ba_logits).all():
            raise ValueError("Model smoke test produced non-finite BA logits")

    if args.plm_smoke:
        plm_config = next(config for config in configs if config.run.name == "gpu-esmc-300m-lora")
        tokenizer = build_tokenizer(
            plm_config.model.backbone,
            plm_config.model.model_name,
            plm_config.model.cache_dir,
            plm_config.model.model_revision,
        )
        example = next(iter_prepared_file(validation_root / "eval.tsv.gz"))
        collator = ProteinBatchCollator(
            tokenizer,
            max_peptide_length=plm_config.data.max_peptide_length,
            max_context_length=plm_config.data.max_context_length,
            max_mhc_length=plm_config.data.max_mhc_length,
            max_alleles=plm_config.data.max_alleles,
        )
        batch = collator([example])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CoreInteractionModel(plm_config.model).to(device).eval()
        with torch.inference_mode():
            output = model(batch.to(device))
        logits = output.ba_logits if example.task == "ba" else output.el_logits
        if not torch.isfinite(logits).all():
            raise ValueError("ESM-C smoke test produced non-finite logits")

    result = {
        "bundle": str(bundle),
        "archive_sha256": actual_archive_sha,
        "transformers_wheel_sha256": actual_wheel_sha,
        "model_files": model_files,
        "configs": len(configs),
        "deep_rows_checked": checked_rows,
        "model_smoke": args.model_smoke,
        "plm_smoke": args.plm_smoke,
        "cuda_available": torch.cuda.is_available(),
        "status": "ok",
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
