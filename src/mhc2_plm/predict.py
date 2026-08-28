"""Run auditable MHC-PLM single-model or ensemble inference from a TSV file."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .config import ModelConfig
from .data import Example
from .dataset import TASK_TO_ID, ProteinBatchCollator, build_tokenizer
from .model import CoreInteractionModel
from .runtime import load_checkpoint_model_state, precision_context, seed_everything

DEFAULT_REPO_ID = "zmactep/MHC-PLM"
UNKNOWN_CONTEXT = "X" * 12


@dataclass(frozen=True)
class PredictionInput:
    identifier: str
    example: Example


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(path: Path) -> list[PredictionInput]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"peptide", "task", "alleles", "mhc_sequences"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Input TSV is missing columns: {', '.join(sorted(missing))}")

        inputs: list[PredictionInput] = []
        for line_number, row in enumerate(reader, start=2):
            task = (row["task"] or "").strip().lower()
            if task not in TASK_TO_ID:
                raise ValueError(f"{path}:{line_number}: task must be 'ba' or 'el'")
            peptide = (row["peptide"] or "").strip().upper()
            allele_names = tuple(part.strip() for part in row["alleles"].split(";") if part.strip())
            mhc_sequences = tuple(
                part.strip().upper() for part in row["mhc_sequences"].split(";") if part.strip()
            )
            if len(allele_names) != len(mhc_sequences):
                raise ValueError(
                    f"{path}:{line_number}: alleles and mhc_sequences have different counts"
                )
            context = (row.get("context") or UNKNOWN_CONTEXT).strip().upper()
            example = Example(
                task=task,
                peptide=peptide,
                target=0.0,
                context=context,
                allele_names=allele_names,
                mhc_sequences=mhc_sequences,
            )
            example.validate()
            inputs.append(
                PredictionInput(
                    identifier=(row.get("id") or str(line_number - 1)).strip(),
                    example=example,
                )
            )
    if not inputs:
        raise ValueError(f"Input TSV contains no examples: {path}")
    return inputs


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported ensemble manifest schema")
    members = manifest.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("Ensemble manifest contains no members")
    names = [member.get("name") for member in members]
    if len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("Ensemble member names must be present and unique")
    return manifest


def resolve_model_dir(
    *,
    model_dir: Path | None,
    repo_id: str,
    revision: str,
    cache_dir: Path,
) -> Path:
    if model_dir is not None:
        root = model_dir.resolve()
    else:
        root = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=["ensemble.json", "weights/*.safetensors"],
            )
        )
    if not (root / "ensemble.json").is_file():
        raise FileNotFoundError(f"Missing ensemble.json below {root}")
    return root


def select_members(
    manifest: dict[str, Any], requested: Sequence[str] | None
) -> list[dict[str, Any]]:
    members = {member["name"]: member for member in manifest["members"]}
    names = list(requested) if requested else list(manifest["default_members"])
    unknown = [name for name in names if name not in members]
    if unknown:
        raise ValueError(f"Unknown ensemble members: {', '.join(unknown)}")
    if not names:
        raise ValueError("At least one ensemble member must be selected")
    return [members[name] for name in names]


def resolve_device(value: str) -> torch.device:
    if value != "auto":
        device = torch.device(value)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_precision(value: str, device: torch.device) -> str:
    if value != "auto":
        return value
    return "bf16" if device.type == "cuda" else "fp32"


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _iter_batches(values: Sequence[Example], batch_size: int) -> Iterable[Sequence[Example]]:
    for offset in range(0, len(values), batch_size):
        yield values[offset : offset + batch_size]


def predict_examples(
    inputs: Sequence[PredictionInput],
    *,
    manifest: dict[str, Any],
    model_root: Path,
    members: Sequence[dict[str, Any]],
    cache_dir: Path,
    device: torch.device,
    precision: str,
    batch_size: int,
) -> tuple[list[float], dict[str, list[float]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    seed_everything(int(manifest.get("inference_seed", 2026)))
    examples = [value.example for value in inputs]
    member_scores: dict[str, list[float]] = {}

    for member in members:
        weight_path = model_root / member["weight_path"]
        if not weight_path.is_file():
            raise FileNotFoundError(f"Missing weights for {member['name']}: {weight_path}")
        expected_sha256 = member.get("weight_sha256")
        if expected_sha256 and sha256(weight_path) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {member['name']}: {weight_path}")

        model_values = dict(manifest.get("model_defaults", {}))
        model_values.update(member["model"])
        model_values["cache_dir"] = cache_dir
        model_values["backbone_dtype"] = precision
        model_config = ModelConfig(**model_values)
        tokenizer = build_tokenizer(
            model_config.backbone,
            model_config.model_name,
            model_config.cache_dir,
            model_config.model_revision,
        )
        collator = ProteinBatchCollator(
            tokenizer,
            max_peptide_length=int(manifest["input_limits"]["max_peptide_length"]),
            max_context_length=int(manifest["input_limits"]["max_context_length"]),
            max_mhc_length=int(manifest["input_limits"]["max_mhc_length"]),
            max_alleles=int(manifest["input_limits"]["max_alleles"]),
        )
        model = CoreInteractionModel(
            model_config,
            vocab_size=getattr(tokenizer, "vocab_size", None),
        ).to(device)
        state = load_file(str(weight_path), device="cpu")
        load_checkpoint_model_state(
            model,
            {"model": state, "model_partial": bool(member.get("weight_partial", True))},
        )
        model.eval()

        scores: list[float] = []
        with torch.inference_mode():
            for values in _iter_batches(examples, batch_size):
                batch = collator(values).to(device)
                with precision_context(device, precision):
                    output = model(batch)
                    logits = torch.where(
                        batch.tasks == TASK_TO_ID["ba"],
                        output.ba_logits,
                        output.el_logits,
                    )
                    probabilities = torch.sigmoid(logits)
                if not torch.isfinite(probabilities).all():
                    raise FloatingPointError(f"Non-finite predictions from {member['name']}")
                scores.extend(probabilities.float().cpu().tolist())
        member_scores[member["name"]] = scores
        del state, model, tokenizer, collator
        gc.collect()
        _empty_device_cache(device)

    ensemble = [
        sum(member_scores[member["name"]][index] for member in members) / len(members)
        for index in range(len(inputs))
    ]
    return ensemble, member_scores


def normalized_ba_to_nm(score: float) -> float:
    return 50_000.0 ** (1.0 - min(max(score, 0.0), 1.0))


def write_predictions(
    stream: TextIO,
    inputs: Sequence[PredictionInput],
    ensemble: Sequence[float],
    member_scores: dict[str, list[float]],
) -> None:
    member_names = list(member_scores)
    fieldnames = [
        "id",
        "task",
        "peptide",
        "alleles",
        "score",
        "predicted_affinity_nm",
        *[f"score_{name}" for name in member_names],
    ]
    writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for index, (item, score) in enumerate(zip(inputs, ensemble, strict=True)):
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite ensemble prediction at row {index + 1}")
        row: dict[str, str] = {
            "id": item.identifier,
            "task": item.example.task,
            "peptide": item.example.peptide,
            "alleles": ";".join(item.example.allele_names),
            "score": format(score, ".9g"),
            "predicted_affinity_nm": (
                format(normalized_ba_to_nm(score), ".9g")
                if item.example.task == "ba"
                else ""
            ),
        }
        row.update(
            {
                f"score_{name}": format(values[index], ".9g")
                for name, values in member_scores.items()
            }
        )
        writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input TSV")
    parser.add_argument("--output", default="-", help="Output TSV or '-' for stdout")
    parser.add_argument("--model-dir", type=Path, help="Local downloaded model-repository root")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")),
    )
    parser.add_argument("--members", help="Comma-separated subset, for example stage4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cache_dir = args.cache_dir.expanduser().resolve()
    model_root = resolve_model_dir(
        model_dir=args.model_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        cache_dir=cache_dir,
    )
    manifest = load_manifest(model_root / "ensemble.json")
    requested = [part.strip() for part in args.members.split(",")] if args.members else None
    members = select_members(manifest, requested)
    device = resolve_device(args.device)
    precision = resolve_precision(args.precision, device)
    inputs = load_inputs(args.input.resolve())
    ensemble, member_scores = predict_examples(
        inputs,
        manifest=manifest,
        model_root=model_root,
        members=members,
        cache_dir=cache_dir,
        device=device,
        precision=precision,
        batch_size=args.batch_size,
    )
    if args.output == "-":
        write_predictions(sys.stdout, inputs, ensemble, member_scores)
    else:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            write_predictions(stream, inputs, ensemble, member_scores)


if __name__ == "__main__":
    main()
