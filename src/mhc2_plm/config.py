"""Strict TOML configuration loading with bundle-relative paths."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 only
    import tomli as tomllib


@dataclasses.dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int = 1111
    output_dir: Path = Path("runs/default")
    resume: Path | None = None
    init_checkpoint: Path | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    root: Path
    eval_root: Path | None = None
    eval_exclude: Path | None = None
    fold: int = 1
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 0
    shuffle_buffer: int = 4096
    steps_per_epoch: int = 1000
    eval_max_batches: int | None = None
    ba_fraction: float = 0.5
    max_alleles: int = 14
    max_peptide_length: int = 30
    max_context_length: int = 16
    max_mhc_length: int = 64


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    backbone: str = "small"
    model_name: str | None = None
    model_revision: str | None = None
    cache_dir: Path = Path("models/huggingface")
    backbone_dtype: str = "fp32"
    attention_implementation: str | None = None
    d_model: int = 96
    encoder_layers: int = 2
    encoder_heads: int = 4
    interaction_dim: int = 96
    interaction_heads: int = 4
    interaction_layers: int = 2
    core_length: int = 9
    allow_reverse: bool = True
    dropout: float = 0.1
    freeze_backbone: bool = False
    unfreeze_last_n: int = 0
    lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = False
    backbone_chunk_size: int = 0
    pooling_temperature: float = 0.2


@dataclasses.dataclass(frozen=True)
class OptimizationConfig:
    epochs: int = 10
    learning_rate_head: float = 3e-4
    learning_rate_backbone: float = 1e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    gradient_accumulation: int = 1
    precision: str = "fp32"
    max_grad_norm: float = 1.0
    ba_loss: str = "huber"
    el_pos_weight: float = 1.0
    core_entropy_weight: float = 0.0
    early_stopping_patience: int = 5
    metric: str = "composite"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    source: Path
    bundle_root: Path
    run: RunConfig
    data: DataConfig
    model: ModelConfig
    optimization: OptimizationConfig


def _require_table(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration is missing [{name}] table")
    return dict(value)


def _resolve(root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _construct(cls: type[Any], values: dict[str, Any]) -> Any:
    allowed = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {', '.join(unknown)}")
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path).resolve()
    with source.open("rb") as stream:
        raw = tomllib.load(stream)

    bundle_root = source.parent.parent
    run_values = _require_table(raw, "run")
    data_values = _require_table(raw, "data")
    model_values = _require_table(raw, "model")
    optimization_values = _require_table(raw, "optimization")

    run_values["output_dir"] = _resolve(bundle_root, run_values.get("output_dir", "runs/default"))
    run_values["resume"] = _resolve(bundle_root, run_values.get("resume"))
    run_values["init_checkpoint"] = _resolve(bundle_root, run_values.get("init_checkpoint"))
    data_values["root"] = _resolve(bundle_root, data_values["root"])
    data_values["eval_root"] = _resolve(bundle_root, data_values.get("eval_root"))
    data_values["eval_exclude"] = _resolve(bundle_root, data_values.get("eval_exclude"))
    model_values["cache_dir"] = _resolve(
        bundle_root, model_values.get("cache_dir", "models/huggingface")
    )

    config = ExperimentConfig(
        source=source,
        bundle_root=bundle_root,
        run=_construct(RunConfig, run_values),
        data=_construct(DataConfig, data_values),
        model=_construct(ModelConfig, model_values),
        optimization=_construct(OptimizationConfig, optimization_values),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    if config.run.resume is not None and config.run.init_checkpoint is not None:
        raise ValueError("run.resume and run.init_checkpoint are mutually exclusive")
    if config.data.fold not in {1, 2, 3, 4, 5}:
        raise ValueError("data.fold must be in 1..5")
    if not 0.0 <= config.data.ba_fraction <= 1.0:
        raise ValueError("data.ba_fraction must be in [0, 1]")
    if config.data.max_peptide_length < config.model.core_length:
        raise ValueError("max_peptide_length must not be shorter than core_length")
    if config.data.max_context_length < 1:
        raise ValueError("max_context_length must be positive")
    if config.model.backbone not in {"small", "hf"}:
        raise ValueError("model.backbone must be 'small' or 'hf'")
    if config.model.backbone == "hf" and not config.model.model_name:
        raise ValueError("model.model_name is required for a Hugging Face backbone")
    if config.model.lora and config.model.backbone != "hf":
        raise ValueError("LoRA is supported only for Hugging Face backbones")
    if config.model.lora and config.model.freeze_backbone:
        raise ValueError("lora and freeze_backbone are mutually exclusive")
    if config.model.backbone_chunk_size < 0:
        raise ValueError("model.backbone_chunk_size must be non-negative")
    if config.model.backbone_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("model.backbone_dtype must be fp32, fp16, or bf16")
    if config.model.attention_implementation not in {
        None,
        "eager",
        "sdpa",
        "flash_attention_2",
    }:
        raise ValueError(
            "model.attention_implementation must be eager, sdpa, flash_attention_2, or unset"
        )
    if config.optimization.precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("optimization.precision must be fp32, fp16, or bf16")
    if config.optimization.ba_loss not in {"mse", "huber"}:
        raise ValueError("optimization.ba_loss must be mse or huber")
    if config.optimization.el_pos_weight <= 0.0:
        raise ValueError("optimization.el_pos_weight must be positive")
    if not 0.0 <= config.optimization.warmup_fraction < 1.0:
        raise ValueError("optimization.warmup_fraction must be in [0, 1)")
    if not 0.0 < config.optimization.adam_beta1 < 1.0:
        raise ValueError("optimization.adam_beta1 must be in (0, 1)")
    if not 0.0 < config.optimization.adam_beta2 < 1.0:
        raise ValueError("optimization.adam_beta2 must be in (0, 1)")
    for name, value in {
        "batch_size": config.data.batch_size,
        "eval_batch_size": config.data.eval_batch_size,
        "steps_per_epoch": config.data.steps_per_epoch,
        "epochs": config.optimization.epochs,
        "gradient_accumulation": config.optimization.gradient_accumulation,
    }.items():
        if value < 1:
            raise ValueError(f"{name} must be positive")


def as_serializable(config: ExperimentConfig) -> dict[str, Any]:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if dataclasses.is_dataclass(value):
            return {
                field.name: convert(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        return value

    return convert(config)
