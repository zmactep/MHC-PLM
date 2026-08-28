"""Core-aware peptide/MHC cross-attention model with pluggable backbones."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .dataset import Batch, SmallProteinTokenizer


class SmallProteinBackbone(nn.Module):
    def __init__(self, config: ModelConfig, vocab_size: int):
        super().__init__()
        self.hidden_size = config.d_model
        self.embedding = nn.Embedding(vocab_size, config.d_model, padding_idx=0)
        self.position = nn.Embedding(2048, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.encoder_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config.encoder_layers, norm=nn.LayerNorm(config.d_model)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = self.embedding(input_ids) + self.position(positions)
        return self.encoder(hidden, src_key_padding_mask=~attention_mask.to(torch.bool))


def _find_transformer_layers(model: nn.Module) -> nn.ModuleList | None:
    candidates: list[tuple[int, nn.ModuleList]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and name.endswith(("layers", "layer", "blocks")):
            candidates.append((len(module), module))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


class HuggingFaceBackbone(nn.Module):
    def __init__(self, config: ModelConfig, cache_dir: Path):
        super().__init__()
        from transformers import AutoModel

        dtypes = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        load_options: dict[str, object] = {
            "cache_dir": cache_dir,
            "revision": config.model_revision,
            "dtype": dtypes[config.backbone_dtype],
        }
        if config.attention_implementation is not None:
            load_options["attn_implementation"] = config.attention_implementation
        model = AutoModel.from_pretrained(config.model_name, **load_options)
        self.whole_model_checkpointing = False
        if config.gradient_checkpointing:
            if getattr(model, "supports_gradient_checkpointing", False):
                model.gradient_checkpointing_enable()
                if hasattr(model.config, "use_cache"):
                    model.config.use_cache = False
            else:
                # ESM-C currently exposes no per-layer checkpointing hook in the
                # Transformers interface. Checkpoint the complete encoder call.
                self.whole_model_checkpointing = True

        if config.lora:
            from peft import LoraConfig, inject_adapter_in_model

            lora_config = LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules="all-linear",
                bias="none",
            )
            # Low-level injection leaves ESM-C's forward signature untouched. The
            # PeftModel FEATURE_EXTRACTION wrapper passes unsupported inputs_embeds.
            model = inject_adapter_in_model(lora_config, model)
        elif config.freeze_backbone or config.unfreeze_last_n > 0:
            for parameter in model.parameters():
                parameter.requires_grad = False
            if config.unfreeze_last_n > 0:
                layers = _find_transformer_layers(model)
                if layers is None or config.unfreeze_last_n > len(layers):
                    raise ValueError(
                        f"Cannot unfreeze the last {config.unfreeze_last_n} layers of "
                        f"{config.model_name}"
                    )
                for layer in layers[-config.unfreeze_last_n :]:
                    for parameter in layer.parameters():
                        parameter.requires_grad = True
                for name, module in model.named_modules():
                    if name.endswith(("norm", "layer_norm", "final_layer_norm")):
                        for parameter in module.parameters(recurse=False):
                            parameter.requires_grad = True

        self.model = model
        hidden_size = getattr(model.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(model.config, "d_model", None)
        if hidden_size is None:
            raise ValueError(f"{config.model_name} config has no hidden-size field")
        self.hidden_size = int(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.training and self.whole_model_checkpointing:
            return checkpoint(
                lambda ids, mask: self.model(input_ids=ids, attention_mask=mask).last_hidden_state,
                input_ids,
                attention_mask,
                use_reentrant=False,
            )
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_mask: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized_query = self.query_norm(query)
        attended, _ = self.attention(
            normalized_query,
            self.memory_norm(memory),
            self.memory_norm(memory),
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        query = query + self.attention_dropout(attended)
        query = query + self.feedforward(self.feedforward_norm(query))
        return query.masked_fill(~query_mask.unsqueeze(-1), 0.0)


@dataclasses.dataclass
class ModelOutput:
    ba_logits: torch.Tensor
    el_logits: torch.Tensor
    ba_register_logits: torch.Tensor
    el_register_logits: torch.Tensor
    register_mask: torch.Tensor


def masked_logmeanexp(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    dim: tuple[int, ...],
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("Pooling temperature must be positive")
    masked = (values / temperature).masked_fill(~mask, -torch.inf)
    count = mask.sum(dim=dim).clamp_min(1)
    pooled = torch.logsumexp(masked, dim=dim) - torch.log(count.to(values.dtype))
    return pooled * temperature


class CoreInteractionModel(nn.Module):
    def __init__(self, config: ModelConfig, *, vocab_size: int | None = None):
        super().__init__()
        self.config = config
        if config.backbone == "small":
            tokenizer_vocab = vocab_size or SmallProteinTokenizer().vocab_size
            self.backbone: nn.Module = SmallProteinBackbone(config, tokenizer_vocab)
        else:
            self.backbone = HuggingFaceBackbone(config, config.cache_dir)
        hidden_size = int(self.backbone.hidden_size)
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, config.interaction_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.cross_attention = nn.ModuleList(
            CrossAttentionBlock(config.interaction_dim, config.interaction_heads, config.dropout)
            for _ in range(config.interaction_layers)
        )
        self.core_projection = nn.Sequential(
            nn.LayerNorm(config.interaction_dim * config.core_length),
            nn.Linear(config.interaction_dim * config.core_length, config.interaction_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.context_adapter = nn.Sequential(
            nn.LayerNorm(config.interaction_dim),
            nn.Linear(config.interaction_dim, config.interaction_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        orientation_count = 2 if config.allow_reverse else 1
        self.orientation = nn.Embedding(orientation_count, config.interaction_dim)
        self.ba_head = nn.Sequential(
            nn.LayerNorm(config.interaction_dim),
            nn.Linear(config.interaction_dim, config.interaction_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.interaction_dim, 1),
        )
        self.el_head = nn.Sequential(
            nn.LayerNorm(config.interaction_dim),
            nn.Linear(config.interaction_dim, config.interaction_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.interaction_dim, 1),
        )

    def _encode_valid_mhc(self, batch: Batch) -> torch.Tensor:
        batch_size, allele_count, mhc_length = batch.mhc_input_ids.shape
        flat_ids = batch.mhc_input_ids.reshape(batch_size * allele_count, mhc_length)
        flat_attention = batch.mhc_attention_mask.reshape(batch_size * allele_count, mhc_length)
        valid = batch.allele_mask.reshape(-1)
        valid_ids = flat_ids[valid]
        valid_attention = flat_attention[valid]
        chunk_size = self.config.backbone_chunk_size or valid_ids.shape[0]
        encoded_valid = torch.cat(
            [
                self.backbone(
                    valid_ids[offset : offset + chunk_size],
                    valid_attention[offset : offset + chunk_size],
                )
                for offset in range(0, valid_ids.shape[0], chunk_size)
            ],
            dim=0,
        )
        hidden = torch.zeros(
            batch_size * allele_count,
            mhc_length,
            encoded_valid.shape[-1],
            device=encoded_valid.device,
            dtype=encoded_valid.dtype,
        )
        hidden[valid] = encoded_valid
        return hidden.reshape(batch_size, allele_count, mhc_length, -1)

    def forward(self, batch: Batch) -> ModelOutput:
        peptide_hidden = self.backbone(batch.peptide_input_ids, batch.peptide_attention_mask)
        mhc_hidden = self._encode_valid_mhc(batch)
        peptide_hidden = self.projection(peptide_hidden)
        mhc_hidden = self.projection(mhc_hidden)

        context_summary = torch.zeros(
            peptide_hidden.shape[0],
            self.config.interaction_dim,
            device=peptide_hidden.device,
            dtype=peptide_hidden.dtype,
        )
        if bool(torch.any(batch.tasks == 1)):
            context_hidden = self.backbone(batch.context_input_ids, batch.context_attention_mask)
            context_hidden = self.projection(context_hidden)
            context_mask = batch.context_residue_mask.unsqueeze(-1)
            context_summary = (context_hidden * context_mask).sum(dim=1)
            context_summary = context_summary / context_mask.sum(dim=1).clamp_min(1)
            context_summary = self.context_adapter(context_summary)

        batch_size, allele_count, mhc_length, interaction_dim = mhc_hidden.shape
        peptide_length = peptide_hidden.shape[1]
        valid_alleles = batch.allele_mask.reshape(-1)
        peptide_by_allele = (
            peptide_hidden[:, None]
            .expand(batch_size, allele_count, peptide_length, interaction_dim)
            .reshape(batch_size * allele_count, peptide_length, interaction_dim)
        )
        peptide_mask = (
            batch.peptide_residue_mask[:, None]
            .expand(batch_size, allele_count, peptide_length)
            .reshape(batch_size * allele_count, peptide_length)
        )
        mhc_by_allele = mhc_hidden.reshape(batch_size * allele_count, mhc_length, interaction_dim)
        mhc_mask = batch.mhc_residue_mask.reshape(batch_size * allele_count, mhc_length)

        interacted_valid = peptide_by_allele[valid_alleles]
        for block in self.cross_attention:
            interacted_valid = block(
                interacted_valid,
                mhc_by_allele[valid_alleles],
                peptide_mask[valid_alleles],
                mhc_mask[valid_alleles],
            )
        interacted = torch.zeros_like(peptide_by_allele)
        interacted[valid_alleles] = interacted_valid

        core_length = self.config.core_length
        if peptide_length < core_length:
            raise ValueError("Tokenized peptide is shorter than the configured core")
        windows = interacted.unfold(1, core_length, 1).permute(0, 1, 3, 2)
        core_valid = peptide_mask.unfold(1, core_length, 1).all(dim=-1)
        orientations = [windows]
        if self.config.allow_reverse:
            orientations.append(windows.flip(dims=(2,)))

        features: list[torch.Tensor] = []
        for orientation_index, oriented in enumerate(orientations):
            projected = self.core_projection(oriented.flatten(start_dim=2))
            projected = projected + self.orientation.weight[orientation_index]
            features.append(projected)
        core_features = torch.stack(features, dim=2)
        ba_register = self.ba_head(core_features).squeeze(-1)
        context_by_allele = (
            context_summary[:, None, None, None, :]
            .expand(-1, allele_count, core_features.shape[1], core_features.shape[2], -1)
            .reshape_as(core_features)
        )
        el_register = self.el_head(core_features + context_by_allele).squeeze(-1)

        core_count = core_valid.shape[1]
        orientation_count = len(orientations)
        register_mask = (
            core_valid[:, :, None].expand(-1, core_count, orientation_count)
            & valid_alleles[:, None, None]
        )
        register_mask = register_mask.reshape(
            batch_size, allele_count, core_count, orientation_count
        )
        ba_register = ba_register.reshape(batch_size, allele_count, core_count, orientation_count)
        el_register = el_register.reshape(batch_size, allele_count, core_count, orientation_count)
        dimensions = (1, 2, 3)
        ba_logits = masked_logmeanexp(
            ba_register,
            register_mask,
            dim=dimensions,
            temperature=self.config.pooling_temperature,
        )
        el_logits = masked_logmeanexp(
            el_register,
            register_mask,
            dim=dimensions,
            temperature=self.config.pooling_temperature,
        )
        return ModelOutput(
            ba_logits=ba_logits,
            el_logits=el_logits,
            ba_register_logits=ba_register,
            el_register_logits=el_register,
            register_mask=register_mask,
        )

    def trainable_parameter_groups(
        self, *, backbone_lr: float, head_lr: float, weight_decay: float
    ) -> list[dict[str, object]]:
        groups: list[dict[str, object]] = []
        for scope, module, learning_rate in (
            ("backbone", self.backbone, backbone_lr),
            ("head", self, head_lr),
        ):
            for decay in (True, False):
                parameters = []
                for name, parameter in module.named_parameters():
                    if scope == "head" and name.startswith("backbone."):
                        continue
                    if not parameter.requires_grad:
                        continue
                    uses_decay = parameter.ndim > 1 and not name.endswith("bias")
                    if uses_decay == decay:
                        parameters.append(parameter)
                if parameters:
                    groups.append(
                        {
                            "params": parameters,
                            "lr": learning_rate,
                            "weight_decay": weight_decay if decay else 0.0,
                        }
                    )
        if not groups:
            raise ValueError("Model has no trainable parameters")
        return groups

    def parameter_summary(self) -> dict[str, int]:
        parameters: Iterable[nn.Parameter] = self.parameters()
        total = sum(parameter.numel() for parameter in parameters)
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


def register_entropy(output: ModelOutput, task: str) -> torch.Tensor:
    logits = output.ba_register_logits if task == "ba" else output.el_register_logits
    flat_logits = logits.flatten(start_dim=1)
    flat_mask = output.register_mask.flatten(start_dim=1)
    masked = flat_logits.masked_fill(~flat_mask, torch.finfo(flat_logits.dtype).min)
    probabilities = torch.softmax(masked, dim=-1)
    log_probabilities = torch.log_softmax(masked, dim=-1)
    probabilities = probabilities.masked_fill(~flat_mask, 0.0)
    log_probabilities = log_probabilities.masked_fill(~flat_mask, 0.0)
    terms = probabilities * log_probabilities
    return -terms.sum(dim=-1).mean()


def initialize_small_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
