"""Prepared-data datasets and protein tokenization."""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from .config import DataConfig
from .data import Example, iter_prepared_file, list_partition_shards

TASK_TO_ID = {"ba": 0, "el": 1}


class ProteinTokenizer(Protocol):
    pad_token_id: int

    def encode(self, sequences: Sequence[str], max_length: int) -> dict[str, torch.Tensor]: ...


class SmallProteinTokenizer:
    alphabet = "ACDEFGHIKLMNPQRSTVWYXBZJUO"

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.unknown_token_id = 1
        self.tokens = {character: index + 2 for index, character in enumerate(self.alphabet)}
        self.vocab_size = len(self.tokens) + 2

    def encode(self, sequences: Sequence[str], max_length: int) -> dict[str, torch.Tensor]:
        if not sequences:
            raise ValueError("Cannot tokenize an empty sequence collection")
        longest = min(max(len(sequence) for sequence in sequences), max_length)
        input_ids = torch.full((len(sequences), longest), self.pad_token_id, dtype=torch.long)
        residue_mask = torch.zeros((len(sequences), longest), dtype=torch.bool)
        for row, sequence in enumerate(sequences):
            encoded = [
                self.tokens.get(character.upper(), self.unknown_token_id)
                for character in sequence[:max_length]
            ]
            if not encoded:
                continue
            input_ids[row, : len(encoded)] = torch.tensor(encoded, dtype=torch.long)
            residue_mask[row, : len(encoded)] = True
        return {
            "input_ids": input_ids,
            "attention_mask": residue_mask.to(torch.long),
            "residue_mask": residue_mask,
        }


class HuggingFaceProteinTokenizer:
    def __init__(self, model_name: str, cache_dir: Path, revision: str | None):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, revision=revision
        )
        if self.tokenizer.pad_token_id is None:
            raise ValueError(f"{model_name} tokenizer does not define a padding token")
        self.pad_token_id = int(self.tokenizer.pad_token_id)

    def encode(self, sequences: Sequence[str], max_length: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            list(sequences),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        attention_mask = encoded["attention_mask"].to(torch.bool)
        special = encoded.pop("special_tokens_mask").to(torch.bool)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": attention_mask.to(torch.long),
            "residue_mask": attention_mask & ~special,
        }


@dataclasses.dataclass
class Batch:
    peptide_input_ids: torch.Tensor
    peptide_attention_mask: torch.Tensor
    peptide_residue_mask: torch.Tensor
    context_input_ids: torch.Tensor
    context_attention_mask: torch.Tensor
    context_residue_mask: torch.Tensor
    mhc_input_ids: torch.Tensor
    mhc_attention_mask: torch.Tensor
    mhc_residue_mask: torch.Tensor
    allele_mask: torch.Tensor
    targets: torch.Tensor
    tasks: torch.Tensor
    peptides: list[str]
    contexts: list[str]
    allele_names: list[tuple[str, ...]]

    def to(self, device: torch.device) -> Batch:
        values: dict[str, Any] = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            values[field.name] = (
                value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            )
        return Batch(**values)


class ProteinBatchCollator:
    def __init__(
        self,
        tokenizer: ProteinTokenizer,
        *,
        max_peptide_length: int,
        max_context_length: int,
        max_mhc_length: int,
        max_alleles: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_peptide_length = max_peptide_length
        self.max_context_length = max_context_length
        self.max_mhc_length = max_mhc_length
        self.max_alleles = max_alleles

    def __call__(self, examples: Sequence[Example]) -> Batch:
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        peptides = [example.peptide for example in examples]
        contexts = [example.context for example in examples]
        peptide_tokens = self.tokenizer.encode(peptides, self.max_peptide_length)
        context_tokens = self.tokenizer.encode(contexts, self.max_context_length)

        allele_count = min(
            max(len(example.mhc_sequences) for example in examples), self.max_alleles
        )
        flat_sequences = [
            sequence for example in examples for sequence in example.mhc_sequences[:allele_count]
        ]
        flat_tokens = self.tokenizer.encode(flat_sequences, self.max_mhc_length)
        mhc_length = flat_tokens["input_ids"].shape[1]
        batch_size = len(examples)
        mhc_input_ids = torch.full(
            (batch_size, allele_count, mhc_length),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        mhc_attention_mask = torch.zeros((batch_size, allele_count, mhc_length), dtype=torch.long)
        mhc_residue_mask = torch.zeros((batch_size, allele_count, mhc_length), dtype=torch.bool)
        allele_mask = torch.zeros((batch_size, allele_count), dtype=torch.bool)

        offset = 0
        for row, example in enumerate(examples):
            count = min(len(example.mhc_sequences), allele_count)
            mhc_input_ids[row, :count] = flat_tokens["input_ids"][offset : offset + count]
            mhc_attention_mask[row, :count] = flat_tokens["attention_mask"][offset : offset + count]
            mhc_residue_mask[row, :count] = flat_tokens["residue_mask"][offset : offset + count]
            allele_mask[row, :count] = True
            offset += count

        return Batch(
            peptide_input_ids=peptide_tokens["input_ids"],
            peptide_attention_mask=peptide_tokens["attention_mask"],
            peptide_residue_mask=peptide_tokens["residue_mask"],
            context_input_ids=context_tokens["input_ids"],
            context_attention_mask=context_tokens["attention_mask"],
            context_residue_mask=context_tokens["residue_mask"],
            mhc_input_ids=mhc_input_ids,
            mhc_attention_mask=mhc_attention_mask,
            mhc_residue_mask=mhc_residue_mask,
            allele_mask=allele_mask,
            targets=torch.tensor([example.target for example in examples], dtype=torch.float32),
            tasks=torch.tensor(
                [TASK_TO_ID[example.task] for example in examples], dtype=torch.long
            ),
            peptides=peptides,
            contexts=contexts,
            allele_names=[example.allele_names for example in examples],
        )


class InMemoryDataset(Dataset[Example]):
    def __init__(self, paths: Sequence[Path], task: str):
        self.examples = [
            example
            for path in paths
            for example in iter_prepared_file(path)
            if example.task == task
        ]
        if not self.examples:
            raise ValueError(f"No {task.upper()} examples found in {', '.join(map(str, paths))}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Example:
        return self.examples[index]


class ShardedIterableDataset(IterableDataset[Example]):
    def __init__(
        self,
        paths: Sequence[Path],
        *,
        seed: int,
        shuffle_buffer: int,
        training: bool,
        exclude: frozenset[Example] = frozenset(),
    ) -> None:
        super().__init__()
        self.paths = list(paths)
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.training = training
        self.exclude = exclude
        self.epoch = 0
        self.iteration = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.iteration = 0

    def _assigned_paths(self) -> list[Path]:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        workers = worker.num_workers if worker else 1
        shard_id = rank * workers + worker_id
        shard_count = world_size * workers
        paths = list(self.paths)
        if self.training:
            random.Random(self.seed + self.epoch).shuffle(paths)
        return paths[shard_id::shard_count]

    def __iter__(self) -> Iterator[Example]:
        paths = self._assigned_paths()
        if not paths:
            return iter(())
        source = (
            example
            for path in paths
            for example in iter_prepared_file(path)
            if example not in self.exclude
        )
        if not self.training or self.shuffle_buffer <= 1:
            yield from source
            return
        worker = get_worker_info()
        if worker is None:
            cycle_seed = self.iteration
            self.iteration += 1
        else:
            # A new worker seed is assigned whenever cycling(loader) creates a
            # fresh iterator, so oversampled BA data does not repeat one order.
            cycle_seed = worker.seed
        rng = random.Random(self.seed + self.epoch * 104729 + cycle_seed)
        buffer: list[Example] = []
        for example in source:
            if len(buffer) < self.shuffle_buffer:
                buffer.append(example)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = example
        rng.shuffle(buffer)
        yield from buffer


@dataclasses.dataclass
class TaskLoaders:
    ba: DataLoader[Batch]
    el: DataLoader[Batch]
    datasets: tuple[Dataset[Example] | IterableDataset[Example], ...]

    def set_epoch(self, epoch: int) -> None:
        for dataset in self.datasets:
            setter = getattr(dataset, "set_epoch", None)
            if setter is not None:
                setter(epoch)
        for loader in (self.ba, self.el):
            sampler_setter = getattr(loader.sampler, "set_epoch", None)
            if sampler_setter is not None:
                sampler_setter(epoch)


def _distributed_sampler(dataset: Dataset[Example], *, shuffle: bool, seed: int):
    if not dist.is_available() or not dist.is_initialized():
        return None
    return torch.utils.data.DistributedSampler(dataset, shuffle=shuffle, seed=seed)


def build_loaders(
    config: DataConfig,
    tokenizer: ProteinTokenizer,
    *,
    split: str,
    seed: int,
) -> TaskLoaders:
    if split not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    training = split == "train"
    data_root = config.eval_root if not training and config.eval_root else config.root
    pilot_path = data_root / f"{split}.tsv.gz"
    collator = ProteinBatchCollator(
        tokenizer,
        max_peptide_length=config.max_peptide_length,
        max_context_length=config.max_context_length,
        max_mhc_length=config.max_mhc_length,
        max_alleles=config.max_alleles,
    )
    batch_size = config.batch_size if training else config.eval_batch_size

    datasets: dict[str, Dataset[Example] | IterableDataset[Example]] = {}
    for task in ("ba", "el"):
        if pilot_path.is_file():
            dataset: Dataset[Example] | IterableDataset[Example] = InMemoryDataset(
                [pilot_path], task
            )
        else:
            exclude = (
                frozenset(
                    example
                    for example in iter_prepared_file(config.eval_exclude)
                    if example.task == task
                )
                if not training and config.eval_exclude is not None
                else frozenset()
            )
            folds = (
                [value for value in range(1, 6) if value != config.fold]
                if training
                else [config.fold]
            )
            paths = list_partition_shards(data_root, task, folds)
            dataset = ShardedIterableDataset(
                paths,
                seed=seed + TASK_TO_ID[task] * 1009,
                shuffle_buffer=config.shuffle_buffer,
                training=training,
                exclude=exclude,
            )
        datasets[task] = dataset

    loaders: dict[str, DataLoader[Batch]] = {}
    for task, dataset in datasets.items():
        sampler = (
            _distributed_sampler(dataset, shuffle=training, seed=seed)
            if isinstance(dataset, Dataset) and not isinstance(dataset, IterableDataset)
            else None
        )
        loaders[task] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=training and sampler is None and not isinstance(dataset, IterableDataset),
            sampler=sampler,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=training,
            collate_fn=collator,
            # Epoch state is mutated in the parent process. Recreate iterable workers so
            # every epoch receives the updated deterministic shuffle seed.
            persistent_workers=(
                config.num_workers > 0 and not isinstance(dataset, IterableDataset)
            ),
        )
    return TaskLoaders(
        ba=loaders["ba"],
        el=loaders["el"],
        datasets=tuple(datasets.values()),
    )


def build_tokenizer(
    backbone: str,
    model_name: str | None,
    cache_dir: Path,
    model_revision: str | None = None,
) -> ProteinTokenizer:
    if backbone == "small":
        return SmallProteinTokenizer()
    if not model_name:
        raise ValueError("A Hugging Face model name is required")
    return HuggingFaceProteinTokenizer(model_name, cache_dir, model_revision)
