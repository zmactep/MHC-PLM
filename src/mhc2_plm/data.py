"""Prepare deterministic, sharded NetMHCIIpan BA+EL datasets."""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import gzip
import hashlib
import io
import json
import os
import random
import shutil
import tarfile
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TextIO

from tqdm import tqdm

SCHEMA_VERSION = 1
BINDER_THRESHOLD = 0.426
TASKS = ("ba", "el")


@dataclasses.dataclass(frozen=True)
class Example:
    task: str
    peptide: str
    target: float
    context: str
    allele_names: tuple[str, ...]
    mhc_sequences: tuple[str, ...]

    def validate(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"Unsupported task: {self.task}")
        if len(self.peptide) < 9:
            raise ValueError(f"Peptide is shorter than the MHC-II core: {self.peptide}")
        if not 0.0 <= self.target <= 1.0:
            raise ValueError(f"Target outside [0, 1]: {self.target}")
        if not self.allele_names or len(self.allele_names) != len(self.mhc_sequences):
            raise ValueError("Every example needs one or more resolved allele sequences")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compact_allele(value: str) -> str:
    compact = "".join(character for character in value.upper() if character.isalnum())
    return compact[3:] if compact.startswith("HLA") else compact


class AlleleResolver:
    def __init__(self, pseudosequences: dict[str, str], samples: dict[str, tuple[str, ...]]):
        self.pseudosequences = pseudosequences
        self.samples = samples
        self.aliases: dict[str, str] = {}
        for name in pseudosequences:
            compact = _compact_allele(name)
            previous = self.aliases.setdefault(compact, name)
            if previous != name and pseudosequences[previous] != pseudosequences[name]:
                raise ValueError(f"Conflicting compact allele alias {compact}: {previous}, {name}")

    @classmethod
    def from_files(cls, pseudosequence_path: Path, allelelist_path: Path) -> AlleleResolver:
        pseudosequences: dict[str, str] = {}
        with pseudosequence_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 2:
                    raise ValueError(f"Malformed pseudosequence line {line_number}")
                name, sequence = fields
                previous = pseudosequences.setdefault(name, sequence)
                if previous != sequence:
                    raise ValueError(f"Conflicting pseudosequences for {name}")

        samples: dict[str, tuple[str, ...]] = {}
        with allelelist_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 2:
                    raise ValueError(f"Malformed allele-list line {line_number}")
                sample, alleles = fields
                samples[sample] = tuple(part for part in alleles.split(",") if part)
        return cls(pseudosequences, samples)

    def resolve_name(self, name: str) -> str | None:
        if name in self.pseudosequences:
            return name
        return self.aliases.get(_compact_allele(name))

    def resolve(self, source: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        raw_names = self.samples.get(source, (source,))
        resolved_names: list[str] = []
        sequences: list[str] = []
        for raw_name in raw_names:
            name = self.resolve_name(raw_name)
            if name is None:
                return None
            if name not in resolved_names:
                resolved_names.append(name)
                sequences.append(self.pseudosequences[name])
        return tuple(resolved_names), tuple(sequences)


def safe_extract(archive: Path, destination: Path) -> Path:
    """Extract a tar archive atomically and reject path traversal."""
    if destination.exists():
        return locate_data_root(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        # DTU currently serves an uncompressed tar stream under a .tar.gz filename.
        # Auto-detection also keeps the loader compatible if the container is corrected.
        with tarfile.open(archive, "r:*") as bundle:
            root = staging.resolve()
            for member in bundle.getmembers():
                target = (staging / member.name).resolve()
                if target != root and root not in target.parents:
                    raise ValueError(f"Archive contains unsafe path: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    raise ValueError(f"Archive contains an unsupported entry: {member.name}")
            # Python 3.10 has no tarfile extraction filters. The complete member list is
            # validated above before this trusted, pinned archive is extracted.
            bundle.extractall(staging)
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return locate_data_root(destination)


def locate_data_root(root: Path) -> Path:
    candidates = [root, *[path for path in root.iterdir() if path.is_dir()]]
    for candidate in candidates:
        if any(candidate.glob("*BA*")) or any(candidate.glob("c???_ba*")):
            return candidate
    raise FileNotFoundError(f"Could not locate NetMHCIIpan data files below {root}")


def discover_partitions(root: Path) -> dict[str, dict[int, Path]]:
    """Find canonical 5-way BA/EL source partitions in 4.0 or 4.3 layouts."""
    partitions: dict[str, dict[int, Path]] = {task: {} for task in TASKS}
    for task in TASKS:
        task_upper = task.upper()
        for fold in range(1, 6):
            zero_based_fold = fold - 1
            candidates = [
                root / f"c{zero_based_fold:03d}_{task}",
                root / f"c{zero_based_fold:03d}_{task}.txt",
                root / f"test_{task_upper}{fold}.txt",
                root / f"test{task_upper}{fold}.txt",
            ]
            match = next((path for path in candidates if path.is_file()), None)
            if match is None:
                globbed = sorted(root.glob(f"c{zero_based_fold:03d}_{task}*"))
                match = next((path for path in globbed if path.is_file()), None)
            if match is None:
                raise FileNotFoundError(f"Missing fold {fold} {task.upper()} partition in {root}")
            partitions[task][fold] = match
    return partitions


def iter_source(
    path: Path, task: str, resolver: AlleleResolver
) -> Iterator[Example | tuple[str, str]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 4:
                raise ValueError(f"Malformed {path}:{line_number}")
            peptide, raw_target, source, context = fields[:4]
            resolved = resolver.resolve(source)
            if resolved is None:
                yield ("unresolved", source)
                continue
            allele_names, mhc_sequences = resolved
            example = Example(
                task=task,
                peptide=peptide.upper(),
                target=float(raw_target),
                context=context.upper(),
                allele_names=allele_names,
                mhc_sequences=mhc_sequences,
            )
            example.validate()
            yield example


@contextlib.contextmanager
def deterministic_gzip_text(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                yield text


def serialize_example(example: Example) -> list[str]:
    return [
        example.task,
        example.peptide,
        format(example.target, ".9g"),
        example.context,
        ";".join(example.allele_names),
        ";".join(example.mhc_sequences),
    ]


def parse_prepared_row(row: Sequence[str]) -> Example:
    if len(row) != 6:
        raise ValueError(f"Prepared row has {len(row)} fields instead of 6")
    task, peptide, target, context, allele_names, mhc_sequences = row
    example = Example(
        task=task,
        peptide=peptide,
        target=float(target),
        context=context,
        allele_names=tuple(allele_names.split(";")),
        mhc_sequences=tuple(mhc_sequences.split(";")),
    )
    example.validate()
    return example


def iter_prepared_file(path: Path) -> Iterator[Example]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        for row in reader:
            yield parse_prepared_row(row)


def _stable_shard(example: Example, shard_count: int) -> int:
    key = f"{example.task}\0{example.peptide}\0{';'.join(example.allele_names)}".encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return value % shard_count


def prepare_partitions(
    archive: Path,
    extracted: Path,
    prepared: Path,
    *,
    expected_sha256: str | None,
    train_shards: int,
) -> dict[str, object]:
    archive_digest = sha256(archive)
    if expected_sha256 and archive_digest != expected_sha256:
        raise ValueError(
            f"Archive SHA-256 mismatch: expected {expected_sha256}, got {archive_digest}"
        )
    manifest_path = prepared / "manifest.json"
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("source", {}).get("sha256") != archive_digest:
            raise ValueError("Existing prepared data belongs to a different source archive")
        return manifest

    data_root = safe_extract(archive, extracted)
    pseudosequence_path = data_root / "pseudosequence.2023.dat"
    if not pseudosequence_path.is_file():
        pseudosequence_path = data_root / "pseudosequence.2016.all.X.dat"
    allelelist_path = data_root / "allelelist"
    if not allelelist_path.is_file():
        allelelist_path = data_root / "allelelist.txt"
    if not pseudosequence_path.is_file() or not allelelist_path.is_file():
        raise FileNotFoundError("The archive is missing pseudosequence or allele-list data")
    resolver = AlleleResolver.from_files(pseudosequence_path, allelelist_path)
    partitions = discover_partitions(data_root)

    prepared.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{prepared.name}-", dir=prepared.parent))
    stats: dict[str, dict[str, dict[str, object]]] = {task: {} for task in TASKS}
    unresolved: dict[str, int] = defaultdict(int)
    try:
        for task in TASKS:
            for fold, source_path in partitions[task].items():
                output_dir = staging / "partitions" / task / f"fold{fold}"
                output_dir.mkdir(parents=True, exist_ok=True)
                stack = contextlib.ExitStack()
                writers: list[csv.writer] = []
                try:
                    for shard in range(train_shards):
                        stream = stack.enter_context(
                            deterministic_gzip_text(output_dir / f"shard-{shard:04d}.tsv.gz")
                        )
                        writers.append(csv.writer(stream, delimiter="\t", lineterminator="\n"))

                    rows = positives = binders = max_alleles = 0
                    for item in tqdm(
                        iter_source(source_path, task, resolver),
                        desc=f"prepare {task.upper()} fold {fold}",
                        unit="rows",
                    ):
                        if isinstance(item, tuple):
                            unresolved[item[1]] += 1
                            continue
                        writers[_stable_shard(item, train_shards)].writerow(serialize_example(item))
                        rows += 1
                        positives += int(item.target > 0.0)
                        binders += int(item.target > BINDER_THRESHOLD)
                        max_alleles = max(max_alleles, len(item.allele_names))
                finally:
                    stack.close()
                stats[task][str(fold)] = {
                    "rows": rows,
                    "positive_target": positives,
                    "binders_at_0_426": binders,
                    "max_candidate_alleles": max_alleles,
                    "source_file": source_path.name,
                    "source_sha256": sha256(source_path),
                    "shards": train_shards,
                }

        if unresolved:
            preview = ", ".join(
                f"{key} ({value})" for key, value in sorted(unresolved.items())[:20]
            )
            raise ValueError(f"Unresolved allele/sample identifiers: {preview}")

        manifest: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "source": {
                "archive": archive.name,
                "sha256": archive_digest,
                "url": (
                    "https://services.healthtech.dtu.dk/suppl/immunology/"
                    "NetMHCIIpan-4.3/NetMHCIIpan_train.tar.gz"
                ),
            },
            "pseudosequences": {
                "file": pseudosequence_path.name,
                "sha256": sha256(pseudosequence_path),
                "alleles": len(resolver.pseudosequences),
            },
            "partitions": stats,
            "record_fields": [
                "task",
                "peptide",
                "target",
                "context",
                "allele_names",
                "mhc_sequences",
            ],
        }
        with (staging / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(staging, prepared)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


class Reservoir:
    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.random = random.Random(seed)
        self.items: list[Example] = []
        self.seen = 0

    def add(self, item: Example) -> None:
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
            return
        index = self.random.randrange(self.seen)
        if index < self.capacity:
            self.items[index] = item


def list_partition_shards(prepared: Path, task: str, folds: Iterable[int]) -> list[Path]:
    paths: list[Path] = []
    for fold in folds:
        paths.extend(sorted((prepared / "partitions" / task / f"fold{fold}").glob("*.tsv.gz")))
    if not paths:
        raise FileNotFoundError(f"No prepared {task.upper()} shards in {prepared}")
    return paths


def _stratum(example: Example) -> str:
    if example.task == "ba":
        return f"ba_{'binder' if example.target > BINDER_THRESHOLD else 'nonbinder'}"
    return f"el_{'positive' if example.target > 0.5 else 'negative'}"


def prepare_pilot(
    prepared: Path,
    destination: Path,
    *,
    fold: int,
    train_per_stratum: int,
    eval_per_stratum: int,
    seed: int,
) -> dict[str, object]:
    if (destination / "manifest.json").is_file():
        with (destination / "manifest.json").open(encoding="utf-8") as stream:
            return json.load(stream)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        results: dict[str, object] = {}
        for split, folds, capacity in (
            ("train", [value for value in range(1, 6) if value != fold], train_per_stratum),
            ("eval", [fold], eval_per_stratum),
        ):
            reservoirs = {
                name: Reservoir(capacity, seed + index + (0 if split == "train" else 100))
                for index, name in enumerate(
                    ("ba_binder", "ba_nonbinder", "el_positive", "el_negative")
                )
            }
            for task in TASKS:
                for path in list_partition_shards(prepared, task, folds):
                    for example in iter_prepared_file(path):
                        reservoirs[_stratum(example)].add(example)
            selected = [item for reservoir in reservoirs.values() for item in reservoir.items]
            random.Random(seed + (0 if split == "train" else 1)).shuffle(selected)
            output_path = staging / f"{split}.tsv.gz"
            with deterministic_gzip_text(output_path) as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerows(serialize_example(example) for example in selected)
            results[split] = {
                "file": output_path.name,
                "sha256": sha256(output_path),
                "rows": len(selected),
                "strata": {name: len(reservoir.items) for name, reservoir in reservoirs.items()},
            }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "source_manifest_sha256": sha256(prepared / "manifest.json"),
            "held_out_fold": fold,
            "seed": seed,
            "splits": results,
        }
        with (staging / "manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(staging, destination)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _print_manifest(manifest: dict[str, object]) -> None:
    print(json.dumps(manifest, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Extract and shard the full BA+EL corpus")
    prepare.add_argument("--archive", type=Path, required=True)
    prepare.add_argument("--extracted", type=Path, required=True)
    prepare.add_argument("--prepared", type=Path, required=True)
    prepare.add_argument("--expected-sha256")
    prepare.add_argument("--shards", type=int, default=64)

    pilot = subparsers.add_parser("pilot", help="Create a small stratified pilot dataset")
    pilot.add_argument("--prepared", type=Path, required=True)
    pilot.add_argument("--destination", type=Path, required=True)
    pilot.add_argument("--fold", type=int, default=1)
    pilot.add_argument("--train-per-stratum", type=int, default=512)
    pilot.add_argument("--eval-per-stratum", type=int, default=128)
    pilot.add_argument("--seed", type=int, default=1111)

    inspect = subparsers.add_parser("inspect", help="Print a prepared manifest")
    inspect.add_argument("manifest", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        if args.shards < 1:
            raise ValueError("--shards must be positive")
        manifest = prepare_partitions(
            args.archive.resolve(),
            args.extracted.resolve(),
            args.prepared.resolve(),
            expected_sha256=args.expected_sha256,
            train_shards=args.shards,
        )
    elif args.command == "pilot":
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        manifest = prepare_pilot(
            args.prepared.resolve(),
            args.destination.resolve(),
            fold=args.fold,
            train_per_stratum=args.train_per_stratum,
            eval_per_stratum=args.eval_per_stratum,
            seed=args.seed,
        )
    else:
        with args.manifest.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    _print_manifest(manifest)


if __name__ == "__main__":
    main()
