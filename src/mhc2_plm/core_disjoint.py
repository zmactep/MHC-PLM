"""Build an evaluation fold whose peptide 9-mers never occur in training folds."""

from __future__ import annotations

import argparse
import gzip
import io
import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from .data import iter_prepared_file, parse_prepared_row, sha256
from .runtime import write_json


def _partition_files(root: Path, task: str, folds: Iterable[int]) -> list[Path]:
    return [
        path
        for fold in folds
        for path in sorted((root / "partitions" / task / f"fold{fold}").glob("*.tsv.gz"))
    ]


def _raw_lines(paths: Iterable[Path]) -> Iterator[str]:
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            for line in stream:
                yield line.rstrip("\n")


def _peptide(line: str) -> str:
    fields = line.split("\t", 2)
    if len(fields) != 3 or not fields[1]:
        raise ValueError("Prepared row has no peptide field")
    return fields[1]


def _target(line: str) -> float:
    return float(line.split("\t", 3)[2])


def _nine_mers(peptide: str) -> Iterator[str]:
    for offset in range(max(len(peptide) - 8, 0)):
        yield peptide[offset : offset + 9]


@contextmanager
def _deterministic_gzip_text(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                yield text


def build_core_disjoint(
    *,
    prepared_root: Path,
    output_root: Path,
    audit_output: Path,
    held_out_fold: int = 1,
) -> tuple[dict[str, object], dict[str, object]]:
    train_folds = [fold for fold in range(1, 6) if fold != held_out_fold]
    train_peptides: set[str] = set()
    train_nine_mers: set[str] = set()
    for task in ("ba", "el"):
        for line in _raw_lines(_partition_files(prepared_root, task, train_folds)):
            peptide = _peptide(line)
            if peptide not in train_peptides:
                train_peptides.add(peptide)
                train_nine_mers.update(_nine_mers(peptide))

    validation_path = prepared_root / "validation-fold1" / "eval.tsv.gz"
    # Evaluation excludes parsed Examples, not only byte-identical TSV rows. Count
    # semantically duplicate rows the same way so the manifest predicts evaluator
    # row counts even when numeric formatting differs or a selected record is repeated.
    fixed_examples = set(iter_prepared_file(validation_path))
    test_peptides: set[str] = set()
    test_nine_mers: set[str] = set()
    shared_test_peptides: set[str] = set()
    core_disjoint_peptides: set[str] = set()
    task_metrics: dict[str, dict[str, object]] = {}
    excluded_metrics: dict[str, dict[str, int]] = {}

    for task in ("ba", "el"):
        output_path = (
            output_root / "partitions" / task / f"fold{held_out_fold}" / "shard-0000.tsv.gz"
        )
        rows = positives = excluded_rows = excluded_positives = 0
        decision_cache: dict[str, bool] = {}
        with _deterministic_gzip_text(output_path) as stream:
            test_paths = _partition_files(prepared_root, task, [held_out_fold])
            for line in _raw_lines(test_paths):
                peptide = _peptide(line)
                if peptide not in test_peptides:
                    peptide_nine_mers = set(_nine_mers(peptide))
                    test_peptides.add(peptide)
                    test_nine_mers.update(peptide_nine_mers)
                    if not train_nine_mers.isdisjoint(peptide_nine_mers):
                        shared_test_peptides.add(peptide)
                is_disjoint = decision_cache.setdefault(
                    peptide,
                    train_nine_mers.isdisjoint(_nine_mers(peptide)),
                )
                if not is_disjoint:
                    continue
                core_disjoint_peptides.add(peptide)
                stream.write(line + "\n")
                rows += 1
                threshold = 0.426 if task == "ba" else 0.5
                positive = _target(line) > threshold
                positives += int(positive)
                if parse_prepared_row(line.split("\t")) in fixed_examples:
                    excluded_rows += 1
                    excluded_positives += int(positive)
        positive_key = "binders_at_0_426" if task == "ba" else "positive"
        task_metrics[task] = {
            "file": str(output_path.relative_to(output_root)),
            "rows": rows,
            positive_key: positives,
            "rows_after_model_selection_exclusion": rows - excluded_rows,
            "sha256": sha256(output_path),
        }
        excluded_metrics[task] = {
            "rows": excluded_rows,
            positive_key: excluded_positives,
        }

    peptide_path = output_root / "core-disjoint-peptides.txt.gz"
    with _deterministic_gzip_text(peptide_path) as stream:
        for peptide in sorted(core_disjoint_peptides):
            stream.write(peptide + "\n")

    shared_nine_mers = train_nine_mers & test_nine_mers
    audit: dict[str, object] = {
        "held_out_fold": held_out_fold,
        "train_folds": train_folds,
        "unique_peptides": {
            "all_test": len(test_peptides),
            "all_train": len(train_peptides),
        },
        "exact_overlaps": {
            "all_test_vs_all_train": len(test_peptides & train_peptides),
        },
        "shared_9mer_audit": {
            "test_peptides_with_train_9mer": len(shared_test_peptides),
            "test_peptides_with_train_9mer_fraction": len(shared_test_peptides)
            / len(test_peptides),
            "test_unique_9mers": len(test_nine_mers),
            "train_unique_9mers": len(train_nine_mers),
            "shared_unique_9mers": len(shared_nine_mers),
            "shared_test_9mer_fraction": len(shared_nine_mers) / len(test_nine_mers),
        },
        "status": "no_exact_peptide_leakage",
    }
    manifest: dict[str, object] = {
        "schema_version": 1,
        "held_out_fold": held_out_fold,
        "method": (
            "Keep a held-out peptide only when none of its overlapping 9-mers occurs "
            "in any BA or EL peptide from the training folds."
        ),
        "peptides": {
            "file": peptide_path.name,
            "rows": len(core_disjoint_peptides),
            "sha256": sha256(peptide_path),
        },
        "model_selection_exclusion": {
            "file": str(validation_path.relative_to(prepared_root)),
            **excluded_metrics,
        },
        "tasks": task_metrics,
    }
    write_json(audit, audit_output)
    write_json(manifest, output_root / "manifest.json")
    return audit, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/prepared/core-disjoint-fold1"),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=Path("analysis/split-audit-exact-peptides.json"),
    )
    parser.add_argument("--held-out-fold", type=int, default=1)
    args = parser.parse_args()
    audit, manifest = build_core_disjoint(
        prepared_root=args.prepared_root.resolve(),
        output_root=args.output_root.resolve(),
        audit_output=args.audit_output.resolve(),
        held_out_fold=args.held_out_fold,
    )
    print(json.dumps({"audit": audit, "manifest": manifest}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
