"""Compare aligned prediction files and score unweighted model ensembles."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from .metrics import PredictionRecords, composite_metric, compute_metrics
from .runtime import write_json


@dataclass(frozen=True)
class PredictionRow:
    task: str
    peptide: str
    alleles: str
    target: float
    score: float


def _open_text(path: Path, mode: str) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8", newline="")
    return path.open(mode, encoding="utf-8", newline="")


def read_predictions(path: Path) -> list[PredictionRow]:
    with _open_text(path, "rt") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        expected = {"task", "peptide", "alleles", "target", "score"}
        if set(reader.fieldnames or ()) != expected:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return [
            PredictionRow(
                task=row["task"],
                peptide=row["peptide"],
                alleles=row["alleles"],
                target=float(row["target"]),
                score=float(row["score"]),
            )
            for row in reader
        ]


def _validate_alignment(reference: list[PredictionRow], candidate: list[PredictionRow]) -> None:
    if len(reference) != len(candidate):
        raise ValueError(f"Prediction lengths differ: {len(reference)} != {len(candidate)}")
    for index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        left_identity = (left.task, left.peptide, left.alleles)
        right_identity = (right.task, right.peptide, right.alleles)
        if left_identity != right_identity or not np.isclose(left.target, right.target):
            raise ValueError(f"Predictions are not aligned at row {index + 2}")


def _metrics(rows: list[PredictionRow], scores: np.ndarray) -> dict[str, object]:
    by_task: dict[str, PredictionRecords] = {"ba": PredictionRecords(), "el": PredictionRecords()}
    for row, score in zip(rows, scores.tolist(), strict=True):
        records = by_task[row.task]
        records.targets.append(row.target)
        records.scores.append(score)
        records.peptides.append(row.peptide)
        records.alleles.append(row.alleles)
    task_metrics = {task: compute_metrics(task, records) for task, records in by_task.items()}
    return {"evaluation": task_metrics, "composite_metric": composite_metric(task_metrics)}


def compare_predictions(
    inputs: dict[str, list[PredictionRow]],
) -> tuple[dict[str, object], tuple[str, ...], np.ndarray]:
    if len(inputs) < 2:
        raise ValueError("At least two prediction files are required")
    labels = tuple(inputs)
    reference = inputs[labels[0]]
    for label in labels[1:]:
        _validate_alignment(reference, inputs[label])
    score_matrix = np.asarray([[row.score for row in inputs[label]] for label in labels])
    comparisons: dict[str, object] = {}
    for size in range(1, len(labels) + 1):
        for selected in itertools.combinations(range(len(labels)), size):
            selected_labels = tuple(labels[index] for index in selected)
            name = "+".join(selected_labels)
            comparisons[name] = {
                "members": list(selected_labels),
                **_metrics(reference, score_matrix[list(selected)].mean(axis=0)),
            }
    best_name = max(
        comparisons,
        key=lambda name: float(comparisons[name]["composite_metric"]),  # type: ignore[index]
    )
    best_labels = tuple(comparisons[best_name]["members"])  # type: ignore[arg-type,index]
    best_indices = [labels.index(label) for label in best_labels]
    return comparisons, best_labels, score_matrix[best_indices].mean(axis=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Aligned predictions.tsv.gz file; repeat for each model",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths: dict[str, Path] = {}
    for value in args.input:
        label, separator, raw_path = value.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError(f"Invalid --input value: {value!r}; expected LABEL=PATH")
        if label in paths:
            raise ValueError(f"Duplicate input label: {label}")
        paths[label] = Path(raw_path).resolve()
    inputs = {label: read_predictions(path) for label, path in paths.items()}
    comparisons, best_labels, best_scores = compare_predictions(inputs)
    best_individual = max(
        paths,
        key=lambda label: float(comparisons[label]["composite_metric"]),  # type: ignore[index]
    )
    reference = inputs[next(iter(inputs))]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "inputs": {label: str(path) for label, path in paths.items()},
        "best_ensemble": list(best_labels),
        "best_individual": best_individual,
        "comparisons": comparisons,
    }
    write_json(summary, output_dir / "comparison.json")
    (output_dir / "best-individual.txt").write_text(
        f"{best_individual}\n", encoding="utf-8"
    )
    with _open_text(output_dir / "best-ensemble-predictions.tsv.gz", "wt") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["task", "peptide", "alleles", "target", "score"])
        for row, score in zip(reference, best_scores.tolist(), strict=True):
            writer.writerow([row.task, row.peptide, row.alleles, row.target, score])
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
