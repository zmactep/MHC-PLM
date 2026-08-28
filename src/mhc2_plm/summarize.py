"""Build machine-readable JSON and TSV summaries for completed study runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .runtime import write_json

EVALUATION_DIRS = {
    "fixed": "evaluation-fixed",
    "core_disjoint": "evaluation-core-disjoint",
    "full_fold": "evaluation-full-fold",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}")
            records.append(value)
    return records


def _evaluation_metrics(metrics: dict[str, Any] | None) -> dict[str, float | int] | None:
    if metrics is None:
        return None
    ba = metrics.get("ba", {})
    el = metrics.get("el", {})
    return {
        "ba_examples": int(ba.get("examples", 0)),
        "ba_auroc": float(ba.get("auroc_500nm", float("nan"))),
        "ba_ap": float(ba.get("average_precision_500nm", float("nan"))),
        "ba_pearson": float(ba.get("pearson_r", float("nan"))),
        "ba_spearman": float(ba.get("spearman_r", float("nan"))),
        "ba_mse": float(ba.get("mse", float("nan"))),
        "el_examples": int(el.get("examples", 0)),
        "el_auroc": float(el.get("auroc", float("nan"))),
        "el_ap": float(el.get("average_precision", float("nan"))),
    }


def summarize_run(run_dir: Path) -> dict[str, Any] | None:
    best = _read_json(run_dir / "best-metrics.json")
    metadata = _read_json(run_dir / "run-metadata.json")
    history = _read_history(run_dir / "history.jsonl")
    evaluations = {
        label: _evaluation_metrics(_read_json(run_dir / directory / "metrics.json"))
        for label, directory in EVALUATION_DIRS.items()
    }
    if best is None and metadata is None and not history and not any(evaluations.values()):
        return None

    parameters = (metadata or {}).get("parameters", {})
    return {
        "run": run_dir.name,
        "epochs_completed": len(history),
        "best_epoch": int(best["epoch"]) + 1 if best and "epoch" in best else None,
        "best_composite": float(best["best_metric"]) if best else None,
        "training_seconds": sum(float(record.get("training_seconds", 0.0)) for record in history),
        "evaluation_seconds": sum(
            float(record.get("evaluation_seconds", 0.0)) for record in history
        ),
        "parameters": {
            key: int(parameters[key])
            for key in ("total", "trainable", "frozen")
            if key in parameters
        },
        "evaluations": evaluations,
    }


def build_summary(runs_root: Path) -> dict[str, Any]:
    runs = []
    for run_dir in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        summary = summarize_run(run_dir)
        if summary is not None:
            runs.append(summary)
    return {"runs_root": str(runs_root.resolve()), "runs": runs}


def _write_tsv(summary: dict[str, Any], path: Path) -> None:
    fields = [
        "run",
        "epochs_completed",
        "best_epoch",
        "best_composite",
        "total_parameters",
        "trainable_parameters",
        "training_seconds",
        "evaluation",
        "ba_examples",
        "ba_auroc",
        "ba_ap",
        "ba_pearson",
        "ba_spearman",
        "ba_mse",
        "el_examples",
        "el_auroc",
        "el_ap",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for run in summary["runs"]:
            for label, metrics in run["evaluations"].items():
                if metrics is None:
                    continue
                writer.writerow(
                    {
                        "run": run["run"],
                        "epochs_completed": run["epochs_completed"],
                        "best_epoch": run["best_epoch"],
                        "best_composite": run["best_composite"],
                        "total_parameters": run["parameters"].get("total"),
                        "trainable_parameters": run["parameters"].get("trainable"),
                        "training_seconds": run["training_seconds"],
                        "evaluation": label,
                        **metrics,
                    }
                )
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-tsv", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = build_summary(args.runs_root.resolve())
    write_json(summary, args.output_json.resolve())
    _write_tsv(summary, args.output_tsv.resolve())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
