"""Task-specific MHC-II metrics and prediction records."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score

from .data import BINDER_THRESHOLD


@dataclasses.dataclass
class PredictionRecords:
    targets: list[float] = dataclasses.field(default_factory=list)
    scores: list[float] = dataclasses.field(default_factory=list)
    peptides: list[str] = dataclasses.field(default_factory=list)
    alleles: list[str] = dataclasses.field(default_factory=list)

    def extend(self, other: PredictionRecords) -> None:
        self.targets.extend(other.targets)
        self.scores.extend(other.scores)
        self.peptides.extend(other.peptides)
        self.alleles.extend(other.alleles)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PredictionRecords:
        return cls(**value)


def _safe_auc(targets: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(targets, scores)) if np.unique(targets).size == 2 else math.nan


def _safe_ap(targets: np.ndarray, scores: np.ndarray) -> float:
    return (
        float(average_precision_score(targets, scores))
        if np.unique(targets).size == 2
        else math.nan
    )


def _safe_correlation(function, targets: np.ndarray, scores: np.ndarray) -> float:
    if targets.size < 2 or np.std(targets) == 0 or np.std(scores) == 0:
        return math.nan
    return float(function(targets, scores).statistic)


def compute_metrics(task: str, records: PredictionRecords) -> dict[str, float | int]:
    targets = np.asarray(records.targets, dtype=np.float64)
    scores = np.asarray(records.scores, dtype=np.float64)
    if targets.size == 0:
        raise ValueError(f"No {task.upper()} predictions to evaluate")
    if task == "ba":
        binary = targets > BINDER_THRESHOLD
        return {
            "examples": int(targets.size),
            "mse": float(mean_squared_error(targets, scores)),
            "pearson_r": _safe_correlation(pearsonr, targets, scores),
            "spearman_r": _safe_correlation(spearmanr, targets, scores),
            "auroc_500nm": _safe_auc(binary, scores),
            "average_precision_500nm": _safe_ap(binary, scores),
        }
    binary = targets > 0.5
    return {
        "examples": int(targets.size),
        "auroc": _safe_auc(binary, scores),
        "average_precision": _safe_ap(binary, scores),
        "positive_fraction": float(binary.mean()),
    }


def composite_metric(metrics: dict[str, dict[str, float | int]]) -> float:
    candidates = [
        metrics["ba"].get("auroc_500nm"),
        metrics["ba"].get("pearson_r"),
        metrics["el"].get("auroc"),
        metrics["el"].get("average_precision"),
    ]
    finite = [float(value) for value in candidates if value is not None and math.isfinite(value)]
    return float(np.mean(finite)) if finite else -math.inf
