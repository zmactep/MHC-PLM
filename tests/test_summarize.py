import json

from mhc2_plm.summarize import build_summary, summarize_run


def _write_json(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_summarize_run_collects_training_and_evaluation(tmp_path) -> None:
    run_dir = tmp_path / "model-a"
    _write_json(
        run_dir / "best-metrics.json",
        {"epoch": 2, "best_metric": 0.84},
    )
    _write_json(
        run_dir / "run-metadata.json",
        {"parameters": {"total": 100, "trainable": 20, "frozen": 80}},
    )
    (run_dir / "history.jsonl").write_text(
        "{\"training_seconds\": 10, \"evaluation_seconds\": 2}\n"
        "{\"training_seconds\": 11, \"evaluation_seconds\": 3}\n",
        encoding="utf-8",
    )
    _write_json(
        run_dir / "evaluation-fixed" / "metrics.json",
        {
            "ba": {
                "examples": 4,
                "auroc_500nm": 0.8,
                "average_precision_500nm": 0.7,
                "pearson_r": 0.6,
                "spearman_r": 0.5,
                "mse": 0.04,
            },
            "el": {"examples": 5, "auroc": 0.9, "average_precision": 0.85},
        },
    )

    summary = summarize_run(run_dir)

    assert summary is not None
    assert summary["best_epoch"] == 3
    assert summary["training_seconds"] == 21.0
    assert summary["evaluation_seconds"] == 5.0
    assert summary["parameters"]["trainable"] == 20
    assert summary["evaluations"]["fixed"]["ba_auroc"] == 0.8
    assert summary["evaluations"]["core_disjoint"] is None


def test_build_summary_skips_empty_directories(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    _write_json(tmp_path / "complete" / "best-metrics.json", {"epoch": 0, "best_metric": 0.5})

    summary = build_summary(tmp_path)

    assert [run["run"] for run in summary["runs"]] == ["complete"]
