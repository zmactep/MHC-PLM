from mhc2_plm.ensemble import PredictionRow, compare_predictions


def _rows(scores: tuple[float, float, float, float]) -> list[PredictionRow]:
    return [
        PredictionRow("ba", "PEPTIDEA", "DRB1*01:01", 0.1, scores[0]),
        PredictionRow("ba", "PEPTIDEB", "DRB1*01:01", 0.9, scores[1]),
        PredictionRow("el", "PEPTIDEC", "DRB1*01:01", 0.0, scores[2]),
        PredictionRow("el", "PEPTIDED", "DRB1*01:01", 1.0, scores[3]),
    ]


def test_compare_predictions_scores_all_subsets_and_selects_best() -> None:
    comparisons, best_labels, best_scores = compare_predictions(
        {
            "good": _rows((0.1, 0.9, 0.1, 0.9)),
            "bad": _rows((0.9, 0.1, 0.9, 0.1)),
        }
    )

    assert set(comparisons) == {"good", "bad", "good+bad"}
    assert best_labels == ("good",)
    assert best_scores.tolist() == [0.1, 0.9, 0.1, 0.9]
