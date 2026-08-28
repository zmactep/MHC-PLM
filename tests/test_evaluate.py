import pytest

from mhc2_plm.evaluate import build_parser


def test_evaluation_scopes_are_mutually_exclusive() -> None:
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--config",
                "config.toml",
                "--checkpoint",
                "best.pt",
                "--full-fold",
                "--eval-root",
                "core-disjoint",
            ]
        )
