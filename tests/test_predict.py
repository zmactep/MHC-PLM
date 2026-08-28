import csv
import dataclasses
import io

import pytest
import torch
from safetensors.torch import save_file

from mhc2_plm.config import ModelConfig
from mhc2_plm.data import Example
from mhc2_plm.dataset import SmallProteinTokenizer
from mhc2_plm.model import CoreInteractionModel
from mhc2_plm.predict import (
    PredictionInput,
    load_inputs,
    predict_examples,
    select_members,
    sha256,
    write_predictions,
)


def test_load_inputs_parses_multi_allelic_rows_and_unknown_context(tmp_path) -> None:
    source = tmp_path / "input.tsv"
    source.write_text(
        "id\ttask\tpeptide\talleles\tmhc_sequences\tcontext\n"
        "x1\tba\tAAAFGHIJKLM\tA;B\tACDEFGHIK;LMNPQRSTV\t\n",
        encoding="utf-8",
    )

    values = load_inputs(source)

    assert values[0].identifier == "x1"
    assert values[0].example.allele_names == ("A", "B")
    assert values[0].example.context == "XXXXXXXXXXXX"


def test_load_inputs_rejects_mismatched_allele_and_sequence_counts(tmp_path) -> None:
    source = tmp_path / "input.tsv"
    source.write_text(
        "task\tpeptide\talleles\tmhc_sequences\n"
        "ba\tAAAFGHIJKLM\tA;B\tACDEFGHIK\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="different counts"):
        load_inputs(source)


def test_small_model_release_predicts_and_writes_member_scores(tmp_path) -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        backbone="small",
        d_model=32,
        encoder_layers=1,
        encoder_heads=4,
        interaction_dim=16,
        interaction_heads=4,
        interaction_layers=1,
        core_length=9,
        dropout=0.0,
    )
    tokenizer = SmallProteinTokenizer()
    model = CoreInteractionModel(config, vocab_size=tokenizer.vocab_size)
    weights = tmp_path / "member.safetensors"
    save_file(
        {name: value.detach().contiguous() for name, value in model.state_dict().items()},
        weights,
    )
    model_values = dataclasses.asdict(config)
    model_values.pop("cache_dir")
    manifest = {
        "schema_version": 1,
        "default_members": ["tiny"],
        "inference_seed": 2026,
        "input_limits": {
            "max_peptide_length": 64,
            "max_context_length": 16,
            "max_mhc_length": 64,
            "max_alleles": 14,
        },
        "members": [
            {
                "name": "tiny",
                "weight_path": weights.name,
                "weight_sha256": sha256(weights),
                "weight_partial": False,
                "model": model_values,
            }
        ],
    }
    inputs = [
        PredictionInput(
            identifier="ba1",
            example=Example("ba", "AAAFGHIJKLM", 0.0, "XXXXXXXXXXXX", ("A",), ("ACDEFGHIK",)),
        ),
        PredictionInput(
            identifier="el1",
            example=Example("el", "LMNPQRSTVWY", 0.0, "AAABBBCCCDDD", ("B",), ("LMNPQRSTV",)),
        ),
    ]

    ensemble, scores = predict_examples(
        inputs,
        manifest=manifest,
        model_root=tmp_path,
        members=select_members(manifest, None),
        cache_dir=tmp_path / "cache",
        device=torch.device("cpu"),
        precision="fp32",
        batch_size=2,
    )

    assert ensemble == scores["tiny"]
    assert all(0.0 < value < 1.0 for value in ensemble)
    output = io.StringIO()
    write_predictions(output, inputs, ensemble, scores)
    rows = list(csv.DictReader(io.StringIO(output.getvalue()), delimiter="\t"))
    assert rows[0]["predicted_affinity_nm"]
    assert rows[1]["predicted_affinity_nm"] == ""
    assert rows[0]["score_tiny"] == rows[0]["score"]
