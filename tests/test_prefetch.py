import torch
from safetensors.torch import save_file

from mhc2_plm.prefetch import count_safetensors_parameters


def test_count_safetensors_parameters_across_shards(tmp_path) -> None:
    save_file({"first": torch.zeros(2, 3)}, tmp_path / "model-00001-of-00002.safetensors")
    save_file(
        {"second": torch.zeros(5), "lm_head.weight": torch.zeros(7, 11)},
        tmp_path / "model-00002-of-00002.safetensors",
    )

    assert count_safetensors_parameters(tmp_path) == 11
