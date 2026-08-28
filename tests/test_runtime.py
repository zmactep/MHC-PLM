import torch

from mhc2_plm.runtime import capture_rng_state, restore_rng_state


def test_restore_rng_accepts_state_mapped_to_mps() -> None:
    state = capture_rng_state()
    if torch.backends.mps.is_available():
        state["torch_cpu"] = state["torch_cpu"].to("mps")

    restore_rng_state(state)

    assert torch.get_rng_state().device.type == "cpu"
