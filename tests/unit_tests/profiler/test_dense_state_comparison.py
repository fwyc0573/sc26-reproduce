"""Prevent successful exits and partial state from becoming numerical qualification."""

from copy import deepcopy
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from compare_dense_state import compare_state


def evidence():
    gradient = [{"name": "weight", "shape": [1], "dtype": "torch.float32", "sha256": "gradient"}]
    step = {"forward_count": 4, "backward_count": 4, "batches": [{"tokens": "actual"}],
            "pipeline": [{"input": "actual", "output": "actual"}],
            "pre_dp_grads": gradient, "post_dp_grads": gradient, "grads_before_optimizer": gradient,
            "optimizer_state": [{"exp_avg": "moment", "main_parameter": "main-weight"}],
            "model_weights_after_optimizer": [{"weight": "model-weight"}],
            "scheduler_before_step": {"num_steps": 0},
            "optimizer": {"update_successful": True, "grad_norm": 13.0, "grad_norm_finite": True,
                "num_zeros": None, "grad_scale_func_set": True, "loss_scale": 128.0,
                "unscale_calls_total": 1, "scaler_updates": [False]}}
    native = {"logical_rank": 0, "execution_completed": True, "steps": [step]}
    replay = {"completed": True, "steps": [{"step": 0,
        "collectives": [{"local_input_exact": True, "output_exact": True}]}]}
    return native, deepcopy(native), replay


def test_complete_exact_state_passes():
    native, fake, replay = evidence()
    assert compare_state(native, fake, replay)["exact"]


def test_moment_mismatch_fails_even_with_equal_final_gradients():
    native, fake, replay = evidence()
    fake["steps"][0]["optimizer_state"][0]["exp_avg"] = "different"
    result = compare_state(native, fake, replay)
    assert not result["exact"]
    assert result["steps"][0]["checks"]["grads_before_optimizer"]
    assert not result["steps"][0]["checks"]["optimizer_state"]


def test_missing_state_or_incomplete_replay_cannot_qualify():
    native, fake, replay = evidence()
    del fake["steps"][0]["model_weights_after_optimizer"]
    assert not compare_state(native, fake, replay)["exact"]
    native, fake, replay = evidence()
    replay["completed"] = False
    assert not compare_state(native, fake, replay)["exact"]
