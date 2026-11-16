"""Exercise exact target Qwen operand admission and fixed scalar arithmetic."""

from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from dense_reduction_replay import DenseReductionCapture
from qualify_target_qwen_operands import qualify_reductions


def capture_scalars(directory, change_order=False):
    values = [torch.tensor([1e20]), torch.tensor([-1e20]),
              torch.tensor([3.14]), torch.tensor([2.71])]
    audits = {rank: {"steps": []} for rank in range(4)}
    for step in range(2):
        result = ((values[0] + values[1]) + values[2]) + values[3]
        if change_order and step == 1:
            result = ((values[0] + values[2]) + values[1]) + values[3]
        for rank, value in enumerate(values):
            capture = DenseReductionCapture(directory / "samples/audit/reductions", rank, step)
            # A rank-local call must not shift matching calls in the shared group.
            if rank == 3:
                capture.all_reduce(torch.tensor([rank], dtype=torch.int32), "SUM", [rank], lambda: None)
            observed = value.clone()
            capture.all_reduce(observed, "SUM", list(range(4)), lambda: observed.copy_(result))
            audits[rank]["steps"].append({"native_reduction_inputs": str(capture.finish())})
    return audits


def test_same_group_calls_match_despite_different_rank_ordinals(tmp_path):
    audits = capture_scalars(tmp_path)
    checks = []
    scalar = qualify_reductions(audits, tmp_path, 8, None, checks)
    assert scalar["passed"]
    assert scalar["groups"][0]["steps"] == [0, 1]
    shared = [item for item in checks if len(item["members"]) == 4]
    assert len(shared) == 2
    assert all(item["completed_outputs_exact"] for item in checks)
    assert all(item["peer_ordinals"] == [0, 0, 0, 1] for item in shared)


def test_changed_original_operand_is_refused(tmp_path):
    audits = capture_scalars(tmp_path)
    path = tmp_path / "samples/audit/reductions/rank1/step0/collective0.pt"
    payload = torch.load(path, weights_only=True)
    payload["input"] = payload["input"] / 2
    with path.open("wb") as output:
        torch.save(payload, output)
    with pytest.raises(ValueError, match="original reduction input changed"):
        qualify_reductions(audits, tmp_path, 8, None, [])


def test_individual_scalar_matches_cannot_replace_one_fixed_tree(tmp_path):
    audits = capture_scalars(tmp_path, change_order=True)
    checks = []
    with pytest.raises(ValueError, match="No single FP32 scalar addition tree"):
        qualify_reductions(audits, tmp_path, 8, None, checks)
    assert all(item["completed_outputs_exact"] for item in checks)
