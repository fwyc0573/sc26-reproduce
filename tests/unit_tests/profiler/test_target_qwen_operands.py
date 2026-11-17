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


def test_two_component_sum_uses_one_fixed_tree_for_both_components_and_steps(tmp_path):
    from dense_reduction_replay import DenseReductionReplay

    inputs = [torch.tensor([1e20, 2.71]), torch.tensor([-1e20, 1e20]),
        torch.tensor([3.14, -1e20]), torch.tensor([2.71, 3.14])]
    audits = {rank: {"steps": []} for rank in range(4)}
    expected = ((inputs[1] + inputs[3]) + inputs[0]) + inputs[2]
    directory = tmp_path / "samples/audit/reductions"
    for step in range(2):
        for rank, value in enumerate(inputs):
            capture = DenseReductionCapture(directory, rank, step)
            actual = value.clone()
            capture.all_reduce(actual, "SUM", list(range(4)), lambda: actual.copy_(expected))
            audits[rank]["steps"].append({"native_reduction_inputs": str(capture.finish())})
    qualification = qualify_reductions(audits, tmp_path, 8, None, [])
    assert qualification["passed"] and qualification["groups"][0]["shape"] == [2]
    for step in range(2):
        for rank, value in enumerate(inputs):
            actual = value.clone()
            replay = DenseReductionReplay(directory, rank, step, scalar_schedule=qualification)
            replay.all_reduce(actual, "SUM", list(range(4)))
            assert torch.equal(actual, expected)
            assert replay.finish()[0]["output_exact"]


@pytest.mark.parametrize('members,op,dtype', [
    (8, 'SUM', torch.int32),
    (8, 'MAX', torch.int32),
    (4, 'MAX', torch.int32),
    (4, 'MIN', torch.int32),
    (4, 'MAX', torch.float32),
])
def test_native_status_scalars_qualify_and_replay_for_every_rank(tmp_path, members, op, dtype):
    from dense_reduction_replay import DenseReductionReplay, REDUCTIONS

    values = [torch.tensor([rank % 3], dtype=dtype) for rank in range(members)]
    expected = values[0].clone()
    for value in values[1:]:
        expected = REDUCTIONS[op](expected, value)
    audits = {}
    for rank, value in enumerate(values):
        capture = DenseReductionCapture(tmp_path / 'samples/audit/reductions', rank, 0)
        observed = value.clone()
        capture.all_reduce(observed, op, list(range(members)), lambda: observed.copy_(expected))
        audits[rank] = {'steps': [{'native_reduction_inputs': str(capture.finish())}]}
    checks = []
    qualification = qualify_reductions(audits, tmp_path, 8, None, checks)
    assert qualification['passed']
    assert len(checks) == 1 and checks[0]['completed_outputs_exact']
    for rank, value in enumerate(values):
        replay = DenseReductionReplay(tmp_path / 'samples/audit/reductions', rank, 0)
        actual = value.clone()
        replay.all_reduce(actual, op, list(range(members)))
        assert torch.equal(actual, expected)
        assert replay.finish()[0]['output_exact']


def test_eight_member_fp32_sum_uses_one_qualified_tree_for_all_ranks(tmp_path):
    from dense_reduction_replay import DenseReductionReplay

    values = [torch.tensor([value], dtype=torch.float32) for value in
              [0.04836928844451904, 0.04852266237139702, 0.04944722354412079,
               0.04846405237913132, 0.01166552770882845, 0.011244608089327812,
               0.01309493463486433, 0.01332247443497181]]
    expected = (((((((values[0] + values[7]) + values[6]) + values[5]) + values[1]) + values[3]) + values[4]) + values[2])
    audits = {}
    for rank, value in enumerate(values):
        capture = DenseReductionCapture(tmp_path / 'samples/audit/reductions', rank, 0)
        actual = value.clone()
        capture.all_reduce(actual, 'SUM', list(range(8)), lambda: actual.copy_(expected))
        audits[rank] = {'steps': [{'native_reduction_inputs': str(capture.finish())}]}
    checks = []
    schedule = qualify_reductions(audits, tmp_path, 8, None, checks)
    assert schedule['passed'] and checks[0]['completed_outputs_exact']
    for rank, value in enumerate(values):
        replay = DenseReductionReplay(tmp_path / 'samples/audit/reductions', rank, 0, scalar_schedule=schedule)
        actual = value.clone()
        replay.all_reduce(actual, 'SUM', list(range(8)))
        assert torch.equal(actual, expected)
        assert replay.finish()[0]['output_exact']
