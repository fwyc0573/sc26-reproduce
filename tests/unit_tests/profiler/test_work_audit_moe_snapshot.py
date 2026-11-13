"""Native MoE observations retain the values needed to diagnose remote inputs."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


PATH = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity/audit_old_dense_work.py"
SPEC = importlib.util.spec_from_file_location("moe_work_audit", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Dispatcher:
    def token_permutation(self, hidden_states, scores, indices):
        return hidden_states.flatten(0, 1).flip(0), torch.tensor([1, 1])

    def token_unpermutation(self, hidden_states, bias=None):
        return hidden_states.flip(0).unsqueeze(1), bias


class MoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(pre_fixed_routing_results={0: {}})
        self.local_expert_indices = [0, 1]
        self.token_dispatcher = Dispatcher()
        self.indices = torch.tensor([[1], [0]])
        self.scores = torch.tensor([[0.25], [0.75]], dtype=torch.bfloat16)

    def forward(self, hidden_states):
        dispatched, counts = self.token_dispatcher.token_permutation(
            hidden_states, self.scores, self.indices)
        return self.token_dispatcher.token_unpermutation(dispatched * 3)


def test_native_snapshot_matches_all_observed_moe_boundaries_and_survives_mutation(tmp_path):
    model = MoE()
    step = {"forward_count": 1}
    tensors = []
    MODULE.observe_module_work([model], lambda: step, MoE, tensors)
    inputs = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.bfloat16)
    expected_input = inputs.clone()
    expected_indices = model.indices.clone()
    expected_scores = model.scores.clone()
    model(inputs)
    step["forward_count"] = 2
    model(inputs + 5)
    identities = step["moe"]
    assert len(identities) == len(tensors) == 2
    assert [record["microbatch"] for record in tensors] == [0, 1]
    for record, observed in zip(tensors, identities):
        for key in ("input", "routing_indices", "routing_scores", "dispatched_input", "expert_output", "output"):
            assert MODULE.tensor_identity(record[key]) == observed[key]
        assert record["tokens_per_expert"].tolist() == observed["tokens_per_expert"]
        assert record["layer"] == observed["layer"]
    assert torch.equal(tensors[0]["input"], expected_input)
    assert torch.equal(tensors[0]["dispatched_input"], expected_input.flatten(0, 1).flip(0))
    assert torch.equal(tensors[0]["expert_output"], expected_input.flatten(0, 1).flip(0) * 3)
    assert torch.equal(tensors[0]["output"], expected_input * 3)
    inputs.zero_()
    model.indices.zero_()
    model.scores.zero_()
    assert torch.equal(tensors[0]["input"], expected_input)
    assert torch.equal(tensors[0]["routing_indices"], expected_indices)
    assert torch.equal(tensors[0]["routing_scores"], expected_scores)
    destination = tmp_path / "rank3" / "step9.pt"
    receipt = MODULE.save_moe_snapshot(tensors, destination, rank=3, step=9)
    loaded = torch.load(destination, weights_only=True)
    assert loaded["rank"] == receipt["rank"] == 3
    assert loaded["step"] == receipt["step"] == 9
    assert receipt["record_count"] == len(loaded["records"]) == 2
    assert receipt["bytes"] == destination.stat().st_size > 0
    assert torch.equal(loaded["records"][0]["input"], expected_input)
    assert loaded["records"][0]["input"].dtype == torch.bfloat16


def test_hash_only_observation_does_not_require_moe_tensor_capture():
    model = MoE()
    step = {"forward_count": 1}
    MODULE.observe_module_work([model], lambda: step, MoE)
    inputs = torch.ones((2, 1, 2), dtype=torch.bfloat16)
    output, _ = model(inputs)
    assert torch.equal(output, inputs * 3)
    assert len(step["moe"]) == 1
    assert step["moe"][0]["output"] == MODULE.tensor_identity(output)


def test_native_snapshot_keeps_backward_values_with_the_matching_microbatch(tmp_path):
    model = MoE()
    step = {"forward_count": 1}
    records = []
    MODULE.observe_module_work([model], lambda: step, MoE, records)
    first = torch.ones((2, 1, 2), dtype=torch.bfloat16, requires_grad=True)
    second = torch.full((2, 1, 2), 7, dtype=torch.bfloat16, requires_grad=True)
    first_output, _ = model(first)
    step["forward_count"] = 2
    second_output, _ = model(second)
    first_gradient = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.bfloat16)
    second_gradient = first_gradient + 5
    second_output.backward(second_gradient)
    first_output.backward(first_gradient)
    for record, gradient, inputs in zip(records, (first_gradient, second_gradient), (first, second)):
        assert torch.equal(inputs.grad, gradient * 3)
        assert torch.equal(record["input_gradient"], gradient * 3)
        assert torch.equal(record["dispatched_input_gradient"], gradient.flatten(0, 1).flip(0) * 3)
        assert torch.equal(record["expert_output_gradient"], gradient.flatten(0, 1).flip(0))
        assert torch.equal(record["output_gradient"], gradient)
    first_gradient.zero_()
    second_gradient.zero_()
    assert records[0]["output_gradient"].sum() > 0
    receipt = MODULE.save_moe_snapshot(records, tmp_path / "step.pt", rank=0, step=0)
    assert receipt["backward_record_count"] == receipt["record_count"] == 2
    loaded = torch.load(receipt["path"], weights_only=True)
    assert torch.equal(loaded["records"][0]["input_gradient"], first.grad)


def test_hash_only_observation_preserves_backward_without_tensor_hooks():
    model = MoE()
    step = {"forward_count": 1}
    MODULE.observe_module_work([model], lambda: step, MoE)
    inputs = torch.ones((2, 1, 2), dtype=torch.bfloat16, requires_grad=True)
    output, _ = model(inputs)
    output.sum().backward()
    assert torch.equal(inputs.grad, torch.full_like(inputs, 3))
    assert not any(key.endswith("_gradient") for key in step["moe"][0])
