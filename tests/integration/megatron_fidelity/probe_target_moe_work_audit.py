"""Qualify target MoE observation hooks against actual native forward orchestration."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.target_source))
    import torch
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
    from audit_old_dense_work import observe_module_work, tensor_identity
    from compare_dense_work_audits import identity
    from target_moe_work_audit import observe_target_moe_work

    class CpuRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 32, bias=False)
            self.boundaries = []

        def forward(self, hidden, padding_mask=None, input_ids=None, packed_seq_params=None):
            scores, indices = topk_routing_with_score_function(self.linear(hidden).reshape(-1, 32), 4)
            scores.retain_grad()
            self.boundaries.append((scores, indices))
            return scores, indices

    class CpuExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8, bias=False)
            self.boundaries = []
            self.fail = False

        def forward(self, hidden, counts, scores):
            if self.fail:
                raise RuntimeError("injected expert failure")
            hidden.retain_grad()
            scale = (scores * torch.arange(32, dtype=scores.dtype)).sum(1, keepdim=True)
            output = self.linear(hidden) * scale
            output.retain_grad()
            self.boundaries.append((hidden, counts, output))
            return output, None

    class CpuMoELayer(MoELayer):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.config = TransformerConfig(num_layers=2, hidden_size=8, num_attention_heads=1,
                num_moe_experts=32, moe_router_topk=4)
            self.attn_tp_group = SimpleNamespace(size=lambda: 1)
            self.moe_layer_recompute = False
            self.fwd_execution_map = {"route": True, "expert_compute": True, "postprocess": True}
            self.local_expert_indices = list(range(16))
            self.router = CpuRouter()
            self.experts = CpuExperts()
            self.token_dispatcher = SimpleNamespace()
            self.outputs = []

        def select_token_dispatcher(self):
            pass

        def shared_experts_compute(self, hidden):
            return None

        def preprocess(self, hidden, scores, indices, padding_mask=None):
            return hidden.reshape(-1, 8), scores

        def dispatch(self, hidden, scores):
            return hidden, scores

        def routed_experts_compute(self, hidden, scores):
            counts = torch.zeros(16, dtype=torch.int64)
            counts[0] = hidden.size(0)
            return self.experts(hidden, counts, scores)

        def combine(self, output):
            return output

        def postprocess(self, output, shared):
            result = output.reshape(-1, 1, 8)
            result.retain_grad()
            self.outputs.append(result)
            return result

    class CpuModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([CpuMoELayer(), CpuMoELayer()])

        def forward(self, hidden):
            for layer in self.layers:
                hidden = layer(hidden)[0]
            return hidden

    torch.manual_seed(719)
    model = CpuModel()
    original = deepcopy(model)
    red_error = None
    try:
        observe_module_work([deepcopy(model)], lambda: {"forward_count": 1}, MoELayer, [])
    except AttributeError as error:
        red_error = str(error)
    assert red_error and "token_permutation" in red_error
    assert CpuMoELayer.forward is MoELayer.forward and CpuMoELayer.route is MoELayer.route
    inputs = [torch.randn(8, 1, 8, requires_grad=True) for _ in range(2)]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    reference = [original(value) for value in reference_inputs]
    sum(value.square().mean() for value in reference).backward()
    step = {"forward_count": 0}
    snapshots = []
    with observe_target_moe_work([model], lambda: step, snapshots):
        actual = []
        for value in inputs:
            step["forward_count"] += 1
            actual.append(model(value))
        sum(value.square().mean() for value in actual).backward()
    assert all(torch.equal(left, right) for left, right in zip(reference, actual, strict=True))
    assert all(torch.equal(left.grad, right.grad) for left, right in zip(reference_inputs, inputs, strict=True))
    assert all(torch.equal(left.grad, right.grad) for left, right in zip(original.parameters(), model.parameters(), strict=True))
    assert len(snapshots) == len(step["moe"]) == 4
    for record, snapshot in zip(step["moe"], snapshots, strict=True):
        layer = model.layers[int(record["layer"].split(".")[-1])]
        microbatch = record["microbatch"]
        scores, indices = layer.router.boundaries[microbatch]
        hidden, counts, expert_output = layer.experts.boundaries[microbatch]
        output = layer.outputs[microbatch]
        layer_index = int(record["layer"].split(".")[-1])
        layer_input = inputs[microbatch] if layer_index == 0 else model.layers[layer_index - 1].outputs[microbatch]
        expected = dict(input=layer_input, routing_scores=scores, routing_indices=indices, dispatched_input=hidden,
            tokens_per_expert=counts, expert_output=expert_output, output=output)
        for name, value in expected.items():
            assert torch.equal(snapshot[name], value.detach()), name
            if name != "tokens_per_expert":
                assert identity(record[name]) == identity(tensor_identity(value)), name
            if value.requires_grad:
                assert torch.equal(snapshot[name + "_gradient"], value.grad), name
        assert "input_gradient" in snapshot
    def hooks_removed():
        return all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
    assert hooks_removed()
    model.layers[0].experts.fail = True
    try:
        with observe_target_moe_work([model], lambda: {"forward_count": 1}, []):
            model(torch.randn(8, 1, 8, requires_grad=True))
    except RuntimeError as error:
        assert str(error) == "injected expert failure"
    else:
        raise AssertionError("Injected expert exception did not propagate")
    assert hooks_removed()
    import tempfile
    from target_work_audit import NativeWorkAudit
    from target_qwen_work_audit import NativeQwenWorkAudit, QWEN_AUDIT_CONFIGS, NATIVE_WORK_AUDITS
    expert_count, configuration = next(iter(QWEN_AUDIT_CONFIGS.items()))
    qualified = SimpleNamespace(**configuration["fields"], num_experts=expert_count,
        tensor_model_parallel_size=1, expert_model_parallel_size=2)
    audit_cases = []
    for tensor_parallel, expert_parallel in configuration["parallelism"]:
        qualified.tensor_model_parallel_size = tensor_parallel
        qualified.expert_model_parallel_size = expert_parallel
        NativeQwenWorkAudit(None, "unused").validate_configuration(qualified)
        try:
            NativeWorkAudit(None, "unused").validate_configuration(qualified)
        except ValueError:
            pass
        else:
            raise AssertionError("Dense admission accepted the Qwen topology")
        audit_cases.append([tensor_parallel, expert_parallel])
    invalid = SimpleNamespace(**vars(qualified))
    invalid.moe_router_topk += 1
    try:
        NativeQwenWorkAudit(None, "unused").validate_configuration(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported Qwen routing was admitted")
    assert NATIVE_WORK_AUDITS[None] is NativeWorkAudit and NATIVE_WORK_AUDITS[qualified.num_experts] is NativeQwenWorkAudit
    with tempfile.TemporaryDirectory(prefix="target-qwen-audit-", dir="/data/ycfeng/tmp") as scratch:
        audited_model = CpuModel()
        audited_model.load_state_dict(model.state_dict())
        audit = NativeQwenWorkAudit(None, scratch)
        audit.model = [audited_model]
        audit.rank = audit.ordinal = 0
        audit.current = {"forward_count": 0}
        with audit.observe_work():
            observed = []
            for value in inputs:
                audit.current["forward_count"] += 1
                observed.append(audited_model(value.detach().clone().requires_grad_()))
            sum(value.square().mean() for value in observed).backward()
        receipt = audit.current["native_moe_snapshot"]
        payload = torch.load(receipt["path"], map_location="cpu", weights_only=True)
        assert payload["rank"] == payload["step"] == 0
        assert len(payload["records"]) == receipt["record_count"] == receipt["backward_record_count"] == 4
        assert len(audit.current["moe"]) == 4
        for record, snapshot in zip(audit.current["moe"], payload["records"], strict=True):
            assert (record["layer"], record["microbatch"]) == (snapshot["layer"], snapshot["microbatch"])
            for name in ("input", "routing_scores", "routing_indices", "dispatched_input", "expert_output", "output"):
                assert identity(record[name]) == identity(tensor_identity(snapshot[name])), name
            assert all(name + "_gradient" in snapshot for name in
                ("input", "routing_scores", "dispatched_input", "expert_output", "output"))
        assert all(not module._forward_hooks and not module._forward_pre_hooks for module in audited_model.modules())
        audited_model.layers[0].experts.fail = True
        try:
            with audit.observe_work():
                audited_model(torch.randn(8, 1, 8, requires_grad=True))
        except RuntimeError as error:
            assert str(error) == "injected expert failure"
        else:
            raise AssertionError("Integrated audit suppressed the native expert error")
        assert all(not module._forward_hooks and not module._forward_pre_hooks for module in audited_model.modules())
    sources = [Path(__file__), Path(__file__).with_name("target_moe_work_audit.py"),
        Path(__file__).with_name("target_qwen_work_audit.py"),
        Path(__file__).with_name("target_work_audit.py"),
        options.target_source / "megatron/core/transformer/moe/moe_layer.py",
        options.target_source / "megatron/core/transformer/moe/moe_utils.py"]
    report = {"execution_completed": True, "passed": True, "python": sys.version, "torch": torch.__version__,
        "old_observer_error": red_error, "actual_native_forward_and_route": True,
        "integrated_qwen_audit_cases": audit_cases, "integrated_snapshot_records": 4,
        "dense_and_qwen_admission_preserved": True, "integrated_snapshot_and_exception_lifetime_exact": True,
        "layers": 2, "microbatches": 2, "snapshots": 4, "native_topk": 4, "experts": 32,
        "outputs_input_and_parameter_gradients_equal_to_unobserved": True,
        "boundary_values_and_gradients_exact": True, "success_and_exception_hooks_removed": True,
        "cpu_fixture": "CPU parameters/arithmetic, singleton group metadata and dispatcher phase methods; eight tokens/hidden8. Native MoELayer.forward/route and native top-k function unchanged.",
        "scope": "CPU observer/API qualification only. No actual CUDA dispatcher/TEGroupedMLP, aux-loss training, remote operands, strict fake state or timing acceptance.",
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}}
    with options.output.open("x") as output:
        json.dump(report, output, indent=2)
    print("TARGET_MOE_WORK_AUDIT_CPU_PASS", len(snapshots), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
