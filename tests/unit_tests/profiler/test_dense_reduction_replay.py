"""Exercise strict local-plus-remote replay and rejection before tensor mutation."""

from pathlib import Path
import sys

import json
import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from dense_reduction_replay import DenseReductionCapture, DenseReductionReplay


def native_capture(directory, op="SUM"):
    inputs = [torch.tensor([3.0, -4.0]), torch.tensor([12.0, 5.0])]
    expected = {"SUM": torch.add, "MAX": torch.maximum, "MIN": torch.minimum}[op](*inputs)
    for rank, value in enumerate(inputs):
        capture = DenseReductionCapture(directory, rank, 0)
        observed = value.clone()
        capture.all_reduce(observed, op, [0, 1], lambda: observed.copy_(expected))
        capture.finish()
    return inputs, expected


@pytest.mark.parametrize("op", ["SUM", "MAX", "MIN"])
def test_replay_combines_exact_local_work_with_actual_remote_operand(tmp_path, op):
    inputs, expected = native_capture(tmp_path, op)
    for rank, value in enumerate(inputs):
        replay = DenseReductionReplay(tmp_path, rank, 0)
        replay.all_reduce(value, op, [0, 1])
        assert torch.equal(value, expected)
        assert replay.finish() == [{"ordinal": 0, "op": op, "members": [0, 1],
                                   "local_input_exact": True, "output_exact": True}]


def test_local_mismatch_refuses_replay_before_mutating_the_gradient(tmp_path):
    inputs, _ = native_capture(tmp_path)
    local = inputs[0] + 1
    before = local.clone()
    with pytest.raises(ValueError, match="local collective input differs"):
        DenseReductionReplay(tmp_path, 0, 0).all_reduce(local, "SUM", [0, 1])
    assert torch.equal(local, before)


def test_wrong_collective_or_missing_consumption_is_rejected(tmp_path):
    inputs, _ = native_capture(tmp_path)
    replay = DenseReductionReplay(tmp_path, 0, 0)
    with pytest.raises(ValueError, match="group/order/op"):
        replay.all_reduce(inputs[0], "MAX", [0, 1])
    with pytest.raises(ValueError, match="every native collective"):
        replay.finish()


def test_capture_preserves_existing_evidence(tmp_path):
    inputs, _ = native_capture(tmp_path)
    with pytest.raises(FileExistsError):
        DenseReductionCapture(tmp_path, 0, 0).all_reduce(inputs[0], "SUM", [0, 1], lambda: None)


def test_wrong_remote_operand_fails_native_output_comparison(tmp_path):
    inputs, _ = native_capture(tmp_path)
    report = tmp_path / "rank1/step0/collective0.pt"
    remote = torch.load(report, weights_only=True)
    remote["input"] = remote["input"] + 1
    torch.save(remote, report)
    with pytest.raises(ValueError, match="differs from native"):
        DenseReductionReplay(tmp_path, 0, 0).all_reduce(inputs[0], "SUM", [0, 1])


def test_overlap_replay_binds_native_bucket_identity_and_requires_every_bucket(tmp_path):
    layout = [
        {"buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
         "param_dtype": "torch.float32", "grad_dtype": "torch.float32", "bucket_id": bucket,
         "bucket_offset": bucket * 2, "bucket_numel": 2, "bucket_numel_unpadded": 2,
         "param_count": 1, "parameters": [f"weight{bucket}"], "group_ranks": [0, 1]}
        for bucket in range(2)
    ]
    values = [(torch.tensor([1.0 + bucket, 2.0]), torch.tensor([10.0, 20.0]))
              for bucket in range(2)]
    for rank in range(2):
        capture = DenseReductionCapture(tmp_path, rank, 0)
        for bucket, pair in enumerate(values):
            value = pair[rank].clone()
            peer = pair[1 - rank]
            capture.ddp_bucket_by_tensor = {id(value): layout[bucket]}
            reduced = pair[0] + pair[1]
            capture.all_reduce(value, "SUM", [0, 1], lambda value=value, reduced=reduced:
                value.copy_(reduced))
        capture.finish()

    local = values[0][0].clone()
    replay = DenseReductionReplay(tmp_path, 0, 0, bucket_layout=layout,
        bucket_by_tensor={id(local): layout[0]})
    replay.all_reduce(local, "SUM", [0, 1])
    with pytest.raises(ValueError, match="Fake did not consume every native collective"):
        replay.finish()

    first, second = values[0][0].clone(), values[1][0].clone()
    complete = DenseReductionReplay(tmp_path, 0, 0, bucket_layout=layout,
        bucket_by_tensor={id(first): layout[0]})
    # The second collective has identical numeric shape, so only the explicit
    # bucket mapping can distinguish it from bucket zero.
    complete.all_reduce(first, "SUM", [0, 1])
    complete.bucket_by_tensor = {id(second): layout[1]}
    complete.all_reduce(second, "SUM", [0, 1])
    assert [row["ddp_bucket_metadata"] for row in complete.finish()] == layout


def test_overlap_replay_refuses_bucket_order_or_participant_mismatch(tmp_path):
    layout = {"buffer_kind": "dense", "buffer_index": 0, "chunk_index": 0,
        "param_dtype": "torch.float32", "grad_dtype": "torch.float32", "bucket_id": 0,
        "bucket_offset": 0, "bucket_numel": 2, "bucket_numel_unpadded": 2,
        "param_count": 1, "parameters": ["weight"], "group_ranks": [0, 1]}
    inputs = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    for rank, value in enumerate(inputs):
        capture = DenseReductionCapture(tmp_path, rank, 0)
        observed = value.clone()
        capture.ddp_bucket_by_tensor = {id(observed): layout}
        reduced = inputs[0] + inputs[1]
        capture.all_reduce(observed, "SUM", [0, 1], lambda: observed.copy_(reduced))
        capture.finish()

    local = inputs[0].clone()
    wrong = dict(layout, bucket_id=1)
    replay = DenseReductionReplay(tmp_path, 0, 0, bucket_layout=[layout],
        bucket_by_tensor={id(local): wrong})
    with pytest.raises(ValueError, match="absent from the native published layout"):
        replay.all_reduce(local, "SUM", [0, 1])

    local = inputs[0].clone()
    replay = DenseReductionReplay(tmp_path, 0, 0, bucket_layout=[layout],
        bucket_by_tensor={id(local): layout})
    with pytest.raises(ValueError, match="group/order/op"):
        replay.all_reduce(local, "SUM", [0, 2])


@pytest.mark.parametrize("group_name,scalar,captured", [("dp", False, True),
    ("dp_cp", False, True), ("expert_dp", False, True), ("embedding", False, True), ("model", True, True),
    ("dp", True, False), ("model", False, False)])
def test_native_hook_selects_gradient_and_optimizer_boundaries(group_name, scalar, captured):
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    path = ROOT / "tests/integration/megatron_fidelity/capture_old_dense_reduction_inputs.py"
    tree = ast.parse(path.read_text())
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "all_reduce")
    function.decorator_list = []
    groups = {name: object() for name in ("dp", "dp_cp", "expert_dp", "embedding", "model")}
    observed = Mock()
    original = Mock(return_value="original-result")
    namespace = {"active": observed, "original_reduce": original,
        "torch": SimpleNamespace(distributed=SimpleNamespace(ReduceOp=SimpleNamespace(SUM="SUM"),
            get_process_group_ranks=lambda group: [0, 1])),
        "parallel_state": SimpleNamespace(get_model_parallel_group=lambda: groups["model"],
            get_embedding_group=lambda: groups["embedding"],
            get_data_modulo_expert_parallel_group=lambda: groups["expert_dp"],
            get_data_parallel_group=lambda with_context_parallel=False:
                groups["dp_cp"] if with_context_parallel else groups["dp"])}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 str(path), "exec"), namespace)
    tensor = torch.ones(1 if scalar else 2)
    namespace["all_reduce"](tensor, group=groups[group_name])
    assert observed.all_reduce.call_count == int(captured)
    assert original.call_count == int(not captured)


def test_four_member_capture_keeps_local_operand_and_real_collective_result(tmp_path):
    from audit_old_dense_work import tensor_identity

    original = torch.tensor([1.0, 2.0, 3.0])
    tensor = original.clone()
    reduced = torch.tensor([10.0, 20.0, 30.0])
    capture = DenseReductionCapture(tmp_path, 2, 0)

    def execute():
        tensor.copy_(reduced)
        return "actual-collective-result"

    assert capture.all_reduce(tensor, "SUM", [0, 1, 2, 3], execute) == "actual-collective-result"
    manifest = json.loads(capture.finish().read_text())
    record = manifest["records"][0]
    payload = torch.load(record["path"], weights_only=True)
    assert torch.equal(payload["input"], original)
    assert torch.equal(tensor, reduced)
    assert record["members"] == [0, 1, 2, 3]
    assert record["output_identity"] == tensor_identity(reduced)


@pytest.mark.parametrize("members", [[0, 1], [0, 1, 2, 3]])
def test_output_capture_preserves_native_inputs_and_actual_reduced_tensor(tmp_path, members):
    from audit_old_dense_work import tensor_identity

    before = torch.tensor([1.0, -2.0, 3.0])
    reduced = torch.tensor([10.0, 20.0, 30.0])
    tensor = before.clone()
    capture = DenseReductionCapture(tmp_path / "inputs", 0, 0,
                                    output_directory=tmp_path / "outputs")

    def execute():
        tensor.copy_(reduced)
        return "native-result"

    assert capture.all_reduce(tensor, "SUM", members, execute) == "native-result"
    record = json.loads(capture.finish().read_text())["records"][0]
    original = torch.load(record["path"], weights_only=True)
    output = torch.load(record["output_path"], weights_only=True)
    assert torch.equal(original["input"], before)
    assert torch.equal(output["output"], reduced)
    assert torch.equal(tensor, reduced)
    assert record["output_identity"] == tensor_identity(output["output"])
    for key in ("rank", "step", "ordinal", "op", "members"):
        assert original[key] == output[key] == record[key]
    assert record["output_bytes"] == Path(record["output_path"]).stat().st_size


def four_member_ring_capture(directory):
    values = [1e20, -1e20, 3.0, 4.0]
    inputs = [torch.full((33,), value, dtype=torch.float32) for value in values]
    expected = torch.tensor(([0.0] * 8 + [4.0] * 4 + [7.0] * 4) * 2 + [0.0])
    members = [4, 5, 6, 7]
    for rank, value in zip(members, inputs):
        capture = DenseReductionCapture(directory, rank, 0)
        tensor = value.clone()
        capture.all_reduce(tensor, "SUM", members, lambda: tensor.copy_(expected))
        capture.finish()
    schedule = {"native_input_directory": str(directory),
        "parameters": {"protocol": "SIMPLE", "channels": 2, "chunk_elements": 4,
                       "minimum_chunk_elements": 1},
        "groups": [{"members": members, "cycle": [0, 1, 3, 2]}]}
    return inputs, expected, schedule


def test_fixed_ring_replays_nonassociative_chunks_and_tail_for_every_member(tmp_path):
    inputs, expected, schedule = four_member_ring_capture(tmp_path)
    for rank, value in zip([4, 5, 6, 7], inputs):
        replay = DenseReductionReplay(tmp_path, rank, 0, ring_schedule=schedule)
        replay.all_reduce(value, "SUM", [4, 5, 6, 7])
        assert torch.equal(value, expected)
        assert replay.finish()[0]["output_exact"]


def test_ring_schedule_does_not_consume_native_outputs_or_candidate_masks(tmp_path):
    inputs, expected, schedule = four_member_ring_capture(tmp_path)
    schedule.update(output_path="missing-output.pt", candidate_masks="missing-mask.npy")
    replay = DenseReductionReplay(tmp_path, 4, 0, ring_schedule=schedule)
    replay.all_reduce(inputs[0], "SUM", [4, 5, 6, 7])
    assert torch.equal(inputs[0], expected)


def test_wrong_fixed_ring_fails_strict_native_output_identity(tmp_path):
    inputs, _, schedule = four_member_ring_capture(tmp_path)
    schedule["groups"][0]["cycle"] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="differs from native"):
        DenseReductionReplay(tmp_path, 4, 0, ring_schedule=schedule).all_reduce(inputs[0], "SUM", [4, 5, 6, 7])


def test_four_member_replay_without_schedule_refuses_before_mutation(tmp_path):
    inputs, _, _ = four_member_ring_capture(tmp_path)
    before = inputs[0].clone()
    with pytest.raises(ValueError, match="explicit qualified ring schedule"):
        DenseReductionReplay(tmp_path, 4, 0).all_reduce(inputs[0], "SUM", [4, 5, 6, 7])
    assert torch.equal(inputs[0], before)


@pytest.mark.parametrize("op", ["MAX", "SUM"])
def test_singleton_loss_replay_preserves_original_values(tmp_path, op):
    original = torch.tensor([3.0, -0.0, 0.0])
    capture = DenseReductionCapture(tmp_path, 2, 0)
    capture.all_reduce(original, op, [2], lambda: None)
    capture.finish()
    replay = DenseReductionReplay(tmp_path, 2, 0)
    value = original.clone()
    replay.all_reduce(value, op, [2])
    assert torch.equal(value, original)
    assert replay.finish()[0]["output_exact"]


def test_int32_world_scalar_sum_needs_no_floating_schedule(tmp_path):
    members = [0, 1, 2, 3]
    values = [torch.tensor([rank % 2], dtype=torch.int32) for rank in members]
    expected = torch.tensor([2], dtype=torch.int32)
    for rank, value in zip(members, values, strict=True):
        capture = DenseReductionCapture(tmp_path, rank, 0)
        observed = value.clone()
        capture.all_reduce(observed, "SUM", members, lambda: observed.copy_(expected))
        capture.finish()
    for rank, value in zip(members, values, strict=True):
        replay = DenseReductionReplay(tmp_path, rank, 0)
        replay.all_reduce(value, "SUM", members)
        assert torch.equal(value, expected)
        assert replay.finish()[0]["output_exact"]


def test_peer_order_is_local_to_members_after_singleton_loss_calls(tmp_path):
    captures = {rank: DenseReductionCapture(tmp_path, rank, 0) for rank in (0, 2)}
    loss = torch.tensor([3.0])
    for op in ("MAX", "SUM"):
        captures[2].all_reduce(loss, op, [2], lambda: None)
    inputs = {}
    expected = {}
    for op in ("SUM", "MIN"):
        inputs[op] = {rank: torch.tensor([rank + 1.0, -float(rank)]) for rank in (0, 2)}
        expected[op] = {"SUM": torch.add, "MIN": torch.minimum}[op](inputs[op][0], inputs[op][2])
        for rank in (0, 2):
            observed = inputs[op][rank].clone()
            captures[rank].all_reduce(observed, op, [0, 2], lambda: observed.copy_(expected[op]))
    for capture in captures.values():
        capture.finish()
    for rank in (0, 2):
        replay = DenseReductionReplay(tmp_path, rank, 0)
        if rank == 2:
            for op in ("MAX", "SUM"):
                replay.all_reduce(loss.clone(), op, [2])
        for op in ("SUM", "MIN"):
            value = inputs[op][rank].clone()
            replay.all_reduce(value, op, [0, 2])
            assert torch.equal(value, expected[op])
        assert all(row["output_exact"] for row in replay.finish())


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-16'])
def test_strict_manifest_keeps_text_decoding(tmp_path, encoding):
    from hashlib import sha256
    from dense_reduction_replay import MemoryReductionReplay
    native_capture(tmp_path)
    path = tmp_path/'rank0/step0/collectives.json'
    path.write_bytes(path.read_text().encode(encoding))
    for make in (lambda: DenseReductionReplay(tmp_path, 0, 0),
                 lambda: MemoryReductionReplay(tmp_path, 0, 0, manifest_hashes={str(path): sha256(path.read_bytes()).hexdigest()}, pilot=None)):
        if encoding == 'utf-16':
            with pytest.raises(UnicodeDecodeError):
                make()
        else:
            assert len(make().records) == 1
