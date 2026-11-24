"""Exercise exact target Qwen operand admission and fixed scalar arithmetic."""

from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))
from dense_reduction_replay import DenseReductionCapture
from qualify_target_qwen_operands import qualify_reductions
from target_timing_cases import get_case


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


def test_qwen_overlap_qualification_binds_native_bucket_layout_and_scalar_schedule(tmp_path):
    from probe_target_qwen_overlap_replay import overlap_fixture

    case = get_case("expert_replicas_overlap")
    business, audits, ring, _ = overlap_fixture(tmp_path, case)
    checks = []
    report = qualify_reductions(audits, tmp_path, 8, ring, checks,
        overlap_case=case, native_business=business)
    assert report["passed"] and report["execution_completed"]
    assert len(report["groups"]) == 5
    assert len(checks) == 24 and all(row["completed_outputs_exact"] for row in checks)
    assert sum("ring_parameters" in row for row in checks) == 6
    assert {tuple(row["members"]) for row in checks if row["ddp_bucket_metadata"]} == {
        (0, 1, 2, 3), (0, 2), (1, 3), (4, 5, 6, 7), (4, 6), (5, 7)}
    assert [len(row["bucket_layout"]) for row in business["ranks"]] == [3] * 4 + [2] * 4


def test_operand_replay_preserves_source_bucket_identity_before_original_send(tmp_path, monkeypatch):
    from target_qwen_fake_work import OperandReplay
    from probe_target_qwen_overlap_replay import overlap_fixture

    case = get_case("expert_replicas_overlap")
    business, _, ring, calls = overlap_fixture(tmp_path, case)
    qualification = {"ring_schedule": ring, "scalar_schedule": {}}
    rank, step = 0, 0
    value, expected, members, metadata = calls[rank, step][0]
    tensor = value.clone()
    replay = OperandReplay(tmp_path, rank, step, case=case, native=tmp_path,
        qualification=qualification, business=business)
    replay.ddp_bucket_by_tensor = {id(tensor): metadata}
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "fake")
    sends = []

    def original():
        sends.append(tensor.clone())
        tensor.fill_(-123)
        return "original-send"

    assert replay.all_reduce(tensor, "SUM", members, original) == "original-send"
    assert len(sends) == 1 and torch.equal(sends[0], value)
    assert torch.equal(tensor, expected)
    assert replay.replay.results[0]["ddp_bucket_metadata"] == metadata


def test_qwen_scalar_shapes_survive_qualification_into_replay(tmp_path):
    from dense_reduction_replay import DenseReductionReplay
    from probe_target_qwen_overlap_replay import overlap_fixture

    case = get_case("expert_replicas_overlap")
    business, audits, ring, calls = overlap_fixture(tmp_path, case)
    checks = []
    scalar = qualify_reductions(audits, tmp_path, 8, ring, checks,
        overlap_case=case, native_business=business)
    assert {(tuple(row["members"]), tuple(row["shape"])) for row in scalar["groups"]} == {
        (tuple(range(start, start + 4)), (shape,)) for start in (0, 4) for shape in (1, 2)
    } | {(tuple(range(8)), (1,))}
    assert all(row["steps"] == [0, 1] for row in scalar["groups"])
    assert any("ring_parameters" in row for row in checks)
    for (rank, step), records in calls.items():
        replay = DenseReductionReplay(tmp_path / "samples/audit/reductions", rank, step,
            ring_schedule=ring, scalar_schedule=scalar, bucket_layout=case.bucket_layout(rank, business))
        for value, expected, members, metadata in records:
            tensor = value.clone()
            replay.all_reduce(tensor, "SUM", members, bucket_metadata=metadata)
            assert torch.equal(tensor, expected)
        assert all(row["output_exact"] for row in replay.finish())


@pytest.mark.parametrize("field,value", [("ddp_bucket", True), ("ddp_bucket", False),
    ("ddp_bucket_metadata", {"bucket_id": 0}), ("ddp_bucket_metadata", None)])
def test_non_overlap_qualification_refuses_bucket_operands(tmp_path, field, value):
    audits = capture_scalars(tmp_path)
    manifest_path = Path(audits[0]["steps"][0]["native_reduction_inputs"])
    import json
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0][field] = value
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="require an overlap qualification case"):
        qualify_reductions(audits, tmp_path, 8, None, [])


def test_measured_qwen_overlap_probe_covers_strict_and_timed_all_ranks(tmp_path):
    from probe_target_qwen_overlap_replay import probe

    report = probe(tmp_path, get_case("expert_replicas_overlap"))
    assert report["passed"] and report["execution_completed"]
    assert len(report["cases"]) == 32
    assert {(row["mode"], row["rank"], row["step"]) for row in report["cases"]} == {
        (mode, rank, step) for mode in ("operand", "timed") for rank in range(8) for step in range(2)}
    assert all(row["passed"] for row in report["cases"])


@pytest.mark.parametrize("failure", ["missing_binding", "wrong_bucket", "wrong_members", "omitted_bucket", "wrong_input"])
def test_timed_qwen_overlap_bucket_binding_refuses_mismatch(tmp_path, failure):
    from probe_target_qwen_overlap_replay import overlap_fixture
    from target_qwen_parallel_replay import _TimedReductionReplay

    case = get_case("expert_replicas_overlap")
    business, audits, ring, calls = overlap_fixture(tmp_path, case)
    scalar = qualify_reductions(audits, tmp_path, 8, ring, [], overlap_case=case, native_business=business)
    value, _, members, metadata = calls[0, 0][0]
    tensor = value.clone()
    layout = case.bucket_layout(0, business)
    binding = {} if failure == "missing_binding" else {id(tensor): layout[1] if failure == "wrong_bucket" else metadata}
    replay = _TimedReductionReplay(tmp_path / "samples/audit/reductions", 0, 0,
        {"ring_schedule": ring, "scalar_schedule": scalar}, bucket_layout=layout, bucket_by_tensor=binding)
    if failure == "omitted_bucket":
        with pytest.raises(ValueError, match="did not consume every native collective"):
            replay.finish()
    elif failure == "wrong_input":
        for value, expected, members, metadata in calls[0, 0]:
            tensor = value.clone()
            if replay.ordinal == 0:
                tensor.zero_()
            replay.bucket_by_tensor = {id(tensor): metadata} if metadata else {}
            plan = replay.capture_local(tensor, "SUM", members)
            replay.write_output(tensor, plan)
        with pytest.raises(ValueError, match="local collective input differs"):
            replay.finish()
    else:
        with pytest.raises(ValueError, match="bucket identity|metadata/order|group/order/op"):
            replay.capture_local(tensor, "SUM", [0, 2] if failure == "wrong_members" else members)


def test_qualifier_cli_derives_future_case_and_ring_requirement_from_topology(tmp_path, monkeypatch, capsys):
    from dataclasses import replace
    import qualify_target_qwen_operands as qualifier

    case = replace(get_case("expert_replicas_overlap"), name="next_qwen_overlap")
    monkeypatch.setitem(qualifier.CASES, case.name, case)
    monkeypatch.setattr(sys, "argv", [qualifier.__file__, "--case", case.name,
        "--target-source", str(tmp_path), "--native-directory", str(tmp_path),
        "--chunk-elements", "8", "--threads", "1", "--output", str(tmp_path / "report.json"),
        "--local-report", str(tmp_path / "local.json")])
    with pytest.raises(SystemExit) as error:
        qualifier.main()
    assert error.value.code == 2
    assert "four-member data-parallel group requires its fixed ring hypothesis" in capsys.readouterr().err


def test_timed_qwen_replay_requires_an_explicit_case():
    import inspect
    from target_qwen_parallel_replay import replay_qwen_timed_steps

    parameter = inspect.signature(replay_qwen_timed_steps).parameters["case"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
