"""Exercise active-time conversion through the simulator's existing profile parser."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

root = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("active_trace",
    root / "tests/integration/megatron_fidelity/build_active_compute_trace.py")
active_trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(active_trace)
sys.path.insert(0, str(root / "megatron-sim-engine"))
from src.core import simu_engine


def capture():
    def line(name, uid, duration, sub_ops=None, base=None):
        return (f"rank:0:{name}(stage_id=0,batch_id=0,mg_state=finalize,"
            f"duration={duration},group_kind=dp,cmd_uid={uid},op_semantics=None,"
            f"finalize_base_duration_ms={base},input__shape=[4096],"
            f"input__dtype=torch.float16,timestamp=100.0,sub_operations={sub_ops or []})")
    comm = "trace_src_func=allreduce,duration=0.0,timestamp=97.0,input__shape=[1],input__dtype=torch.float32,func_name=loss_func,group=dp,comm_func=allreduce"
    lines = [line("loss_func", "loss1", 8.0, [comm]),
             line("dp_allreduce", "dp1", 4.8, base=4.8),
             line("ep_allreduce", "ep1", 0.0),
             line("optimizer_step", "opt1", 87.5)]
    activities = []
    for uid, start, end, launch in [("loss1", 0, 2, 10), ("loss1", 4, 5, 30),
                                  ("dp1", 10, 14, 40), ("opt1", 20, 100, 50),
                                  ("opt1", 110, 114, 60)]:
        activities.append({"cmd_uid": uid, "kind": "compute", "activity": "kernel",
            "start_ns": start * 1_000_000, "end_ns": end * 1_000_000, "launch_ns": launch})
    activities.append({"cmd_uid": "opt1", "kind": "replay_io", "activity": "memcpy",
        "start_ns": 115_000_000, "end_ns": 116_000_000, "launch_ns": 70})
    step = {"label": "sample|rank=0|sample=1", "qualified": True, "activities": activities,
            "replay_io": {"active_ms": 1.0}, "phase_ranges": [{"start": 20, "end": 25,
                "fields": {"cmd_uid": "loss1", "phase": "comm"}}]}
    return lines, step


def test_conversion_preserves_metadata_and_optimizer_zeroing_through_real_parser(tmp_path, monkeypatch):
    lines, step = capture()
    output, report = active_trace.convert_trace(lines, step)
    assert output[2] == lines[2]
    assert report["compute_active_ms"] == 91.0
    assert report["replay_io"]["active_ms"] == 1.0
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "rank0.txt").write_text("\n".join(output) + "\n")
    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time", lambda **_: 3.25)
    parsed = simu_engine.process_mg_profile_files(str(profile),
        SimpleNamespace(tp_size=1, dp_size=2, exp_size=1, mp_size=1),
        {0: SimpleNamespace(dp_groups=[0, 1])})[0]
    assert parsed["optimizer_step"]["duration"] == 84.0
    assert parsed["dp_allreduce"]["duration"] == 4.0
    _, _, dp_fields = active_trace.trace_utils.parse_trace_line(output[1])
    assert dp_fields["finalize_base_duration_ms"] == 4.0
    loss = parsed["loss_func"]["sub_ops_list"]
    assert [op.op_kind for op in loss] == ["comp", "comm", "comp"]
    assert [op.duration for op in loss] == [2.0, 3.25, 1.0]
    assert loss[1].tensor_shape == "[1]"
    assert loss[1].comm_func == "allreduce"


def test_unqualified_or_unmatched_work_does_not_create_a_profile():
    lines, step = capture()
    step["qualified"] = False
    with pytest.raises(ValueError, match="qualified complete step"):
        active_trace.convert_trace(lines, step)
    step["qualified"] = True
    with pytest.raises(ValueError, match="absent from the complete profiler trace"):
        active_trace.convert_trace(lines[:-1], step)


def test_concurrent_commands_require_explicit_dependencies():
    lines, step = capture()
    step["activities"][2]["start_ns"] = 0
    with pytest.raises(ValueError, match="explicit simulator dependencies"):
        active_trace.convert_trace(lines, step)


def test_ddp_overlap_offsets_are_not_silently_reinterpreted():
    lines, step = capture()
    lines[1] = lines[1].replace("op_semantics=None", "op_semantics=metadata_placeholder")
    with pytest.raises(ValueError, match="separate active-time qualification"):
        active_trace.convert_trace(lines, step)


def test_missing_empty_communication_scope_is_rejected():
    lines, step = capture()
    step["phase_ranges"] = []
    with pytest.raises(ValueError, match="scopes do not match sub-ops"):
        active_trace.convert_trace(lines, step)


def test_timed_command_from_another_step_is_not_left_unconverted():
    lines, step = capture()
    lines.append(lines[-1].replace("cmd_uid=opt1", "cmd_uid=other_step"))
    with pytest.raises(ValueError, match="outside the selected GPU step"):
        active_trace.convert_trace(lines, step)


def test_active_loss_suboperations_keep_submillisecond_precision(tmp_path, monkeypatch):
    lines, step = capture()
    step["activities"][0].update(start_ns=0, end_ns=8304)
    step["activities"][1].update(start_ns=10000, end_ns=18304)
    output, _ = active_trace.convert_trace(lines, step)
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "rank0.txt").write_text("\n".join(output) + "\n")
    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time", lambda **_: 3.25)
    parsed = simu_engine.process_mg_profile_files(str(profile),
        SimpleNamespace(tp_size=1, dp_size=2, exp_size=1, mp_size=1),
        {0: SimpleNamespace(dp_groups=[0, 1])})[0]
    compute = [op for op in parsed["loss_func"]["sub_ops_list"] if op.op_kind == "comp"]
    assert sum(op.duration for op in compute) == pytest.approx(0.016608)


def test_expanded_parent_is_an_identity_without_duplicate_compute():
    parent = simu_engine.Operation(name="loss_func", duration=None, op_kind="comp", batch_id=0)
    child = simu_engine.SubOperation(name="sub_comp", op_kind="comp", duration=0.016608,
        wrank_id=0, group_kind=None, description=None, start_time=0, pt_start_time=0,
        pt_duration=0.016608, tensor_shape=None, tensor_dtype=None, trace_src_func=None,
        comm_func=None, name_with_id="sub_comp_0")
    operations, _ = simu_engine.add_sub_ops_according_to_profile_dict(
        {0: {"loss_func": {"duration": 0.016608, "sub_ops_list": [child]}}},
        parent, 0, simu_engine.MODE_SIMULATE, None)
    assert operations[0] is parent
    assert parent.hidden_duration == 0.016608
    assert sum(op.duration for op in operations if op.op_kind == "comp") == pytest.approx(0.016608)
