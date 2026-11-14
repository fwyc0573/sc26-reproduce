"""Keep metadata-only communication on the enclosing CMD computation clock."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("subop_compute_cmd", ROOT / "megatron/profiler/cmd.py")
cmd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmd_module)
CMD = cmd_module.CMD
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))
from src.core import simu_engine


@pytest.mark.parametrize("use_cuda", [True, False])
@pytest.mark.parametrize("replay_ms", [0.0, 1000.0])
def test_replay_does_not_change_compute_segments_or_collective_placement(tmp_path, monkeypatch, use_cuda, replay_ms):
    clock = {"host": 1000.0, "gpu": 0.0}
    sync_calls = []

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            self.timestamp = clock["gpu"]

        def elapsed_time(self, other):
            return other.timestamp - self.timestamp

    monkeypatch.setattr(cmd_module.torch.cuda, "Event", Event)
    monkeypatch.setattr(cmd_module.torch.cuda, "synchronize", lambda: sync_calls.append(True))
    monkeypatch.setattr(cmd_module.time, "perf_counter", lambda: clock["host"] / 1000)
    args = SimpleNamespace(do_trace=True, trace_subop_sync_mode="global", trace_cmd_sync_mode="global",
                           is_scaling_mode=True, trace_kernel_ground_truth=False)
    command = CMD(rank_id=0, mg_state="finalize", name_cmd="optimizer_step", use_cuda=use_cuda,
                  stage_operations_trace_dict={}, micro_batch_ids_dict={"optimizer_step": -1},
                  simu_start=True, trace_start=0, current_iter=0, args=args)
    calls = []

    @CMD.get_trace_decorator(group_type="mp", comm_func="allreduce")
    def collective():
        calls.append(True)
        with CMD.replay_io_range(args):
            clock["host"] += replay_ms
            clock["gpu"] += replay_ms * 0.9

    def compute(milliseconds):
        clock["host"] += milliseconds
        clock["gpu"] += milliseconds

    CMD.set_current_cmd(command)
    try:
        with command:
            compute(2.125)
            collective()
            compute(3.375)
            collective()
            compute(1.25)
    finally:
        CMD.reset_current_cmd()
    assert command.duration == 6.75
    assert len(calls) == 2 and len(sync_calls) == 1
    folder = tmp_path / "profile"
    folder.mkdir()
    (folder / "rank0.txt").write_text(str(command) + "\n")
    monkeypatch.setattr(simu_engine, "get_tensor_data_size", lambda *args: 4)
    monkeypatch.setattr(simu_engine, "get_comm_op_exc_time", lambda **kwargs: 0.12)
    profile = simu_engine.process_mg_profile_files(str(folder), SimpleNamespace(mp_size=2),
                                                {0: SimpleNamespace(mp_groups=[0, 1])})[0]["optimizer_step"]
    children = profile["sub_ops_list"]
    assert [row.op_kind for row in children] == ["comp", "comm", "comp", "comm", "comp"]
    computation = [row for row in children if row.op_kind == "comp"]
    assert sum(row.duration for row in computation) == pytest.approx(command.duration)
    assert [row.duration for row in computation] == pytest.approx([2.125, 3.375, 1.25], abs=0.01)
    assert [(row.group_kind, row.comm_func, row.duration) for row in children if row.op_kind == "comm"] == [
        ("mp", "allreduce", 0.12), ("mp", "allreduce", 0.12)]
