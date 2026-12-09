import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


def _load_cmd_module():
    cmd_path = (
        Path(__file__).resolve().parents[3] / "megatron" / "profiler" / "cmd.py"
    )
    spec = importlib.util.spec_from_file_location("test_cmd_module", cmd_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec for {cmd_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmd_module = _load_cmd_module()
CMD = cmd_module.CMD


class _DummyEvent:
    sync_calls = 0

    def __init__(self, enable_timing=True):
        self.enable_timing = enable_timing

    def record(self):
        return None

    def synchronize(self):
        _DummyEvent.sync_calls += 1

    def elapsed_time(self, other):
        return 0.12


class _DummyCmd(CMD):
    def __init__(self, sync_mode, is_scaling_mode=False):
        super().__init__(
            rank_id=0,
            mg_state="steady",
            name_cmd="forward_step",
            simu_start=True,
            trace_start=0,
            current_iter=0,
            args=SimpleNamespace(
                do_trace=True,
                trace_subop_sync_mode=sync_mode,
                is_scaling_mode=is_scaling_mode,
            ),
        )

    def add_sub_operation(self, operation_name, duration, attr_info, timestamp_ms=None):
        self.sub_operations.append((operation_name, duration, attr_info, timestamp_ms))


@CMD.get_trace_decorator()
def _decorated_add_one(x):
    return x + 1


@CMD.get_trace_decorator(comm_func="allreduce")
def _decorated_comm_add_one(x):
    return x + 1


def _run_decorated_with_mode(sync_mode):
    _DummyEvent.sync_calls = 0
    current_cmd = _DummyCmd(sync_mode)
    with mock.patch.object(cmd_module.torch.cuda, "Event", _DummyEvent), mock.patch.object(
        cmd_module.torch.cuda, "synchronize"
    ) as global_sync, mock.patch.object(CMD, "get_current_cmd", return_value=current_cmd):
        result = _decorated_add_one(3)
    return result, current_cmd, global_sync


def _run_comm_decorated_with_mode(sync_mode, is_scaling_mode):
    _DummyEvent.sync_calls = 0
    current_cmd = _DummyCmd(sync_mode, is_scaling_mode=is_scaling_mode)
    with mock.patch.object(cmd_module.torch.cuda, "Event", _DummyEvent), mock.patch.object(
        cmd_module.torch.cuda, "synchronize"
    ) as global_sync, mock.patch.object(CMD, "get_current_cmd", return_value=current_cmd):
        result = _decorated_comm_add_one(3)
    return result, current_cmd, global_sync


def test_trace_subop_sync_mode_event_uses_event_sync():
    result, current_cmd, global_sync = _run_decorated_with_mode("event")
    assert result == 4
    assert len(current_cmd.sub_operations) == 1
    assert _DummyEvent.sync_calls == 1
    assert global_sync.call_count == 0


def test_trace_subop_sync_mode_global_uses_global_sync():
    result, current_cmd, global_sync = _run_decorated_with_mode("global")
    assert result == 4
    assert len(current_cmd.sub_operations) == 1
    assert _DummyEvent.sync_calls == 0
    assert global_sync.call_count == 1


def test_trace_subop_sync_mode_invalid_fails_fast():
    with pytest.raises(ValueError, match="Unsupported trace_subop_sync_mode"):
        _run_decorated_with_mode("invalid-mode")


def test_scaling_comm_subop_is_metadata_only():
    result, current_cmd, global_sync = _run_comm_decorated_with_mode(
        "event", is_scaling_mode=True
    )
    assert result == 4
    assert len(current_cmd.sub_operations) == 1
    op_name, duration, attr_info, timestamp_ms = current_cmd.sub_operations[0]
    assert op_name == "_decorated_comm_add_one"
    assert duration == 0.0
    assert attr_info.get("comm_func") == "allreduce"
    assert timestamp_ms is not None
    assert _DummyEvent.sync_calls == 0
    assert global_sync.call_count == 0


def test_repeated_markers_share_compute_segments_after_sync():
    """Exercise actual marker and bucket recording, including resolution out of recording order."""
    reads = []
    clock_ms = [0.0]

    class Event:
        def record(self, stream=None):
            self.timestamp = clock_ms[0]

        def elapsed_time(self, other):
            assert sync.call_count == 1
            reads.append((self.timestamp, other.timestamp))
            return other.timestamp - self.timestamp

    cmd = CMD(rank_id=0, mg_state='steady', name_cmd='forward_step', simu_start=True,
              trace_start=1, current_iter=1, stage_operations_trace_dict={},
              micro_batch_ids_dict={'forward_step': -1}, args=SimpleNamespace(do_trace=True, trace_cmd_sync_mode='global', is_scaling_mode=True))
    cmd.compute_stream = object()
    CMD.set_current_cmd(cmd)
    first, last = ({'comm_uid': key} for key in ('first', 'last'))
    with mock.patch.object(cmd_module.torch.cuda, 'Event', side_effect=lambda **kw: Event()), \
         mock.patch.object(cmd_module.torch.cuda, 'synchronize') as sync, \
         mock.patch.object(cmd_module.time, 'perf_counter', lambda: 1.0):
        with cmd:
            clock_ms[0] = 1.125
            assert _decorated_comm_add_one(3) == 4
            clock_ms[0] = 2.25
            with CMD.replay_io_range(cmd.args):
                clock_ms[0] = 205.25
            clock_ms[0] += .375
            cmd.record_bucket_launch(first)
            assert _decorated_comm_add_one(3) == 4
            clock_ms[0] += .875
            with CMD.replay_io_range(cmd.args):
                clock_ms[0] += 500
            clock_ms[0] += .25
            assert _decorated_comm_add_one(3) == 4
            cmd.record_bucket_launch(last)
            clock_ms[0] += 1.25
    assert cmd.duration == 5.0 and cmd.time_stamp == 1000.0
    assert [first['compute_launch_offset_ms'], last['compute_launch_offset_ms']] == [2.62, 3.75]
    assert [float(op.split(',timestamp=')[1].split(',')[0]) for op in cmd.sub_operations] == [996.12, 997.62, 998.75]
    assert len(reads) == 8  # Two shared segments and six distinct duration/marker endpoints.
    assert reads.count((0.0, 2.25)) == reads.count((205.25, 206.5)) == 1
