"""Capture native target reduction operands at their actual completion boundary."""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

from audit_old_dense_work import tensor_identity


@contextmanager
def capture_native_reductions(distributed, active):
    """Reuse the existing recorder while preserving native coalesced execution.

    This operand diagnostic waits for completed native work before reading outputs.
    Its tensor copies and waits are excluded from timing acceptance experiments.
    """
    from megatron.core.distributed import param_and_grad_buffer as buffers

    original_reduce = distributed.all_reduce
    original_coalescing = buffers._coalescing_manager
    pending_groups = {}

    @wraps(original_reduce)
    def all_reduce(tensor, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        capture = active()
        if capture is None:
            return original_reduce(tensor, op=op, group=group, async_op=async_op)
        group = group or distributed.group.WORLD

        def execute():
            result = original_reduce(tensor, op=op, group=group, async_op=async_op)
            if async_op and group not in pending_groups:
                result.wait()
            return result

        ordinal = len(capture.records)
        result = capture.all_reduce(tensor, str(op).split(".")[-1],
            distributed.get_process_group_ranks(group), execute)
        if group in pending_groups:
            pending_groups[group].append((capture, ordinal, tensor))
        return result

    @contextmanager
    def coalescing(group=None, device=None, async_ops=False):
        capture = active()
        if capture is None:
            with original_coalescing(group, device, async_ops) as cm:
                yield cm
            return
        group = group or distributed.group.WORLD
        pending_groups[group] = []
        try:
            with original_coalescing(group, device, async_ops) as cm:
                yield cm
            if async_ops:
                cm.wait()
            for recorder, ordinal, tensor in pending_groups[group]:
                recorder.records[ordinal]["output_identity"] = tensor_identity(tensor)
        finally:
            del pending_groups[group]

    with patch.object(distributed, "all_reduce", all_reduce), \
            patch.object(buffers, "_coalescing_manager", coalescing):
        yield
