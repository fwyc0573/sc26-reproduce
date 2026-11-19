"""Replay qualified target TP/EP sends through the native Torch call sites."""

from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from unittest.mock import patch

from audit_old_dense_work import deterministic_backward
from capture_target_qwen_parallel_inputs import patch_target_tp_collective_aliases, target_parallel_groups
from qwen_parallel_replay import ParallelCollectiveReplay


@contextmanager
def replay_target_parallel_inputs(directory, readiness, deterministic, replay_range=None):
    """Preserve native buffers/work handles and reconstruct results from peer sends."""
    import torch
    from torch.distributed import distributed_c10d
    from megatron.training import get_args
    import megatron.training.training as training

    distributed = torch.distributed
    names = ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "reduce_scatter", "all_to_all_single")
    originals = {name: getattr(distributed, name) for name in names}
    active = None
    ordinal = 0
    results = []
    original_step = training.train_step

    def collective(kind, input_, group, execute, write, async_op, **details):
        if active is None or not any(group is candidate for candidate in target_parallel_groups()):
            return execute()
        # Strict input replay supplies communication results itself. Torch's
        # FakeProcessGroup allgather copies the local send into every peer slot,
        # which fails for the native dispatcher's unequal receive sizes.
        with replay_range() if replay_range is not None else nullcontext():
            value = active.reconstruct(kind, input_.detach().clone(),
                                       distributed.get_process_group_ranks(group), **details)
            with torch.no_grad():
                write(value)
        if async_op:
            future = torch.futures.Future()
            future.set_result(None)
            return torch._C._distributed_c10d._create_work_from_future(future)
        return None

    def write_tensor(output, value):
        if output.shape != value.shape or output.dtype != value.dtype:
            raise ValueError("Target fake parallel receive layout differs from native")
        output.copy_(value)

    @wraps(originals["all_reduce"])
    def all_reduce(tensor, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return collective("all_reduce", tensor, group,
            lambda: originals["all_reduce"](tensor, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(tensor, value), async_op, op=str(op).split(".")[-1])

    @wraps(originals["all_gather"])
    def all_gather(tensor_list, tensor, group=None, async_op=False):
        def write(value):
            chunks = value.split([tensor.size(0) for tensor in tensor_list], dim=0)
            for output, chunk in zip(tensor_list, chunks, strict=True):
                write_tensor(output, chunk)
        return collective("all_gather", tensor, group,
            lambda: originals["all_gather"](tensor_list, tensor, group=group, async_op=async_op), write, async_op,
            output_splits=[value.size(0) for value in tensor_list])

    @wraps(originals["all_gather_into_tensor"])
    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        return collective("all_gather", input_tensor, group,
            lambda: originals["all_gather_into_tensor"](output_tensor, input_tensor, group=group, async_op=async_op),
            lambda value: write_tensor(output_tensor, value), async_op)

    @wraps(originals["reduce_scatter_tensor"])
    def reduce_scatter_tensor(output, input, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        return collective("reduce_scatter", input, group,
            lambda: originals["reduce_scatter_tensor"](output, input, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op, op=str(op).split(".")[-1])

    @wraps(originals["reduce_scatter"])
    def reduce_scatter(output, input_list, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        with replay_range() if replay_range is not None else nullcontext():
            input_ = torch.cat(input_list, dim=0)
        return collective("reduce_scatter", input_, group,
            lambda: originals["reduce_scatter"](output, input_list, op=op, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op, op=str(op).split(".")[-1],
            input_splits=[value.size(0) for value in input_list])

    @wraps(originals["all_to_all_single"])
    def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False):
        return collective("all_to_all", input, group,
            lambda: originals["all_to_all_single"](output, input, output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes, group=group, async_op=async_op),
            lambda value: write_tensor(output, value), async_op,
            input_splits=input_split_sizes, output_splits=output_split_sizes)

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, ordinal
        active = ParallelCollectiveReplay(directory, get_args().rank, ordinal, readiness)
        try:
            with deterministic_backward(deterministic):
                result = original_step(*args, **kwargs)
            checks = active.finish()
            results.append({"step": ordinal, "checks": checks,
                "deterministic_graph_scope": "train_step" if deterministic else None})
            ordinal += 1
            return result
        finally:
            active = None

    replacements = {"all_reduce": all_reduce, "all_gather": all_gather,
        "all_gather_into_tensor": all_gather_into_tensor, "reduce_scatter_tensor": reduce_scatter_tensor,
        "reduce_scatter": reduce_scatter, "all_to_all_single": all_to_all_single}
    with ExitStack() as patches:
        patches.enter_context(patch.object(training, "train_step", train_step))
        for name, function in replacements.items():
            patches.enter_context(patch.object(distributed, name, function))
            patches.enter_context(patch.object(distributed_c10d, name, function))
        patches.enter_context(patch_target_tp_collective_aliases(distributed))
        yield results
