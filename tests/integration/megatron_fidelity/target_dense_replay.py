"""Restore native Dense initialization and replay target pipeline receives in place."""

from contextlib import contextmanager, nullcontext
from functools import wraps
import inspect
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity


def restore_initial_state(model, optimizer, scheduler, checkpoint, audit):
    """Load original native weights and optimizer state through their native APIs."""
    from megatron.core.utils import unwrap_model
    from target_work_audit import state_identities

    initial = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
    if initial["rank"] != audit["logical_rank"]:
        raise ValueError("Native initial checkpoint belongs to another rank")
    chunks = unwrap_model(model)
    if len(chunks) != len(initial["model"]):
        raise ValueError("Native initial checkpoint has a different model chunk count")
    for chunk, state in zip(chunks, initial["model"], strict=True):
        chunk.load_state_dict(state, strict=True)
    optimizer.load_state_dict(initial["optimizer"])
    scheduler.load_state_dict(initial["scheduler"])
    weights = [{"name": f"{index}.{name}", **tensor_identity(param)}
               for index, chunk in enumerate(chunks) for name, param in chunk.named_parameters()]
    actual_optimizer = json.loads(json.dumps(state_identities(optimizer.state_dict())))
    if identity(weights) != identity(audit["parameter_shapes"]):
        raise ValueError("Restored model initialization differs from native")
    if identity(actual_optimizer) != identity(audit["optimizer_initial_state"]):
        raise ValueError("Restored optimizer initialization differs from native")
    if scheduler.state_dict() != audit["scheduler_initial_state"]:
        raise ValueError("Restored scheduler initialization differs from native")
    return initial["rng_state"]


def restore_rng_state(states):
    """Apply the target's native RNG restore sequence immediately before step zero."""
    from megatron.core import tensor_parallel

    # The supported Dense capture does not enable data-parallel random initialization.
    if len(states) != 1:
        raise ValueError("Dense RNG replay requires the single native RNG checkpoint")
    state = states[0]
    random.setstate(state["random_rng_state"])
    np.random.set_state(state["np_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    torch.cuda.set_rng_state(state["cuda_rng_state"])
    tracker = {name: tensor_parallel.convert_cuda_rng_state(value, to_graphable=False)
               for name, value in state["rng_tracker_states"].items()}
    tensor_parallel.get_cuda_rng_tracker().set_states(tracker)


def load_pipeline(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def check_pipeline(native, expected, tensor, *, whole_wire=False):
    observed = tensor_identity(native)
    if (observed != expected if whole_wire else identity(observed) != identity(expected)):
        raise ValueError("Native pipeline operand differs from its audited receive")
    if tensor.shape != native.shape or tensor.dtype != native.dtype:
        raise ValueError("Fake pipeline receive shape or dtype differs from native")


def copy_pipeline(tensor, native):
    with torch.no_grad():
        tensor.copy_(native.to(device=tensor.device))


@contextmanager
def replay_pipeline_inputs(directory, audit, replay_range=None, *, memory_pilot=None, case=None):
    """Fill native receive buffers while preserving the schedule's autograd objects.

    Copies are diagnostic replay work. A timing caller must exclude them through
    the existing replay timing mechanism before making coarse compute claims.
    """
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.training.training as training

    directory = Path(directory)
    rank = audit["logical_rank"]
    original_step = training.train_step
    original_forward = schedules.forward_step
    original_backward = schedules.backward_step
    forward_signature = inspect.signature(original_forward)
    backward_signature = inspect.signature(original_backward)
    current = None
    ordinal = 0
    counters = None
    results = []
    posts = None

    def copy_receive(value, expected, prefix, microbatch):
        tensor = value[0] if isinstance(value, list) else value
        if expected is None:
            if tensor is not None:
                raise ValueError("Fake pipeline receive exists at a native terminal boundary")
            return
        if tensor is None:
            raise ValueError("Fake pipeline receive is missing at a native boundary")
        if posts:
            posts.schedule('input' if prefix == 'activation' else 'output_gradient', tensor, microbatch)
        path = directory / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
        native = load_pipeline(path)
        check_pipeline(native, expected, tensor, whole_wire=memory_pilot is not None)
        copy_pipeline(tensor, native)
        results.append({"rank": rank, "step": ordinal, "microbatch": microbatch,
                        "kind": prefix, "original_receive_object_preserved": True})

    def receive(value, expected, prefix, microbatch):
        with replay_range() if replay_range is not None else nullcontext():
            copy_receive(value, expected, prefix, microbatch)

    @wraps(original_forward)
    def forward(*args, **kwargs):
        if current is not None:
            microbatch = counters["forward"]
            operand = forward_signature.bind(*args, **kwargs).arguments["input_tensor"]
            receive(operand,
                    current["pipeline"][microbatch]["input"], "activation", microbatch)
            counters["forward"] += 1
            if posts:
                result = original_forward(*args, **kwargs)
                posts.schedule('output', result[0], microbatch)
                return result
        return original_forward(*args, **kwargs)

    @wraps(original_backward)
    def backward(*args, **kwargs):
        if current is not None:
            microbatch = counters["backward"]
            operand = backward_signature.bind(*args, **kwargs).arguments["output_tensor_grad"]
            receive(operand,
                    current["pipeline"][microbatch]["output_gradient"], "grad", microbatch)
            counters["backward"] += 1
            if posts:
                result = original_backward(*args, **kwargs)
                posts.schedule('input_gradient', result, microbatch)
                return result
        return original_backward(*args, **kwargs)

    @wraps(original_step)
    def step(*args, **kwargs):
        nonlocal current, counters, ordinal, posts
        current = audit["steps"][ordinal]
        counters = {"forward": 0, "backward": 0}
        try:
            if memory_pilot is not None:
                from memory_pilot_work import PipelinePosts
                posts = PipelinePosts(case, rank)
                memory_pilot.posts = posts.records
            with posts.installed() if posts else nullcontext():
                result = original_step(*args, **kwargs)
            if (counters["forward"] != current["forward_count"]
                    or counters["backward"] != current["backward_count"]):
                raise ValueError("Fake pipeline schedule did not consume all native boundaries")
            ordinal += 1
            return result
        finally:
            current = None

    with patch.object(training, "train_step", step), patch.object(schedules, "forward_step", forward), \
            patch.object(schedules, "backward_step", backward):
        yield results
    if ordinal != len(audit["steps"]):
        raise ValueError("Fake pipeline schedule did not consume all native steps")


@contextmanager
def replay_dense_steps(native_directory, audit, replay_range, qualification=None, *,
                       case=None, native_business=None, costs=None, scalar_schedule=None):
    """Restore native initialization and replay reductions without the work audit.

    The existing strict reduction replay still verifies every local input and
    reconstructed output. Its transfers and arithmetic stay in replay ranges.
    Native training retains the optimizer, scheduler and fake work handles.
    """
    import megatron.training.training as training
    from dense_reduction_replay import DenseReductionReplay
    from target_timing_cases import get_case

    case = get_case(case or "dense")

    original_step = training.train_step
    signature = inspect.signature(original_step)
    original_reduce = torch.distributed.all_reduce
    ordinal = 0
    active = None
    results = []

    @wraps(original_reduce)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if active is not None:
            group = group if group is not None else torch.distributed.group.WORLD
            if qualification is not None:
                with replay_range():
                    local = active.all_reduce_clone(
                        tensor, str(op).split(".")[-1],
                        torch.distributed.get_process_group_ranks(group))
                # TP replay must see the original send before independent
                # DP/optimizer replay writes the reconstructed result.
                result = original_reduce(tensor, op=op, group=group, async_op=async_op)
                with replay_range(), torch.no_grad():
                    tensor.copy_(local)
                return result
            with replay_range():
                active.all_reduce(tensor, str(op).split(".")[-1],
                                  torch.distributed.get_process_group_ranks(group))
        return original_reduce(tensor, op=op, group=group, async_op=async_op)

    @wraps(original_step)
    def step(*args, **kwargs):
        nonlocal ordinal, active
        bound = signature.bind(*args, **kwargs)
        if torch.distributed.get_backend() != "fake":
            raise ValueError("Dense timing replay requires the native fake transport backend")
        if ordinal >= len(audit["steps"]):
            raise ValueError("Fake timing issued more steps than the native audit")
        if ordinal == 0:
            rng = restore_initial_state(bound.arguments["model"], bound.arguments["optimizer"],
                bound.arguments["opt_param_scheduler"], audit["initial_state"]["path"], audit)
            restore_rng_state(rng)
        # A non-overlap PP norm needs its arithmetic tree, not a second GPU copy
        # of each unrelated gradient buffer for a parallel delegate.
        schedules = {"scalar_schedule": scalar_schedule} if qualification is None else {
            "ring_schedule": qualification.get("ring_schedule"),
            "scalar_schedule": qualification["scalar_schedule"]}
        bucket_layout = bucket_by_tensor = None
        if case.overlap_grad_reduce:
            from target_work_audit import gradient_bucket_layout
            bucket_layout = case.bucket_layout(audit["logical_rank"], native_business)
            actual_layout, bucket_by_tensor = gradient_bucket_layout(
                bound.arguments["model"], torch.distributed)
            if actual_layout != bucket_layout:
                raise ValueError("Fake runtime DDP bucket layout differs from native published layout")
        active = DenseReductionReplay(Path(native_directory) / "samples/audit/reductions",
                                      audit["logical_rank"], ordinal, **schedules,
                                      bucket_layout=bucket_layout, bucket_by_tensor=bucket_by_tensor)
        try:
            result = original_step(*args, **kwargs)
            results.append({"ordinal": ordinal, "collectives": active.finish()})
            if costs is not None:
                costs.reductions_finished(ordinal, active.records)
            ordinal += 1
            return result
        finally:
            active = None

    with patch.object(training, "train_step", step), patch.object(torch.distributed, "all_reduce", all_reduce):
        yield results
    if ordinal != len(audit["steps"]):
        raise ValueError("Fake timing did not consume every native step")
