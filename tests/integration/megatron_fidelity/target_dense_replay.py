"""Restore native Dense initialization and replay target pipeline receives in place."""

from contextlib import contextmanager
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


@contextmanager
def replay_pipeline_inputs(directory, audit):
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

    def receive(value, expected, prefix, microbatch):
        tensor = value[0] if isinstance(value, list) else value
        if expected is None:
            if tensor is not None:
                raise ValueError("Fake pipeline receive exists at a native terminal boundary")
            return
        if tensor is None:
            raise ValueError("Fake pipeline receive is missing at a native boundary")
        path = directory / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
        native = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        if identity(tensor_identity(native)) != identity(expected):
            raise ValueError("Native pipeline operand differs from its audited receive")
        if tensor.shape != native.shape or tensor.dtype != native.dtype:
            raise ValueError("Fake pipeline receive shape or dtype differs from native")
        with torch.no_grad():
            tensor.copy_(native.to(device=tensor.device))
        results.append({"rank": rank, "step": ordinal, "microbatch": microbatch,
                        "kind": prefix, "original_receive_object_preserved": True})

    @wraps(original_forward)
    def forward(*args, **kwargs):
        if current is not None:
            microbatch = counters["forward"]
            receive(forward_signature.bind(*args, **kwargs).arguments["input_tensor"],
                    current["pipeline"][microbatch]["input"], "activation", microbatch)
            counters["forward"] += 1
        return original_forward(*args, **kwargs)

    @wraps(original_backward)
    def backward(*args, **kwargs):
        if current is not None:
            microbatch = counters["backward"]
            receive(backward_signature.bind(*args, **kwargs).arguments["output_tensor_grad"],
                    current["pipeline"][microbatch]["output_gradient"], "grad", microbatch)
            counters["backward"] += 1
        return original_backward(*args, **kwargs)

    @wraps(original_step)
    def step(*args, **kwargs):
        nonlocal current, counters, ordinal
        current = audit["steps"][ordinal]
        counters = {"forward": 0, "backward": 0}
        try:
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
