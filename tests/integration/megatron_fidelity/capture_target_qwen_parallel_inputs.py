"""Observe the target Qwen TP/EP sends through the existing collective recorder."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
import sys
from unittest.mock import patch

from audit_old_dense_work import deterministic_backward
from parallel_collective_replay import ParallelCollectiveCapture, capture_parallel_collectives


def target_parallel_groups():
    """Include the native dense, expert and joint routing process-group objects."""
    import torch
    from megatron.core import parallel_state

    getters = (parallel_state.get_tensor_model_parallel_group,
        parallel_state.get_expert_model_parallel_group,
        parallel_state.get_expert_tensor_parallel_group,
        parallel_state.get_expert_tensor_and_model_parallel_group)
    return tuple(group for getter in getters if torch.distributed.get_world_size(group := getter()) > 1)


@contextmanager
def patch_target_tp_collective_aliases(distributed):
    """Bind the native mapping and linear aliases to the active Torch hooks."""
    from megatron.core.tensor_parallel import layers, mappings

    with ExitStack() as patches:
        for module in (layers, mappings):
            patches.enter_context(patch.object(module, "dist_all_gather_func", distributed.all_gather_into_tensor))
            patches.enter_context(patch.object(module, "dist_reduce_scatter_func", distributed.reduce_scatter_tensor))
        yield


@contextmanager
def observe_target_parallel_inputs(directory, deterministic_backward_enabled=False):
    """Preserve native step execution and retain each completed TP/EP boundary."""
    import torch
    from megatron.core import parallel_state
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.core.pipeline_parallel.schedules as schedules

    active = None
    ordinal = 0
    original_step = training.train_step
    original_backward = schedules.backward_step
    backward_modes = []

    @wraps(original_backward)
    def backward_step(*args, **kwargs):
        backward_modes.append(torch.are_deterministic_algorithms_enabled())
        return original_backward(*args, **kwargs)

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, ordinal, backward_modes
        backward_modes = []
        active = ParallelCollectiveCapture(directory, get_args().rank, ordinal)
        try:
            # AOTAutograd retains forward determinism in the generated backward graph.
            with deterministic_backward(deterministic_backward_enabled):
                result = original_step(*args, **kwargs)
            manifest = active.finish()
            report = json.loads(manifest.read_text())
            report["backward_deterministic_modes"] = backward_modes
            report["deterministic_graph_scope"] = "train_step" if deterministic_backward_enabled else None
            manifest.write_text(json.dumps(report, indent=2) + "\n")
            print("TARGET_QWEN_NATIVE_PARALLEL_INPUTS", manifest, flush=True)
            ordinal += 1
            return result
        finally:
            active = None

    with patch.object(training, "train_step", train_step), \
            patch.object(schedules, "backward_step", backward_step), \
            capture_parallel_collectives(torch.distributed, lambda: active, target_parallel_groups):
        with patch_target_tp_collective_aliases(torch.distributed):
            yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--parallel-input-directory", type=Path, required=True)
    parser.add_argument("--deterministic-backward", action="store_true")
    options, remaining = parser.parse_known_args()
    options.parallel_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if "--audit-work" not in remaining:
        parser.error("Parallel operand capture requires the native work audit")
    sys.path.insert(0, str(options.target_source.resolve()))
    import capture_target_native

    sys.argv = [str(Path(capture_target_native.__file__)), "--target-source", str(options.target_source), *remaining]
    with observe_target_parallel_inputs(options.parallel_input_directory, options.deterministic_backward):
        return capture_target_native.main()


if __name__ == "__main__":
    raise SystemExit(main())
