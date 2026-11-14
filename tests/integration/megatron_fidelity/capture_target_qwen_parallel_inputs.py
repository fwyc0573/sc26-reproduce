"""Observe the target Qwen TP/EP sends through the existing collective recorder."""

import argparse
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import sys
from unittest.mock import patch

from parallel_collective_replay import ParallelCollectiveCapture, capture_parallel_collectives


@contextmanager
def observe_target_parallel_inputs(directory):
    """Preserve native step execution and retain each completed TP/EP boundary."""
    import torch
    from megatron.core import parallel_state
    from megatron.training import get_args
    import megatron.training.training as training

    active = None
    ordinal = 0
    original_step = training.train_step

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, ordinal
        active = ParallelCollectiveCapture(directory, get_args().rank, ordinal)
        try:
            result = original_step(*args, **kwargs)
            print("TARGET_QWEN_NATIVE_PARALLEL_INPUTS", active.finish(), flush=True)
            ordinal += 1
            return result
        finally:
            active = None

    def groups():
        candidates = (parallel_state.get_tensor_model_parallel_group(),
                      parallel_state.get_expert_model_parallel_group())
        return tuple(group for group in candidates if torch.distributed.get_world_size(group) == 2)

    with patch.object(training, "train_step", train_step), \
            capture_parallel_collectives(torch.distributed, lambda: active, groups):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--parallel-input-directory", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    options.parallel_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if "--audit-work" not in remaining:
        parser.error("Parallel operand capture requires the native work audit")
    sys.path.insert(0, str(options.target_source.resolve()))
    import capture_target_native

    sys.argv = [str(Path(capture_target_native.__file__)), "--target-source", str(options.target_source), *remaining]
    with observe_target_parallel_inputs(options.parallel_input_directory):
        return capture_target_native.main()


if __name__ == "__main__":
    raise SystemExit(main())
