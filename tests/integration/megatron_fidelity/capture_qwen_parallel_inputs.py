"""Observe all TP2/EP2 collective sends inside complete native Qwen training steps."""

from functools import wraps
from pathlib import Path
import sys

from parallel_collective_replay import ParallelCollectiveCapture, capture_parallel_collectives


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-input-directory", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    options.parallel_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    import torch
    from megatron.training import get_args
    from megatron.core import parallel_state
    import megatron.training.training as training
    import capture_old_dense_reduction_inputs as native

    active = None
    step = 0
    original_step = training.train_step

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, step
        resolved = get_args()
        if (resolved.is_scaling_mode or resolved.overlap_grad_reduce
                or resolved.tensor_model_parallel_size != 2 or resolved.expert_model_parallel_size != 2):
            raise ValueError("Native parallel operand capture requires the approved TP2/EP2 overlap-off case")
        active = ParallelCollectiveCapture(options.parallel_input_directory, resolved.rank, step)
        try:
            result = original_step(*args, **kwargs)
            print("QWEN_NATIVE_PARALLEL_INPUTS", active.finish(), flush=True)
            step += 1
            return result
        finally:
            active = None

    training.train_step = train_step
    sys.argv = [str(Path(native.__file__)), *remaining]
    with capture_parallel_collectives(torch.distributed, lambda: active,
            lambda: (parallel_state.get_tensor_model_parallel_group(), parallel_state.get_expert_model_parallel_group())):
        native.main()


if __name__ == "__main__":
    main()
