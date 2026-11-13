"""Observe native reduction inputs inside complete training steps without replacing tensors."""

import argparse
from functools import wraps
from pathlib import Path
import sys

from dense_reduction_replay import DenseReductionCapture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reduction-input-directory", type=Path, required=True)
    parser.add_argument("--reduction-output-directory", type=Path)
    options, remaining = parser.parse_known_args()
    options.reduction_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if options.reduction_output_directory is not None:
        options.reduction_output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))

    import torch
    from megatron.training import get_args
    from megatron.core import parallel_state
    import megatron.training.training as training
    import audit_old_dense_work as audit

    active = None
    step = 0
    original_step = training.train_step
    original_reduce = torch.distributed.all_reduce

    @wraps(original_step)
    def train_step(*args, **kwargs):
        nonlocal active, step
        resolved = get_args()
        if resolved.is_scaling_mode or resolved.overlap_grad_reduce:
            raise ValueError("Native operand capture requires real execution with overlap off")
        active = DenseReductionCapture(options.reduction_input_directory, resolved.rank, step,
                                       output_directory=options.reduction_output_directory)
        try:
            result = original_step(*args, **kwargs)
            path = active.finish()
            print("DENSE_NATIVE_REDUCTION_INPUTS", path, flush=True)
            step += 1
            return result
        finally:
            active = None

    @wraps(original_reduce)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        def execute():
            return original_reduce(tensor, op=op, group=group, async_op=async_op)
        if active is None:
            return execute()
        is_model_scalar = tensor.numel() == 1 and group is parallel_state.get_model_parallel_group()
        is_gradient = tensor.numel() > 1 and any(group is candidate for candidate in (
            parallel_state.get_data_parallel_group(),
            parallel_state.get_data_parallel_group(with_context_parallel=True),
            parallel_state.get_data_modulo_expert_parallel_group(),
            parallel_state.get_embedding_group()))
        if not (is_model_scalar or is_gradient):
            return execute()
        if async_op:
            raise ValueError("Native operand capture requires synchronous collectives")
        members = torch.distributed.get_process_group_ranks(group)
        return active.all_reduce(tensor, str(op).split(".")[-1], members, execute)

    training.train_step = train_step
    torch.distributed.all_reduce = all_reduce
    sys.argv = [str(Path(audit.__file__)), *remaining]
    audit.main()


if __name__ == "__main__":
    main()
