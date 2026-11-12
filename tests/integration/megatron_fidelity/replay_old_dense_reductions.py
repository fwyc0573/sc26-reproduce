"""Compare native/fake state using exact local operands and actual remote reductions."""

import argparse
from functools import wraps
import json
from pathlib import Path
import sys

from dense_reduction_replay import DenseReductionReplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-reduction-input-directory", type=Path, required=True)
    parser.add_argument("--timing-controls", action="store_true")
    options, remaining = parser.parse_known_args()
    options.native_reduction_input_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))

    import torch
    from megatron.training import get_args
    import megatron.training.training as training
    import megatron.profiler.utils as fake_work
    from megatron.profiler.cmd import CMD
    from megatron.core.distributed.param_and_grad_buffer import Bucket
    from megatron.profiler.parallel_group_manager import ParallelGroupManager
    from megatron.profiler.rank_manager import RankManager
    from megatron.training.utils import unwrap_model
    if options.timing_controls:
        import capture_old_dense_controls as capture
    else:
        import audit_old_dense_work as capture

    active = None
    step = 0
    model = None
    rank = None
    model_parallel_group = None
    results = []
    original_forward = fake_work.sim_forward_step
    original_bucket_sync = Bucket.start_grad_sync
    original_no_trace = CMD.no_trace_update
    original_reduce = torch.distributed.all_reduce
    original_setup = training.setup_model_and_optimizer

    def reduce(tensor, op, members):
        with CMD.replay_io_range(get_args()):
            active.all_reduce(tensor, op, members)

    @wraps(original_forward)
    def forward(*args, **kwargs):
        nonlocal active
        if active is None:
            active = DenseReductionReplay(options.native_reduction_input_directory,
                                          rank.world_rank, step)
        return original_forward(*args, **kwargs)

    @wraps(original_bucket_sync)
    def start_grad_sync(self, *args, **kwargs):
        result = original_bucket_sync(self, *args, **kwargs)
        if active is not None:
            reduce(self.grad_data, "SUM", rank.dp_groups)
        return result

    @wraps(original_no_trace)
    def no_trace_update(self, *args, **kwargs):
        if active is not None and self.name_cmd == "ep_allreduce":
            chunks = unwrap_model(model)
            chunk = chunks[0] if rank.is_pre_process() else chunks[-1]
            reduce(chunk.shared_embedding_or_output_weight().main_grad, "SUM", rank.ep_groups)
        return original_no_trace(self, *args, **kwargs)

    @wraps(original_reduce)
    def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        if active is not None and group is model_parallel_group and tensor.numel() == 1:
            if async_op:
                raise ValueError("Dense state replay requires synchronous optimizer reductions")
            reduce(tensor, str(op).split(".")[-1], rank.mp_groups)
            return None
        return original_reduce(tensor, op=op, group=group, async_op=async_op)

    @wraps(original_setup)
    def setup(*args, **kwargs):
        nonlocal model, rank, model_parallel_group
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        resolved = get_args()
        if not resolved.is_scaling_mode or resolved.overlap_grad_reduce or resolved.fake_tp != 1:
            raise ValueError("Dense state replay requires the approved fake TP1 topology with overlap off")
        groups = ParallelGroupManager(local_size=resolved.fake_local_rank,
            world_size=resolved.fake_world_size, pp_size=resolved.fake_pp,
            tp_size=resolved.fake_tp, exp_size=resolved.fake_exp).get_all_groups()
        rank = RankManager(resolved, groups).get_rank_zoos()[resolved.fake_current_rank_id]
        model_parallel_group = optimizer.get_model_parallel_group()
        original_step = optimizer.step

        @wraps(original_step)
        def optimizer_step(*step_args, **step_kwargs):
            nonlocal active, step
            result = original_step(*step_args, **step_kwargs)
            results.append({"step": step, "collectives": active.finish()})
            active = None
            step += 1
            return result
        optimizer.step = optimizer_step
        return model, optimizer, scheduler

    fake_work.sim_forward_step = forward
    Bucket.start_grad_sync = start_grad_sync
    CMD.no_trace_update = no_trace_update
    torch.distributed.all_reduce = all_reduce
    training.setup_model_and_optimizer = setup
    sys.argv = [str(Path(capture.__file__)), *remaining]
    completed = False
    try:
        capture.main()
        completed = True
    finally:
        output_directory = (Path(remaining[remaining.index("--output") + 1]).parent if options.timing_controls
                            else Path(remaining[remaining.index("--output-directory") + 1]))
        output_directory.mkdir(parents=True, exist_ok=True)
        report = {"scope": "Strict reduction replay; complete timing qualification is reported separately.",
                  "completed": completed, "steps": results,
                  "native_operands": str(options.native_reduction_input_directory)}
        (output_directory / "reduction_replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
