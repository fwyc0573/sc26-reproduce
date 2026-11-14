"""Compare physical and logical TP filters at the actual optimizer scalar boundary."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch


class ScalarObserved(Exception):
    """Stop the original filter before replay or gradient clipping changes state."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm-diagnostic-output", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    destination = options.norm_diagnostic_output.resolve()
    destination.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(Path(__file__).with_name("replay_qwen_expert_receives.py"))] + remaining
    import torch
    import megatron.core
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.optimizer.optimizer import MegatronOptimizer
    from megatron.training import get_args
    from dense_reduction_replay import DenseReductionReplay
    import replay_qwen_expert_receives as entry

    report = {"scope": "Actual scalar/filter diagnosis; original candidate stops before reduction or clipping.",
              "selectors": [], "scalars": [], "execution_completed": False}
    mode = "logical"
    original_reduce = DenseReductionReplay.all_reduce
    original_clip = MegatronOptimizer.clip_grad_norm

    def save():
        destination.write_text(json.dumps(report, indent=2) + "\n")

    def observe_scalar(replay, tensor, op, members):
        if tensor.numel() != 1:
            return original_reduce(replay, tensor, op, members)
        record = replay.records[replay.ordinal]
        native = torch.load(record["path"], map_location="cpu", weights_only=True)["input"]
        local = tensor.detach().cpu()
        exact = local.dtype == native.dtype and local.shape == native.shape and torch.equal(local, native)
        report["scalars"].append({"mode": mode, "step": replay.step, "rank": replay.rank,
            "ordinal": replay.ordinal, "members": members, "native_input_path": record["path"],
            "local_scalar": local.tolist(), "native_scalar": native.tolist(), "input_exact": exact})
        save()
        if mode == "physical":
            if exact:
                raise AssertionError("Physical TP duplicate filter did not reproduce the native scalar difference")
            raise ScalarObserved()
        return original_reduce(replay, tensor, op, members)

    def clip(optimizer, max_norm):
        nonlocal mode
        args = get_args()
        if not args.is_scaling_mode or args.tp_rank != 1:
            raise ValueError("This diagnostic requires a fake logical TP rank1")
        parameters = optimizer.get_parameters()

        def record_selection():
            selected = {id(grad) for grad in optimizer.get_main_grads_for_grad_norm()}
            report["selectors"].append({"mode": mode, "step": args.current_iter,
                "logical_tp_rank": args.tp_rank, "physical_tp_rank": parallel_state.get_tensor_model_parallel_rank(),
                "parameters": [{"ordinal": index, "shape": list(param.shape),
                    "tensor_model_parallel": getattr(param, "tensor_model_parallel", False),
                    "shared": getattr(param, "shared", False), "has_grad": param.grad is not None,
                    "selected": id(param.grad) in selected} for index, param in enumerate(parameters)]})
            save()
            return selected

        mode = "physical"
        physical_filter = lambda param: (getattr(param, "tensor_model_parallel", False)
                                         or parallel_state.get_tensor_model_parallel_rank() == 0)
        with patch.object(tensor_parallel, "param_is_not_tensor_parallel_duplicate", physical_filter):
            physical_selection = record_selection()
        mode = "logical"
        logical_selection = record_selection()
        if physical_selection != logical_selection:
            mode = "physical"
            with patch.object(tensor_parallel, "param_is_not_tensor_parallel_duplicate", physical_filter):
                try:
                    original_clip(optimizer, max_norm)
                except ScalarObserved:
                    pass
                else:
                    raise AssertionError("Original filter reached clipping without the scalar observation")
            mode = "logical"
        return original_clip(optimizer, max_norm)

    with ExitStack() as stack:
        stack.enter_context(patch.object(DenseReductionReplay, "all_reduce", observe_scalar))
        stack.enter_context(patch.object(MegatronOptimizer, "clip_grad_norm", clip))
        try:
            entry.main()
            report["execution_completed"] = True
        finally:
            save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
