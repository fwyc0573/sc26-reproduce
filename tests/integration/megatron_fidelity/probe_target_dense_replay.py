"""Qualify target native initialization APIs and pipeline receive-object preservation on CPU."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", help="Use the registered pipeline roles and microbatch count")
    options = parser.parse_args()
    from target_timing_cases import get_case, training_arguments
    case = get_case(options.case or "dense")
    width = case.microbatches
    layers = case.pp
    if case.configuration is not None:
        argv = training_arguments(case, None)
        layers = int(argv[argv.index("--num-layers") + 1])
    options.directory.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(options.target_source.resolve()))
    from megatron.core.optimizer.optimizer import ChainedOptimizer, FP32Optimizer
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core import tensor_parallel
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.training.training as training
    from target_work_audit import state_identities
    from target_dense_replay import restore_initial_state, restore_rng_state, replay_pipeline_inputs, replay_dense_steps
    from dense_reduction_replay import DenseReductionCapture
    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity

    report = {"scope": "CPU native ChainedOptimizer/FP32 checkpoint APIs and actual target F/B schedule receive-buffer preservation. CUDA scalar allocation/RNG use CPU fixtures; inner updates use Torch Adam. No CUDA/FusedAdam/reduction/fullfake/timing acceptance.",
              "python": sys.version, "torch": torch.__version__, "cases": [], "refusals": [],
              "execution_completed": False}
    original_forward, original_backward = schedules.forward_step, schedules.backward_step

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1, bias=False)
            self.linear.weight.data.fill_(0.25)
            self.input_tensor = None

        def set_input_tensor(self, tensors):
            self.input_tensor = tensors[0]

        def forward(self, values):
            return self.linear(values if self.input_tensor is None else self.input_tensor)

    original_tensor = torch.tensor

    def cpu_scalar(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    try:
        for stage in range(case.pp):
            first, last = stage == 0, stage == case.pp - 1
            receives_per_window = 2 * width * (int(not first) + int(not last))
            model = Model()
            adam = torch.optim.Adam(model.parameters(), lr=0.1)
            with patch.object(torch, "tensor", cpu_scalar):
                optimizer = ChainedOptimizer([FP32Optimizer(adam, OptimizerConfig(), lambda *args: None)])
            scheduler = torch.optim.lr_scheduler.StepLR(adam, step_size=1, gamma=0.9)
            model(torch.ones(1, 4)).sum().backward()
            adam.step()
            scheduler.step()
            adam.zero_grad()
            rng = [{"random_rng_state": random.getstate(), "np_rng_state": np.random.get_state(),
                    "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.get_rng_state(),
                    "rng_tracker_states": {"model-parallel-rng": torch.get_rng_state()}}]
            audit = {"logical_rank": stage, "parameter_shapes": [
                {"name": f"0.{name}", **tensor_identity(param)} for name, param in model.named_parameters()],
                "optimizer_initial_state": json.loads(json.dumps(state_identities(optimizer.state_dict()))),
                "scheduler_initial_state": scheduler.state_dict(), "steps": []}
            checkpoint = options.directory / f"initial_rank{stage}.pt"
            torch.save({"rank": stage, "model": [model.state_dict()], "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "rng_state": rng}, checkpoint)
            audit["initial_state"] = {"path": str(checkpoint)}
            model.linear.weight.data.fill_(8.0)
            adam.state.clear()
            scheduler.last_epoch = 9
            saved_rng = restore_initial_state([model], optimizer, scheduler, checkpoint, audit)
            with patch.object(torch.cuda, "set_rng_state", torch.set_rng_state):
                restore_rng_state(saved_rng)
            assert random.getstate() == rng[0]["random_rng_state"]
            assert np.array_equal(np.random.get_state()[1], rng[0]["np_rng_state"][1])
            assert torch.equal(torch.get_rng_state(), rng[0]["torch_rng_state"])
            assert torch.equal(tensor_parallel.get_cuda_rng_tracker().get_states()["model-parallel-rng"],
                               rng[0]["rng_tracker_states"]["model-parallel-rng"])
            config = TransformerConfig(num_layers=layers, hidden_size=4, num_attention_heads=1,
                pipeline_model_parallel_size=case.pp, pipeline_dtype=torch.float32,
                gradient_accumulation_fusion=False, deallocate_pipeline_outputs=False)
            config.grad_scale_func = lambda tensor: tensor
            directory = options.directory / f"pipeline_stage{stage}"
            directory.mkdir()
            for step in range(2):
                boundaries = []
                for microbatch in range(width):
                    activation = torch.full((1, 4), float(microbatch + 1)) if not first else None
                    gradient = torch.full((1, 1), float(microbatch + 1)) if not last else None
                    boundaries.append({"input": tensor_identity(activation),
                                       "output_gradient": tensor_identity(gradient)})
                    if activation is not None:
                        torch.save(activation, directory / f"activation_to_rank{stage}_iter{step}_mb{microbatch}.pt")
                    if gradient is not None:
                        torch.save(gradient, directory / f"grad_to_rank{stage}_iter{step}_mb{microbatch}.pt")
                audit["steps"].append({"pipeline": boundaries, "forward_count": width, "backward_count": width})
            checked = []

            def forward_func(iterator, module):
                output = module(torch.ones(1, 4))
                return output, lambda tensor: (tensor.sum(), {"lm loss": tensor.sum().detach()})

            def native_step():
                adam.zero_grad()
                for microbatch in range(width):
                    incoming = torch.full((1, 4), -9.0, requires_grad=True) if not first else None
                    gradient = torch.full((1, 1), -8.0) if not last else None
                    incoming_pointer = None if incoming is None else incoming.data_ptr()
                    gradient_pointer = None if gradient is None else gradient.data_ptr()
                    output, tokens = schedules.forward_step(forward_func, None, model, width,
                        [incoming], [], config, 1, current_microbatch=microbatch, is_last_stage=last)
                    weight = model.linear.weight.detach().clone()
                    received_grad = schedules.backward_step([incoming], output, [gradient], config)
                    if not first:
                        assert incoming.data_ptr() == incoming_pointer
                        assert torch.equal(incoming, torch.full_like(incoming, microbatch + 1.0))
                        # Native loss scales each microbatch by the four-microbatch count.
                        assert torch.equal(incoming.grad, weight / width if last else weight * gradient.item())
                        assert torch.equal(received_grad[0], incoming.grad)
                    if not last:
                        assert gradient.data_ptr() == gradient_pointer
                        assert torch.equal(gradient, torch.full_like(gradient, microbatch + 1.0))
                    checked.append({"microbatch": microbatch, "original_object_and_gradient_exact": True})
                adam.step()
                return "native_result"

            with patch.object(training, "train_step", native_step):
                with replay_pipeline_inputs(directory, audit) as replayed:
                    assert training.train_step() == "native_result"
                    assert training.train_step() == "native_result"
                assert training.train_step is native_step
            assert schedules.forward_step is original_forward and schedules.backward_step is original_backward
            assert len(replayed) == receives_per_window and len(checked) == 2 * width
            native = options.directory / f"timing_native_stage{stage}"
            for step in range(2):
                capture = DenseReductionCapture(native / "samples/audit/reductions", stage, step)
                capture.all_reduce(torch.tensor(float(stage + 1)), "SUM", [stage], lambda: None)
                capture.finish()
            intervals = []

            @contextmanager
            def replay_range():
                intervals.append("enter")
                try:
                    yield
                finally:
                    intervals.append("exit")

            handle = object()
            def fake_reduce(tensor, **kwargs):
                assert intervals[-1] == "exit"
                return handle

            timing_calls = []
            def timing_step(model, optimizer, opt_param_scheduler):
                if not timing_calls:
                    weights = [{"name": f"0.{name}", **tensor_identity(param)}
                               for name, param in model[0].named_parameters()]
                    assert identity(weights) == identity(audit["parameter_shapes"])
                    assert identity(json.loads(json.dumps(state_identities(optimizer.state_dict())))) == identity(audit["optimizer_initial_state"])
                    assert opt_param_scheduler.state_dict() == audit["scheduler_initial_state"]
                    assert torch.equal(torch.get_rng_state(), rng[0]["torch_rng_state"])
                timing_calls.append(1)
                result = native_step()
                reduced = torch.tensor(float(stage + 1))
                assert torch.distributed.all_reduce(reduced) is handle
                assert reduced.item() == stage + 1
                return result

            with ExitStack() as stack:
                stack.enter_context(patch.object(torch.cuda, "set_rng_state", torch.set_rng_state))
                stack.enter_context(patch.object(torch.distributed, "get_backend", lambda: "fake"))
                stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda group: [stage]))
                stack.enter_context(patch.object(torch.distributed, "all_reduce", fake_reduce))
                stack.enter_context(patch.object(training, "train_step", timing_step))
                with replay_dense_steps(native, audit, replay_range) as reductions, \
                        replay_pipeline_inputs(directory, audit, replay_range) as timed_receives:
                    for _ in range(2):
                        assert training.train_step([model], optimizer, scheduler) == "native_result"
                assert training.train_step is timing_step and torch.distributed.all_reduce is fake_reduce
            assert len(reductions) == 2 and len(timed_receives) == receives_per_window
            assert all(row["collectives"][0]["local_input_exact"] and
                       row["collectives"][0]["output_exact"] for row in reductions)
            assert intervals == ["enter", "exit"] * (4 * width + 2)
            timing_calls.clear()
            intervals.clear()

            def parallel_reduce(tensor, **kwargs):
                assert tensor.item() == stage + 1
                result = fake_reduce(tensor, **kwargs)
                tensor.fill_(-19)
                return result

            with ExitStack() as stack:
                stack.enter_context(patch.object(torch.cuda, "set_rng_state", torch.set_rng_state))
                stack.enter_context(patch.object(torch.distributed, "get_backend", lambda: "fake"))
                stack.enter_context(patch.object(torch.distributed, "get_process_group_ranks", lambda group: [stage]))
                stack.enter_context(patch.object(torch.distributed, "all_reduce", parallel_reduce))
                stack.enter_context(patch.object(training, "train_step", timing_step))
                with replay_dense_steps(native, audit, replay_range, {"scalar_schedule": None}) as qualified, \
                        replay_pipeline_inputs(directory, audit, replay_range) as qualified_receives:
                    for _ in range(2):
                        assert training.train_step([model], optimizer, scheduler) == "native_result"
                assert training.train_step is timing_step and torch.distributed.all_reduce is parallel_reduce
            assert len(qualified) == 2 and len(qualified_receives) == receives_per_window
            assert all(row["collectives"][0]["local_input_exact"] and
                       row["collectives"][0]["output_exact"] for row in qualified)
            assert intervals == ["enter", "exit"] * (4 * width + 4)
            report["cases"].append({"stage": stage, "initial_model_optimizer_scheduler_rng_exact": True,
                "native_steps": 2, "native_forward_backward_pairs": 2 * width,
                "receives_preserved": len(replayed), "native_functions_restored": True,
                "timing_replay_steps": len(reductions), "timing_replay_receives": len(timed_receives),
                "timing_forward_backward_pairs": 2 * width,
                "replay_intervals": 4 * width + 2, "native_fake_handle_preserved": True,
                "qualified_replay_steps": len(qualified), "qualified_replay_intervals": len(intervals) // 2,
                "parallel_delegate_received_original_send": True})
            bad_receives = [("missing receive", None),
                            ("wrong receive dtype", torch.ones(1, 4, dtype=torch.float64))] if stage else [
                            ("unexpected terminal receive", torch.ones(1, 4))]
            for kind, value in bad_receives:
                def invalid_step():
                    return schedules.forward_step(forward_func, None, model, width,
                        [value], [], config, 1, current_microbatch=0, is_last_stage=last)
                try:
                    with patch.object(training, "train_step", invalid_step), replay_pipeline_inputs(directory, audit):
                        training.train_step()
                except ValueError as error:
                    report["refusals"].append({"kind": kind, "error": str(error)})
                else:
                    raise AssertionError("An invalid pipeline receive was accepted: " + kind)
            wrong_rank = dict(audit, logical_rank=stage + 2)
            try:
                restore_initial_state([model], optimizer, scheduler, checkpoint, wrong_rank)
            except ValueError as error:
                report["refusals"].append({"kind": "wrong checkpoint rank", "error": str(error)})
            else:
                raise AssertionError("A checkpoint from a different rank was accepted")
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (Path(__file__), Path(__file__).with_name("target_dense_replay.py"))}
        with options.output.open("x") as output:
            json.dump(report, output, indent=2)
    print("TARGET_DENSE_NATIVE_REPLAY_CPU_PASS", len(report["cases"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
