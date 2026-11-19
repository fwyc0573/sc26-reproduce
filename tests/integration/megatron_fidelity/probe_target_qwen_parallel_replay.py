"""Verify target strict parallel replay through actual Gloo and cached native aliases."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch


def rank_probe(rank, target, directory):
    sys.path.insert(0, str(target))
    import torch
    import torch.distributed as distributed
    import megatron.training.training as training
    import megatron.core.pipeline_parallel.schedules as schedules
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import layers, mappings
    from megatron.core.utils import GlobalMemoryBuffer
    import capture_target_qwen_parallel_inputs as capture
    from parallel_collective_replay import qualify_parallel_collectives
    from target_qwen_parallel_replay import replay_target_parallel_inputs
    from qwen_parallel_replay import ParallelCollectiveReplay
    from probe_target_capture import load

    root = Path(__file__).resolve().parents[3]
    capture_type = load("qwen_replay_capture", root / "megatron/profiler/core020_capture.py").CoarseCapture
    command_type = load("qwen_replay_cmd", root / "megatron/profiler/cmd.py").CMD

    class Command(command_type):
        def __init__(self, **kwargs):
            super().__init__(use_cuda=False, **kwargs)

    distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        world = distributed.group.WORLD
        originals = {name: getattr(distributed, name) for name in (
            "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "reduce_scatter", "all_to_all_single")}

        native_aliases = {(module, name): getattr(module, name) for module in (layers, mappings)
            for name in ("dist_all_gather_func", "dist_reduce_scatter_func")}
        before_deterministic = torch.are_deterministic_algorithms_enabled()
        assert not before_deterministic

        def backward(value):
            assert torch.are_deterministic_algorithms_enabled()
            if value == "failure":
                raise RuntimeError("Injected native backward failure")
            return value

        compiled = torch.compile(lambda value: (value.sin() * value).sum(), backend="aot_eager", fullgraph=True)

        def step(value):
            assert torch.are_deterministic_algorithms_enabled()
            if value == "failure":
                return schedules.backward_step("failure")
            operand = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
            reference = operand.detach().clone().requires_grad_()
            result = compiled(operand)
            assert "CompiledFunction" in type(result.grad_fn).__name__
            result.backward()
            (reference.sin() * reference).sum().backward()
            assert torch.equal(operand.grad, reference.grad)
            for microbatch in range(2):
                assert schedules.backward_step(microbatch) == microbatch
                assert torch.are_deterministic_algorithms_enabled()
            send = torch.arange(4, dtype=torch.float32).reshape(2, 2) + rank + value
            reduced = send.clone()
            distributed.all_reduce(reduced, group=world)
            gathered = torch.empty(4, 2)
            distributed.all_gather_into_tensor(gathered, send, group=world)
            scattered = torch.empty(1, 2)
            distributed.reduce_scatter_tensor(scattered, send, group=world)
            exchanged = torch.empty_like(send)
            distributed.all_to_all_single(exchanged, send, group=world)
            assert torch.equal(reduced, 2 * torch.arange(4).reshape(2, 2) + 1 + 2 * value)
            assert torch.equal(gathered, torch.cat([send - rank, send - rank + 1]))
            assert torch.equal(scattered, reduced.chunk(2)[rank])
            assert torch.equal(exchanged, torch.cat([(send - rank).chunk(2)[rank], (send - rank + 1).chunk(2)[rank]]))
            gathered_list = [torch.empty_like(send) for _ in range(2)]
            work = distributed.all_gather(gathered_list, send, group=world, async_op=True)
            work.wait()
            assert torch.equal(torch.cat(gathered_list), gathered)
            native_gathered = mappings._gather_along_first_dim(send, world)
            native_scattered = mappings._reduce_scatter_along_first_dim(send, world)
            assert torch.equal(native_gathered, gathered)
            assert torch.equal(native_scattered, scattered)
            inputs = send.unsqueeze(1).requires_grad_()
            weight = torch.full((3, 2), rank + 1.0, requires_grad=True)
            logits = layers.linear_with_grad_accumulation_and_async_allreduce(
                inputs, weight, None, False, False, True, tp_group=world)
            expected_input = gathered.unsqueeze(1)
            assert torch.equal(logits, torch.nn.functional.linear(expected_input, weight))
            logits.sum().backward()
            assert torch.equal(inputs.grad, torch.full_like(inputs, 9))
            assert torch.equal(weight.grad, gathered.sum(0).expand_as(weight))
            return (value, rank)

        with patch.object(training, "train_step", step), patch.object(schedules, "backward_step", backward), \
                patch.object(layers, "get_global_memory_buffer", return_value=GlobalMemoryBuffer()), \
                patch.object(torch.cuda, "current_device", return_value="cpu"), \
                patch("megatron.training.get_args", return_value=SimpleNamespace(rank=rank)), \
                patch.object(parallel_state, "get_tensor_model_parallel_group", return_value=world), \
                patch.object(parallel_state, "get_expert_model_parallel_group", return_value=world), \
                patch.object(parallel_state, "get_expert_tensor_parallel_group", return_value=world), \
                patch.object(parallel_state, "get_expert_tensor_and_model_parallel_group", return_value=world):
            with capture.observe_target_parallel_inputs(directory / "operands", True):
                for value in range(2):
                    assert training.train_step(value) == (value, rank)
            distributed.barrier()
            readiness = directory / "parallel_ready.json"
            if rank == 0:
                qualified = qualify_parallel_collectives(directory / "operands", range(2), 2)
                assert qualified["passed"] and qualified["collective_count"] == 40
                work = directory / "work.json"
                work.write_text(json.dumps({"scope": "Declared CPU Gloo/native mapping fixture", "completed": True}))
                qualified.update(execution_completed=True, native_directory=str((directory / "operands").resolve()),
                    native_work_report=str(work), native_work_sha256=hashlib.sha256(work.read_bytes()).hexdigest(),
                    source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("parallel_collective_replay.py", "qwen_parallel_replay.py")})
                readiness.write_text(json.dumps(qualified))
            distributed.barrier()
            with replay_target_parallel_inputs(directory / "operands", readiness, True) as replayed:
                for value in range(2):
                    assert training.train_step(value) == (value, rank)
            assert len(replayed) == 2
            assert sum(len(item["checks"]) for item in replayed) == 20
            assert all(check["local_input_exact"] and check["input_only_output_exact"]
                       for item in replayed for check in item["checks"])
            intervals = []
            replay_depth = 0
            reconstruct = ParallelCollectiveReplay.reconstruct

            @contextmanager
            def replay_range():
                nonlocal replay_depth
                with command_type.replay_io_range(meter.cmd_args):
                    replay_depth += 1
                    intervals.append("enter")
                    try:
                        yield
                    finally:
                        intervals.append("exit")
                        replay_depth -= 1

            def timed_reconstruct(self, *args, **kwargs):
                assert replay_depth == 1
                return reconstruct(self, *args, **kwargs)

            meter = capture_type(Command, 0, "on")
            meter.rank, meter.stage = rank, 0
            meter.cmd_args.is_scaling_mode = True
            with patch.object(torch.cuda, "synchronize", lambda: None), \
                    patch.object(ParallelCollectiveReplay, "reconstruct", timed_reconstruct), \
                    replay_target_parallel_inputs(directory / "operands", readiness, True, replay_range) as timed:
                with meter.parallel_collectives():
                    for value in range(2):
                        meter.current = {"ordinal": value, "commands": []}
                        with meter.operation("forward_step", "steady"):
                            assert training.train_step(value) == (value, rank)
                        assert len(meter.current["commands"][0]["sub_operations"]) == 10, meter.current["commands"]
            assert replay_depth == 0 and intervals == ["enter", "exit"] * 20
            assert sum(len(item["checks"]) for item in timed) == 20
            with (directory / f"replay_rank{rank}.json").open("x") as output:
                json.dump(replayed, output)
            assert training.train_step is step
            assert schedules.backward_step is backward
            assert all(getattr(module, name) is original for (module, name), original in native_aliases.items())
            assert torch.are_deterministic_algorithms_enabled() == before_deterministic
            assert all(getattr(distributed, name) is original for name, original in originals.items())
            try:
                with replay_target_parallel_inputs(directory / "operands", readiness, True):
                    training.train_step("failure")
            except RuntimeError as error:
                assert str(error) == "Injected native backward failure"
            else:
                raise AssertionError("Native failure did not propagate")
            assert training.train_step is step
            assert schedules.backward_step is backward
            assert all(getattr(module, name) is original for (module, name), original in native_aliases.items())
            assert torch.are_deterministic_algorithms_enabled() == before_deterministic
            assert all(getattr(distributed, name) is original for name, original in originals.items())
    finally:
        distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    options = parser.parse_args()
    options.output_directory.mkdir(parents=True, exist_ok=False)
    import torch
    from parallel_collective_replay import qualify_parallel_collectives
    torch.multiprocessing.spawn(rank_probe, args=(options.target_source, options.output_directory), nprocs=2, join=True)
    qualification = qualify_parallel_collectives(options.output_directory / "operands", range(2), 2)
    assert qualification["passed"] and len(qualification["checks"]) == 40, len(qualification["checks"])
    for rank in range(2):
        for step in range(2):
            manifest = options.output_directory / "operands" / f"rank{rank}" / f"step{step}" / "collectives.json"
            recorded = json.loads(manifest.read_text())
            assert recorded["backward_deterministic_modes"] == [True, True]
            assert recorded["deterministic_graph_scope"] == "train_step"
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
        "ranks": 2, "steps_per_rank": 2, "original_gloo_collectives_exact": 40, "replayed_local_peer_boundaries_exact": 40,
        "actual_native_mapping_boundaries_exact": 8, "actual_native_linear_boundaries_exact": 12, "native_mapping_cuda_allocation_fixture": "CPU",
        "normal_and_exception_restoration": True, "deterministic_graph_scope": "train_step",
        "actual_compiled_cpu_gradients_exact": 8, "actual_sequence_parallel_linear_forward_and_backward_exact": True,
        "backward_modes_recorded_exact": 8, "all_gather_list_work_handles_preserved": True,
        "timed_parallel_replay_boundaries_exact": 40, "timed_parallel_metadata_records": 40,
        "reconstruction_inside_replay_ranges": True,
        "scope": "Actual CPU Gloo2 and target training wrapper orchestration; no CUDA/native Qwen/state/timing acceptance.",
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name("capture_target_qwen_parallel_inputs.py"),
            Path(__file__).with_name("parallel_collective_replay.py"),
            Path(__file__).with_name("audit_old_dense_work.py"),
            Path(__file__).with_name("target_qwen_parallel_replay.py"),
            Path(__file__).with_name("qwen_parallel_replay.py"),
            Path(__file__).resolve().parents[3] / "megatron/profiler/core020_capture.py",
            Path(__file__).resolve().parents[3] / "megatron/profiler/cmd.py",
            options.target_source / "megatron/core/tensor_parallel/mappings.py",
            options.target_source / "megatron/core/tensor_parallel/layers.py")}}
    with options.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_QWEN_PARALLEL_REPLAY_CPU_PASS", 40)


if __name__ == "__main__":
    raise SystemExit(main())
