"""Verify target parallel capture against actual Gloo sends and scoped lifetimes."""

import argparse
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
    from megatron.core.tensor_parallel import mappings
    import capture_target_qwen_parallel_inputs as capture

    distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        world = distributed.group.WORLD
        originals = {name: getattr(distributed, name) for name in (
            "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single")}

        native_aliases = {name: getattr(mappings, name) for name in ("dist_all_gather_func", "dist_reduce_scatter_func")}
        before_deterministic = torch.are_deterministic_algorithms_enabled()
        assert not before_deterministic

        def backward(value):
            assert torch.are_deterministic_algorithms_enabled()
            if value == "failure":
                raise RuntimeError("Injected native backward failure")
            return value

        def step(value):
            assert not torch.are_deterministic_algorithms_enabled()
            for microbatch in range(2):
                assert schedules.backward_step(microbatch) == microbatch
                assert not torch.are_deterministic_algorithms_enabled()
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
            native_gathered = mappings._gather_along_first_dim(send, world)
            native_scattered = mappings._reduce_scatter_along_first_dim(send, world)
            assert torch.equal(native_gathered, gathered)
            assert torch.equal(native_scattered, scattered)
            return (value, rank)

        with patch.object(training, "train_step", step), patch.object(schedules, "backward_step", backward), \
                patch.object(torch.cuda, "current_device", return_value="cpu"), \
                patch("megatron.training.get_args", return_value=SimpleNamespace(rank=rank)), \
                patch.object(parallel_state, "get_tensor_model_parallel_group", return_value=world), \
                patch.object(parallel_state, "get_expert_model_parallel_group", return_value=world):
            with capture.observe_target_parallel_inputs(directory / "operands", True):
                for value in range(2):
                    assert training.train_step(value) == (value, rank)
            assert training.train_step is step
            assert schedules.backward_step is backward
            assert all(getattr(mappings, name) is original for name, original in native_aliases.items())
            assert torch.are_deterministic_algorithms_enabled() == before_deterministic
            assert all(getattr(distributed, name) is original for name, original in originals.items())
            try:
                with capture.observe_target_parallel_inputs(directory / "failed", True):
                    schedules.backward_step("failure")
            except RuntimeError as error:
                assert str(error) == "Injected native backward failure"
            else:
                raise AssertionError("Native failure did not propagate")
            assert training.train_step is step
            assert schedules.backward_step is backward
            assert all(getattr(mappings, name) is original for name, original in native_aliases.items())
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
    assert qualification["passed"] and len(qualification["checks"]) == 24, len(qualification["checks"])
    for rank in range(2):
        for step in range(2):
            manifest = options.output_directory / "operands" / f"rank{rank}" / f"step{step}" / "collectives.json"
            assert json.loads(manifest.read_text())["backward_deterministic_modes"] == [True, True]
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
        "ranks": 2, "steps_per_rank": 2, "original_gloo_collectives_exact": 24,
        "actual_native_mapping_boundaries_exact": 8, "native_mapping_cuda_allocation_fixture": "CPU",
        "normal_and_exception_restoration": True, "deterministic_backward_only": True,
        "backward_modes_recorded_exact": 8,
        "scope": "Actual CPU Gloo2 and target training wrapper orchestration; no CUDA/native Qwen/state/timing acceptance.",
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name("capture_target_qwen_parallel_inputs.py"),
            Path(__file__).with_name("parallel_collective_replay.py"),
            Path(__file__).with_name("audit_old_dense_work.py"),
            options.target_source / "megatron/core/tensor_parallel/mappings.py")}}
    with options.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_QWEN_PARALLEL_CAPTURE_CPU_PASS", 24)


if __name__ == "__main__":
    raise SystemExit(main())
