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
    from megatron.core import parallel_state
    import capture_target_qwen_parallel_inputs as capture

    distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        world = distributed.group.WORLD
        originals = {name: getattr(distributed, name) for name in (
            "all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single")}

        def step(value):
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
            return (value, rank)

        with patch.object(training, "train_step", step), \
                patch("megatron.training.get_args", return_value=SimpleNamespace(rank=rank)), \
                patch.object(parallel_state, "get_tensor_model_parallel_group", return_value=world), \
                patch.object(parallel_state, "get_expert_model_parallel_group", return_value=world):
            with capture.observe_target_parallel_inputs(directory / "operands"):
                for value in range(2):
                    assert training.train_step(value) == (value, rank)
            assert training.train_step is step
            assert all(getattr(distributed, name) is original for name, original in originals.items())
            try:
                with capture.observe_target_parallel_inputs(directory / "failed"):
                    raise RuntimeError("Injected native failure")
            except RuntimeError as error:
                assert str(error) == "Injected native failure"
            else:
                raise AssertionError("Native failure did not propagate")
            assert training.train_step is step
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
    assert qualification["passed"] and len(qualification["checks"]) == 16
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
        "ranks": 2, "steps_per_rank": 2, "original_gloo_collectives_exact": 16,
        "normal_and_exception_restoration": True,
        "scope": "Actual CPU Gloo2 and target training wrapper orchestration; no CUDA/native Qwen/state/timing acceptance.",
        "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), Path(__file__).with_name("capture_target_qwen_parallel_inputs.py"),
            Path(__file__).with_name("parallel_collective_replay.py"))}}
    with options.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("TARGET_QWEN_PARALLEL_CAPTURE_CPU_PASS", 16)


if __name__ == "__main__":
    raise SystemExit(main())
