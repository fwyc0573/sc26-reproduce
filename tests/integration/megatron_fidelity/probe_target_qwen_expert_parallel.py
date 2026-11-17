"""Exercise native variable-size expert mappings with strict input-only replay."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


SPLITS = [2, 3]


def operands(rank, step):
    import torch

    return {
        "counts": torch.arange(32, dtype=torch.int64) + rank + step,
        "dense": torch.arange(4, dtype=torch.float32).reshape(2, 2) + rank + step,
        "expert": torch.tensor([rank + step, rank + step + 1.0]),
        "tokens": torch.arange(SPLITS[rank % 2] * 2, dtype=torch.float32).reshape(-1, 2) + rank + step,
        "gather_gradient": torch.arange(sum(SPLITS) * 2, dtype=torch.float32).reshape(-1, 2) + rank + step,
        "scatter": torch.arange(sum(SPLITS) * 2, dtype=torch.float32).reshape(-1, 2) + 2 * rank + step,
        "scatter_gradient": torch.arange(SPLITS[rank % 2] * 2, dtype=torch.float32).reshape(-1, 2) + 3 * rank + step,
    }


def native_groups(rank, distributed):
    groups = {}
    for name, partitions in (("tp", ((0, 1), (2, 3))), ("ep", ((0, 2), (1, 3))),
                             ("etp", ((0, 1), (2, 3)))):
        for members in partitions:
            group = distributed.new_group(list(members), backend="fake")
            if rank in members:
                groups[name] = group
    groups["joint"] = distributed.group.WORLD
    assert groups["tp"] is not groups["etp"]
    return groups


def prepare(directory):
    import torch
    from parallel_collective_replay import ParallelCollectiveCapture, qualify_parallel_collectives

    for step in range(2):
        sends = {rank: operands(rank, step) for rank in range(4)}
        for rank in range(4):
            pair = [rank // 2 * 2, rank // 2 * 2 + 1]
            ep = [rank % 2, rank % 2 + 2]
            position = pair.index(rank)
            capture = ParallelCollectiveCapture(directory, rank, step)

            def record(kind, field, members, result, **details):
                future = torch.futures.Future()
                future.set_result(None)
                work = torch._C._distributed_c10d._create_work_from_future(future)
                capture.collective(kind, sends[rank][field], result, members, lambda: work, **details)

            record("all_gather", "counts", list(range(4)), torch.cat([sends[r]["counts"] for r in range(4)]))
            record("all_gather", "dense", pair, torch.cat([sends[r]["dense"] for r in pair]))
            record("all_reduce", "expert", ep, sum(sends[r]["expert"] for r in ep))
            record("all_gather", "tokens", pair, torch.cat([sends[r]["tokens"] for r in pair]))
            record("reduce_scatter", "gather_gradient", pair,
                   sum(sends[r]["gather_gradient"] for r in pair).split(SPLITS)[position], input_splits=SPLITS)
            record("reduce_scatter", "scatter", pair,
                   sum(sends[r]["scatter"] for r in pair).split(SPLITS)[position], input_splits=SPLITS)
            record("all_gather", "scatter_gradient", pair, torch.cat([sends[r]["scatter_gradient"] for r in pair]))
            record("all_gather", "tokens", pair, torch.cat([sends[r]["tokens"] for r in pair]), async_op=True)
            capture.finish()
    ready = qualify_parallel_collectives(directory, range(4), 2)
    assert ready["passed"] and ready["collective_count"] == 64
    work = directory / "work.json"
    work.write_text(json.dumps({"completed": True, "scope": "Declared synthetic peer operands, not native Qwen capture."}))
    ready.update(execution_completed=True, native_directory=str(directory.resolve()), native_work_report=str(work),
                 native_work_sha256=hashlib.sha256(work.read_bytes()).hexdigest(), source_sha256={name:
                 hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in ("parallel_collective_replay.py", "qwen_parallel_replay.py")})
    readiness = directory / "READY.json"
    readiness.write_text(json.dumps(ready))
    return readiness


def rank_probe(rank, directory, readiness):
    import torch
    import torch.distributed as distributed
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import mappings
    import megatron.training.training as training
    from capture_target_qwen_parallel_inputs import target_parallel_groups
    from target_qwen_parallel_replay import replay_target_parallel_inputs

    distributed.init_process_group("fake", store=FakeStore(), rank=rank, world_size=4)
    try:
        groups = native_groups(rank, distributed)
        pair = distributed.get_process_group_ranks(groups["etp"])
        ep = distributed.get_process_group_ranks(groups["ep"])
        originals = {name: getattr(distributed, name) for name in
                     ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter", "reduce_scatter_tensor")}
        aliases = {name: getattr(mappings, name) for name in ("dist_all_gather_func", "dist_reduce_scatter_func")}
        deterministic = torch.are_deterministic_algorithms_enabled()
        changed_local = False

        def step(ordinal):
            current = operands(rank, ordinal)
            peers = {r: operands(r, ordinal) for r in range(4)}
            counts = current["counts"].clone()
            if changed_local:
                counts.add_(1)
            result = mappings._gather_along_first_dim(counts, groups["joint"])
            assert torch.equal(result, torch.cat([peers[r]["counts"] for r in range(4)]))
            result = mappings._gather_along_first_dim(current["dense"], groups["tp"])
            assert torch.equal(result, torch.cat([peers[r]["dense"] for r in pair]))
            expert = current["expert"].clone()
            distributed.all_reduce(expert, group=groups["ep"])
            assert torch.equal(expert, sum(peers[r]["expert"] for r in ep))
            tokens = current["tokens"].clone().requires_grad_()
            gathered = mappings.gather_from_sequence_parallel_region(
                tokens, group=groups["etp"], output_split_sizes=SPLITS)
            assert torch.equal(gathered, torch.cat([peers[r]["tokens"] for r in pair]))
            gathered.backward(current["gather_gradient"])
            assert torch.equal(tokens.grad, sum(peers[r]["gather_gradient"] for r in pair).split(SPLITS)[rank % 2])
            scatter = current["scatter"].clone().requires_grad_()
            scattered = mappings.reduce_scatter_to_sequence_parallel_region(
                scatter, group=groups["etp"], input_split_sizes=SPLITS)
            assert torch.equal(scattered, sum(peers[r]["scatter"] for r in pair).split(SPLITS)[rank % 2])
            scattered.backward(current["scatter_gradient"])
            assert torch.equal(scatter.grad, torch.cat([peers[r]["scatter_gradient"] for r in pair]))
            output = [torch.empty(count, 2) for count in SPLITS]
            work = distributed.all_gather(output, current["tokens"], group=groups["etp"], async_op=True)
            assert isinstance(work, distributed.Work)
            work.wait()
            work.get_future().wait()
            assert torch.equal(torch.cat(output), gathered)
            return ordinal

        with ExitStack() as patches:
            patches.enter_context(patch.object(torch.cuda, "current_device", return_value="cpu"))
            patches.enter_context(patch("megatron.training.get_args", return_value=SimpleNamespace(rank=rank)))
            for getter, key in (("get_tensor_model_parallel_group", "tp"), ("get_expert_model_parallel_group", "ep"),
                                ("get_expert_tensor_parallel_group", "etp"),
                                ("get_expert_tensor_and_model_parallel_group", "joint")):
                patches.enter_context(patch.object(parallel_state, getter, return_value=groups[key]))
            patches.enter_context(patch.object(training, "train_step", step))
            assert len(target_parallel_groups()) == 4
            try:
                mappings._gather_along_first_dim(operands(rank, 0)["tokens"], groups["etp"], SPLITS)
            except RuntimeError as error:
                assert "must match" in str(error)
                original_error = str(error)
            else:
                raise AssertionError("Unpatched FakeProcessGroup did not reproduce the unequal gather failure")
            with replay_target_parallel_inputs(directory, readiness, True) as replayed:
                for ordinal in range(2):
                    assert training.train_step(ordinal) == ordinal
            assert sum(len(row["checks"]) for row in replayed) == 16
            changed_local = True
            try:
                with replay_target_parallel_inputs(directory, readiness, True):
                    training.train_step(0)
            except ValueError as error:
                assert "local parallel send differs" in str(error)
            else:
                raise AssertionError("Changed local input was accepted")
            assert training.train_step is step
            assert all(getattr(distributed, name) is function for name, function in originals.items())
            assert all(getattr(mappings, name) is function for name, function in aliases.items())
            assert torch.are_deterministic_algorithms_enabled() == deterministic
        return {"rank": rank, "boundaries_exact": 16, "original_error": original_error,
                "normal_exception_restoration": True, "changed_local_input_refused": True}
    finally:
        distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    options = parser.parse_args()
    options.output_directory.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(options.target_source))
    import torch

    readiness = prepare(options.output_directory)
    rows = [rank_probe(rank, options.output_directory, readiness) for rank in range(4)]
    report = {"passed": True, "execution_completed": True, "python": sys.version, "torch": torch.__version__,
              "ranks": rows, "boundaries_exact": 64, "native_autograd_mapping_boundaries_exact": 32,
              "distinct_group_objects": 4, "variable_split_sizes": SPLITS,
              "scope": "Actual target CPU mappings and Torch FakeProcessGroup; synthetic peers and CPU allocation fixture. No native Qwen or timing acceptance.",
              "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                  Path(__file__), Path(__file__).with_name("target_qwen_parallel_replay.py"),
                  Path(__file__).with_name("capture_target_qwen_parallel_inputs.py"),
                  Path(__file__).with_name("parallel_collective_replay.py"),
                  Path(__file__).with_name("qwen_parallel_replay.py"),
                  options.target_source / "megatron/core/tensor_parallel/mappings.py")}}
    options.report.write_text(json.dumps(report, indent=2) + "\n")
    print("TARGET_QWEN_EXPERT_PARALLEL_CPU_PASS", report["boundaries_exact"], flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
