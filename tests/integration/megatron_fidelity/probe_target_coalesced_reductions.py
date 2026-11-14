"""Check native coalesced reduction capture against completed two-rank results."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def rank_probe(rank, target_source, directory):
    sys.path.insert(0, str(target_source))
    import torch
    import torch.distributed as distributed
    from megatron.core.distributed import param_and_grad_buffer as buffers
    from audit_old_dense_work import tensor_identity
    from dense_reduction_replay import DenseReductionCapture
    from target_reduction_capture import capture_native_reductions

    distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(),
                                   rank=rank, world_size=2)
    original_reduce = distributed.all_reduce
    original_coalescing = buffers._coalescing_manager
    observations = []
    try:
        for step, mode in enumerate(("coalesced_sync", "coalesced_async", "direct_sync")):
            capture = DenseReductionCapture(directory / "operands", rank, step)
            tensors = [torch.tensor([rank + 1.0, rank + 2.0]),
                       torch.tensor([rank + 3.0, rank + 4.0])]
            before = [tensor_identity(tensor) for tensor in tensors]
            queued = []
            handles = []
            with capture_native_reductions(distributed, lambda: capture):
                if mode == "direct_sync":
                    for tensor in tensors:
                        handles.append(distributed.all_reduce(tensor))
                    inside = None
                else:
                    asynchronous = mode == "coalesced_async"
                    with buffers._coalescing_manager(distributed.group.WORLD,
                                                     async_ops=asynchronous) as cm:
                        for tensor in tensors:
                            handles.append(distributed.all_reduce(tensor, async_op=asynchronous))
                            queued.append(len(distributed.distributed_c10d._world.pg_coalesce_state[
                                distributed.group.WORLD]))
                        inside = [tensor_identity(tensor) for tensor in tensors]
                    cm.wait()
                assert mode == "coalesced_async" or all(handle is None for handle in handles)
            assert distributed.all_reduce is original_reduce
            assert buffers._coalescing_manager is original_coalescing
            expected = [torch.tensor([3.0, 5.0]), torch.tensor([7.0, 9.0])]
            assert all(torch.equal(tensor, value) for tensor, value in zip(tensors, expected))
            after = [tensor_identity(tensor) for tensor in tensors]
            capture.finish()
            matches = [record["output_identity"] == value
                       for record, value in zip(capture.records, after)]
            inputs_exact = []
            for record, identity in zip(capture.records, before):
                payload = torch.load(record["path"], map_location="cpu", weights_only=False)
                inputs_exact.append(tensor_identity(payload["input"]) == identity
                                    and record["input_identity"] == identity)
                assert payload["members"] == [0, 1] and payload["op"] == "SUM"
                assert "input" in payload and "output" not in payload
            assert len(capture.records) == 2 and all(inputs_exact)
            if mode != "direct_sync":
                assert queued == [1, 2] and inside == before
            observations.append({"rank": rank, "mode": mode, "records": len(capture.records),
                "queued_counts": queued, "before": before, "inside_native_context": inside,
                "completed_native_outputs": after, "recorded_outputs": [
                    row["output_identity"] for row in capture.records],
                "completed_native_arithmetic_exact": True, "captured_outputs_exact": matches,
                "original_send_operands_exact": inputs_exact, "native_functions_restored": True,
                "passed": all(matches)})
        report = {"rank": rank, "cases": observations,
                  "passed": all(row["passed"] for row in observations)}
        with (directory / f"rank{rank}.json").open("x") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    finally:
        distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--temporary-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    import torch
    from torch.multiprocessing import spawn

    options.temporary_directory.mkdir(parents=True, exist_ok=False)
    spawn(rank_probe, args=(options.target_source.resolve(), options.temporary_directory.resolve()),
          nprocs=2, join=True)
    observations = [json.loads((options.temporary_directory / f"rank{rank}.json").read_text())
                    for rank in range(2)]
    root = Path(__file__).resolve().parents[3]
    paths = [Path(__file__), root / "tests/integration/megatron_fidelity/dense_reduction_replay.py",
        root / "tests/integration/megatron_fidelity/target_reduction_capture.py",
        options.target_source / "megatron/core/distributed/param_and_grad_buffer.py",
        Path(torch.__file__).parent / "distributed/distributed_c10d.py"]
    passed = all(row["passed"] for row in observations)
    report = {"execution_completed": True, "passed": passed, "python": sys.version,
        "torch": torch.__version__, "command": list(sys.argv), "observations": observations,
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "scope": "Actual target-imported native coalescing manager, completion adapter, existing operand format and Gloo2 SUM. "
                 "GPU NCCL, target training operands and timing are unqualified."}
    with options.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print("TARGET_COALESCED_REDUCTION_CAPTURE", "PASS" if passed else "FAIL", flush=True)
    if not passed:
        raise AssertionError("Recorded coalesced outputs differ from completed native reductions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
