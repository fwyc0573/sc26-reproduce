"""Exercise native reductions with the target Dense group sizes and rank-local ordering."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing

from dense_reduction_replay import DenseReductionCapture
from qualify_target_dense_operands import input_identity, peer_collective, reduction_identity


def worker(rank, directory, target):
    sys.path.insert(0, str(target))
    from megatron.training.utils.common_utils import logical_and_across_model_parallel_group

    distributed.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=4)
    groups = {tuple(members): distributed.new_group(members, backend="gloo")
              for members in ([2], [3], [0, 1], [2, 3], [0, 2], [1, 3])}
    capture = DenseReductionCapture(directory / "operands", rank, 0)
    original = distributed.all_reduce

    def all_reduce(tensor, op=distributed.ReduceOp.SUM, group=None, async_op=False):
        assert not async_op
        selected = distributed.group.WORLD if group is None else group
        return capture.all_reduce(tensor, str(op).split(".")[-1],
            distributed.get_process_group_ranks(selected),
            lambda: original(tensor, op=op, group=selected))

    try:
        with patch.object(distributed, "all_reduce", all_reduce):
            if rank >= 2:
                value = torch.tensor([rank + 1.0, -0.0, 0.0])
                all_reduce(value, distributed.ReduceOp.MAX, groups[(rank,)])
                all_reduce(value, distributed.ReduceOp.SUM, groups[(rank,)])
            dp = groups[(0, 1) if rank < 2 else (2, 3)]
            pp = groups[(0, 2) if rank % 2 == 0 else (1, 3)]
            all_reduce(torch.tensor([rank + 1.0, -rank, -0.0], dtype=torch.float16), group=dp)
            all_reduce(torch.tensor([[rank + 1.0, 0.0, -rank]], dtype=torch.float16), group=pp)
            all_reduce(torch.tensor([rank % 2], dtype=torch.int32))
            with patch.object(torch.cuda, "current_device", lambda: "cpu"):
                successful = logical_and_across_model_parallel_group(rank != 0, group=pp)
            assert successful == (rank % 2 == 1)
            if rank >= 2:
                all_reduce(torch.tensor([float(rank), 1.0]), group=dp)
        capture.finish()
    finally:
        distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.directory.mkdir(parents=True, exist_ok=False)
    multiprocessing.spawn(worker, args=(options.directory.resolve(), options.target_source.resolve()), nprocs=4, join=True)
    records = {rank: json.loads((options.directory / "operands" / f"rank{rank}/step0/collectives.json").read_text())["records"]
               for rank in range(4)}
    report = {"scope": "Native Gloo4 reductions with observed Dense group sizes, asymmetric singleton loss calls and native success helper. CUDA allocation is replaced with CPU allocation only; no GPU/fake/timing acceptance.",
              "execution_completed": True, "passed": True, "native_rank_records": records, "checks": [], "errors": []}
    for rank, rows in records.items():
        for ordinal, row in enumerate(rows):
            if rank != min(row["members"]):
                continue
            try:
                peers = [peer_collective(rows, ordinal, records[member]) for member in row["members"]]
                if any(any(peer[key] != row[key] for key in ("step", "members", "op")) for peer in peers):
                    raise ValueError("Peer rank-local ordinal identifies another native collective")
                payloads = [torch.load(peer["path"], mmap=True, map_location="cpu", weights_only=True) for peer in peers]
                inputs = [payload["input"] for payload in payloads]
                if any(input_identity(value, 2) != peer["input_identity"]
                       for value, peer in zip(inputs, peers, strict=True)):
                    raise ValueError("Native original input changed")
                output = reduction_identity(inputs, row["op"], 2)
                if any(any(output[key] != peer["output_identity"][key] for key in output) for peer in peers):
                    raise ValueError("Input-only reduction differs from a completed native output")
                report["checks"].append({"rank": rank, "ordinal": ordinal, "members": row["members"], "op": row["op"],
                    "peer_ordinals": [peer["ordinal"] for peer in peers], "original_inputs_and_completed_outputs_exact": True})
            except (ValueError, IndexError) as error:
                report["passed"] = False
                report["errors"].append({"rank": rank, "ordinal": ordinal, "members": row["members"], "op": row["op"], "error": str(error)})
    with options.output.open("x") as output:
        json.dump(report, output, indent=2)
    print("TARGET_NATIVE_REDUCTION_GROUPS", len(report["checks"]), "errors", len(report["errors"]), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
