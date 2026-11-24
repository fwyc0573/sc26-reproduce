"""Measure strict and timed Qwen overlap reduction replay on asymmetric CPU operands."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from dense_reduction_replay import DenseReductionCapture, simple_ring_sum
from qualify_target_qwen_operands import qualify_reductions
from target_qwen_fake_work import OperandReplay
from target_qwen_parallel_replay import _TimedReductionReplay
from target_timing_cases import get_case


def overlap_fixture(directory, case):
    """Retain PP=2 stage-local dense/expert buckets and both FP32 scalar shapes."""
    if (case.world, case.tp, case.pp, case.ep) != (8, 1, 2, 2):
        raise ValueError("This CPU fixture measures the eight-rank TP=1/PP=2/EP=2 topology")
    directory = Path(directory)
    ranks = []
    for rank in range(case.world):
        stage = rank // 4
        dense = list(range(stage * 4, stage * 4 + 4))
        expert = dense[rank % 2::2]
        layout = []
        for kind, members, count, numel in (("dense", dense, 2 if stage == 0 else 1, 33),
                                            ("expert", expert, 1, 5)):
            for bucket in range(count):
                layout.append({"buffer_kind": kind, "buffer_index": 0, "chunk_index": 0,
                    "param_dtype": "torch.bfloat16", "grad_dtype": "torch.float32",
                    "bucket_id": bucket, "bucket_offset": bucket * numel, "bucket_numel": numel,
                    "bucket_numel_unpadded": numel, "param_count": 1,
                    "parameters": [f"stage{stage}.{kind}.weight{bucket}"], "group_ranks": members})
        ranks.append({"rank": rank, "report": str(directory / f"rank{rank}.json"),
            "report_sha256": "a" * 64, "bucket_layout": layout})
    business = {"case": case.name, "execution_completed": True,
        "qualified_native_operands": True, "ranks": ranks}
    reduction_directory = directory / "samples/audit/reductions"
    ring = {"native_input_directory": str(reduction_directory),
        "parameters": {"protocol": "SIMPLE", "channels": 2, "chunk_elements": 4,
                       "minimum_chunk_elements": 1},
        "groups": [{"members": list(range(start, start + 4)), "cycle": [0, 1, 3, 2]}
                   for start in (0, 4)]}
    audits = {rank: {"steps": []} for rank in range(case.world)}
    calls = {}
    for step in range(2):
        for rank in range(case.world):
            capture = DenseReductionCapture(reduction_directory, rank, step)
            capture.ddp_bucket_by_tensor = {}
            calls[rank, step] = []

            def retain(value, expected, members, metadata=None):
                local = value.clone()
                capture.ddp_bucket_by_tensor = {id(local): metadata} if metadata is not None else {}
                calls[rank, step].append((value.clone(), expected.clone(), members, metadata))
                capture.all_reduce(local, "SUM", members, lambda: local.copy_(expected))

            for metadata in ranks[rank]["bucket_layout"]:
                members = metadata["group_ranks"]
                inputs = [torch.full((metadata["bucket_numel"],), value + step + metadata["bucket_id"])
                          for value in ([1e20, -1e20, 3.0, 4.0] if len(members) == 4 else [2.5, 3.5])]
                if len(members) == 4:
                    expected = simple_ring_sum(inputs, dict(ring["parameters"], cycle=[0, 1, 3, 2]))
                else:
                    expected = inputs[0] + inputs[1]
                retain(inputs[members.index(rank)], expected, members, metadata)
            members = list(range(rank // 4 * 4, rank // 4 * 4 + 4))
            for shape in (1, 2):
                inputs = [torch.tensor([value, value / 2][:shape], dtype=torch.float32)
                          for value in (1e20, -1e20, 3.14, 2.71)]
                expected = ((inputs[0] + inputs[1]) + inputs[2]) + inputs[3]
                retain(inputs[members.index(rank)], expected, members)
            inputs = [torch.tensor([float(peer + step + 1)]) for peer in range(case.world)]
            expected = sum(inputs[1:], inputs[0])
            retain(inputs[rank], expected, list(range(case.world)))
            audits[rank]["steps"].append({"native_reduction_inputs": str(capture.finish())})
    return business, audits, ring, calls


def probe(directory, case):
    business, audits, ring, calls = overlap_fixture(directory, case)
    checks = []
    scalar = qualify_reductions(audits, directory, 8, ring, checks,
        overlap_case=case, native_business=business)
    qualification = {"scalar_schedule": scalar, "ring_schedule": ring}
    results = []
    for (rank, step), records in calls.items():
        layout = case.bucket_layout(rank, business)
        for mode in ("operand", "timed"):
            tensors = [value.clone() for value, _, _, _ in records]
            binding = {id(tensor): metadata for tensor, (_, _, _, metadata) in zip(tensors, records, strict=True)
                       if metadata is not None}
            if mode == "operand":
                replay = OperandReplay(directory, rank, step, case=case, native=directory,
                    qualification=qualification, business=business)
                replay.ddp_bucket_by_tensor = binding
            else:
                replay = _TimedReductionReplay(directory / "samples/audit/reductions", rank, step,
                    qualification, bucket_layout=layout, bucket_by_tensor=binding)
            sends = []
            for tensor, (value, expected, members, _) in zip(tensors, records, strict=True):
                if mode == "operand":
                    def original():
                        sends.append(torch.equal(tensor, value))
                        # The original transport may mutate the source after its clone was saved.
                        tensor.fill_(-123)
                        return "sent"
                    with patch.object(torch.distributed, "get_backend", return_value="fake"):
                        if replay.all_reduce(tensor, "SUM", members, original) != "sent":
                            raise ValueError("Strict replay dropped the original transport result")
                else:
                    plan = replay.capture_local(tensor, "SUM", members)
                    replay.write_output(tensor, plan)
                if not torch.equal(tensor, expected):
                    raise ValueError("CPU Qwen replay output differs from captured arithmetic")
            finished = replay.finish()
            measured = replay.replay.results if mode == "operand" else finished
            metadata = [row["ddp_bucket_metadata"] for row in measured if row.get("ddp_bucket_metadata") is not None]
            exact = (len(measured) == len(records) and metadata == layout
                     and all(row["local_input_exact"] and row["output_exact"] for row in measured)
                     and (mode != "operand" or len(sends) == len(records) and all(sends)))
            results.append({"mode": mode, "rank": rank, "step": step, "passed": exact,
                "collectives": len(measured), "buckets": len(metadata), "checks": measured})
            if not exact:
                raise ValueError("CPU Qwen replay bucket binding or original sends differ")
    return {"passed": bool(results) and all(row["passed"] for row in results), "execution_completed": True,
        "case": case.name, "cases": results, "scalar_groups": scalar["groups"],
        "qualified_reductions": len(checks), "bucket_counts": {str(row["rank"]): len(row["bucket_layout"])
                                                               for row in business["ranks"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(1)
    options.directory.mkdir(parents=True, exist_ok=False)
    report = probe(options.directory, get_case(options.case))
    with options.output.open("x") as output:
        json.dump(report, output, indent=2)
    print("TARGET_QWEN_OVERLAP_REPLAY_CPU", report["passed"], len(report["cases"]),
          "scalar_groups", len(report["scalar_groups"]), "reductions", report["qualified_reductions"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
