"""Measure matched two-rank all-reduce or broadcast payloads without model arrival waits."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import torch.distributed as distributed


def case_comm_func(case):
    comm_func = case.get("comm_func", "all_reduce")
    if comm_func == "allreduce":
        comm_func = "all_reduce"
    if comm_func not in ("all_reduce", "broadcast"):
        raise ValueError("Only all-reduce and broadcast measurement cases are supported")
    return comm_func


def read_cases(path):
    cases = json.loads(path.read_text())
    if type(cases["group_size"]) is not int or cases["group_size"] != 2 or not cases["cases"]:
        raise ValueError("The retained measurement workload requires two-rank collective cases")
    for case in cases["cases"]:
        comm_func = case_comm_func(case)
        dtype_name = case.get("tensor_dtype")
        if not isinstance(dtype_name, str):
            raise ValueError("Each measured case requires an explicit tensor dtype and shape")
        dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
        shape = case["tensor_shape"]
        if (not isinstance(dtype, torch.dtype) or not isinstance(shape, list) or not shape
                or any(type(dimension) is not int or dimension <= 0 for dimension in shape)):
            raise ValueError("Each measured case requires an explicit tensor dtype and shape")
        elements = math.prod(shape)
        if (type(case["data_size_bytes"]) is not int
                or elements * torch.empty((), dtype=dtype).element_size() != case["data_size_bytes"]):
            raise ValueError("Measured payload bytes differ from the qualified tensor metadata")
        if comm_func == "broadcast":
            source_rank = case.get("source_rank")
            if type(source_rank) is not int or not 0 <= source_rank < cases["group_size"]:
                raise ValueError("Broadcast source rank must be an integer within the measured group")
    return cases


def measure_case(case, rank, local_rank, group_size, warmup_steps, measured_steps, repetitions):
    comm_func = case_comm_func(case)
    dtype = getattr(torch, case["tensor_dtype"].removeprefix("torch."))
    shape = case["tensor_shape"] if comm_func == "broadcast" else math.prod(case["tensor_shape"])
    tensor = torch.empty(shape, dtype=dtype, device="cuda")
    samples = []
    for repetition in range(repetitions):
        for ordinal in range(warmup_steps + measured_steps):
            if comm_func == "broadcast" and dtype == torch.bool:
                tensor.fill_(rank == case["source_rank"])
            else:
                tensor.fill_(rank + 1)
            torch.cuda.synchronize()
            distributed.barrier(device_ids=[local_rank])
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            host_start = time.perf_counter()
            if comm_func == "broadcast":
                distributed.broadcast(tensor, src=case["source_rank"])
            else:
                distributed.all_reduce(tensor)
            stop.record()
            stop.synchronize()
            host_ms = (time.perf_counter() - host_start) * 1000
            event_ms = start.elapsed_time(stop)
            if comm_func == "broadcast":
                expected = True if dtype == torch.bool else case["source_rank"] + 1
            else:
                expected = group_size * (group_size + 1) // 2
            endpoints = tensor.reshape(-1)[[0, tensor.numel() - 1]].cpu().tolist()
            if (endpoints != [expected, expected] or not math.isfinite(event_ms) or event_ms <= 0
                    or (comm_func == "broadcast" and not tensor.eq(expected).all().item())):
                raise ValueError(f"Measured {comm_func} endpoints, values or elapsed time are invalid")
            samples.append({"repetition": repetition, "ordinal": ordinal,
                "measured": ordinal >= warmup_steps, "event_ms": event_ms,
                "host_ms": host_ms, "endpoint_values": endpoints})
    return dict(case, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--measured-steps", type=int, required=True)
    parser.add_argument("--repetitions", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cases = read_cases(options.cases)
    if min(options.warmup_steps, options.measured_steps, options.repetitions) <= 0:
        raise ValueError("Explicit positive warmup, measurement and repetition counts are required")
    if options.dry_run:
        print(json.dumps({"cases": cases, "python": sys.version, "torch": torch.__version__}, indent=2))
        return 0
    options.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    distributed.init_process_group("nccl")
    if distributed.get_world_size() != cases["group_size"]:
        raise ValueError("Physical collective group differs from the prepared cases")
    options.output_directory.mkdir(parents=True, exist_ok=True)
    collectives = sorted({case_comm_func(case).replace("all_reduce", "all-reduce") for case in cases["cases"]})
    report = {"scope": f"Independent synchronized {'/'.join(collectives)} event spans; residual arrival/launch waits remain observable.",
        "rank": rank, "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "nccl": torch.cuda.nccl.version(), "device": torch.cuda.get_device_name(local_rank),
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,pci.bus_id", "--format=csv"], text=True),
        "topology": subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
        "cases_path": str(options.cases), "warmup_steps": options.warmup_steps,
        "measured_steps": options.measured_steps, "repetitions": options.repetitions,
        "started_at": datetime.now(timezone.utc).isoformat(), "cases": [], "execution_completed": False}
    for case in cases["cases"]:
        report["cases"].append(measure_case(case, rank, local_rank, cases["group_size"],
            options.warmup_steps, options.measured_steps, options.repetitions))
    report["execution_completed"] = True
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    with (options.output_directory / f"rank{rank}.json").open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    peers = [None] * cases["group_size"]
    distributed.all_gather_object(peers, report)
    if rank == 0:
        results = []
        table = {}
        for case_index, case in enumerate(cases["cases"]):
            repetitions = []
            for repetition in range(options.repetitions):
                values = [max(peer["cases"][case_index]["samples"][repetition *
                          (options.warmup_steps + options.measured_steps) + ordinal]["event_ms"]
                              for peer in peers)
                          for ordinal in range(options.warmup_steps, options.warmup_steps + options.measured_steps)]
                repetitions.append({"repetition": repetition, "max_rank_event_ms": values,
                                    "median_ms": statistics.median(values)})
            duration = statistics.median(row["median_ms"] for row in repetitions)
            comm_func = case_comm_func(case).replace("all_reduce", "allreduce")
            key = f"{comm_func}|{case['domain_dim']}|{cases['group_size']}|{case['data_size_bytes']}"
            table[key] = duration
            results.append(dict(case, repetitions=repetitions, duration_ms=duration, table_key=key))
        with (options.output_directory / "summary.json").open("x") as output:
            output.write(json.dumps({"execution_completed": True, "cases": results,
                "profile_table": table, "rank_reports": [str(options.output_directory / f"rank{r}.json")
                                                          for r in range(cases["group_size"])]}, indent=2) + "\n")
        marker = "DENSE_ALLREDUCE_MEASURED" if collectives == ["all-reduce"] else "COLLECTIVES_MEASURED"
        print(marker, json.dumps(table), flush=True)
    distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
