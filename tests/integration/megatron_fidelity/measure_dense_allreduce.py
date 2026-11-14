"""Measure matched Dense all-reduce payloads independently of model arrival waits."""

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


def read_cases(path):
    cases = json.loads(path.read_text())
    if cases["group_size"] != 2 or not cases["cases"]:
        raise ValueError("The retained Dense workload requires two-rank all-reduce cases")
    for case in cases["cases"]:
        dtype = getattr(torch, case["tensor_dtype"].removeprefix("torch."))
        if not isinstance(dtype, torch.dtype) or not case["tensor_shape"]:
            raise ValueError("Each measured case requires an explicit tensor dtype and shape")
        elements = math.prod(case["tensor_shape"])
        if elements <= 0 or elements * torch.empty((), dtype=dtype).element_size() != case["data_size_bytes"]:
            raise ValueError("Measured payload bytes differ from the qualified tensor metadata")
    return cases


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
        raise ValueError("Physical all-reduce group differs from the prepared cases")
    options.output_directory.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Independent synchronized all-reduce event spans; residual arrival/launch waits remain observable.",
        "rank": rank, "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "nccl": torch.cuda.nccl.version(), "device": torch.cuda.get_device_name(local_rank),
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,pci.bus_id", "--format=csv"], text=True),
        "topology": subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
        "cases_path": str(options.cases), "warmup_steps": options.warmup_steps,
        "measured_steps": options.measured_steps, "repetitions": options.repetitions,
        "started_at": datetime.now(timezone.utc).isoformat(), "cases": [], "execution_completed": False}
    for case in cases["cases"]:
        tensor = torch.empty(math.prod(case["tensor_shape"]),
                             dtype=getattr(torch, case["tensor_dtype"].removeprefix("torch.")), device="cuda")
        samples = []
        for repetition in range(options.repetitions):
            for ordinal in range(options.warmup_steps + options.measured_steps):
                tensor.fill_(rank + 1)
                torch.cuda.synchronize()
                distributed.barrier(device_ids=[local_rank])
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                host_start = time.perf_counter()
                distributed.all_reduce(tensor)
                stop.record()
                stop.synchronize()
                host_ms = (time.perf_counter() - host_start) * 1000
                event_ms = start.elapsed_time(stop)
                expected = cases["group_size"] * (cases["group_size"] + 1) // 2
                endpoints = tensor[[0, tensor.numel() - 1]].cpu().tolist()
                if endpoints != [expected, expected] or not math.isfinite(event_ms) or event_ms <= 0:
                    raise ValueError("Measured all-reduce endpoints or elapsed time are invalid")
                samples.append({"repetition": repetition, "ordinal": ordinal,
                    "measured": ordinal >= options.warmup_steps, "event_ms": event_ms,
                    "host_ms": host_ms, "endpoint_values": endpoints})
        report["cases"].append(dict(case, samples=samples))
        del tensor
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
            key = f"allreduce|{case['domain_dim']}|{cases['group_size']}|{case['data_size_bytes']}"
            table[key] = duration
            results.append(dict(case, repetitions=repetitions, duration_ms=duration, table_key=key))
        with (options.output_directory / "summary.json").open("x") as output:
            output.write(json.dumps({"execution_completed": True, "cases": results,
                "profile_table": table, "rank_reports": [str(options.output_directory / f"rank{r}.json")
                                                          for r in range(cases["group_size"])]}, indent=2) + "\n")
        print("DENSE_ALLREDUCE_MEASURED", json.dumps(table), flush=True)
    distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
