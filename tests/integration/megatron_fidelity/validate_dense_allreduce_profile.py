"""Validate analytical Dense all-reduce predictions against independent H800 samples."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "megatron-sim-engine"))
from src.core.comm_sim import nccl_comm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--local-size", type=int, required=True)
    parser.add_argument("--relative-tolerance", type=float, required=True)
    parser.add_argument("--report", type=Path, required=True)
    options = parser.parse_args()
    measured = json.loads(options.measurements.read_text())
    peers = measured["rank_evidence"]
    if (not measured["execution_completed"] or {peer["rank"] for peer in peers} != {0, 1}
            or len(peers) != 2 or any(not peer["execution_completed"] for peer in peers)):
        raise ValueError("Complete independent two-rank all-reduce measurements are required")
    nccl_comm.set_gpus_per_machine(options.local_size)
    nccl_comm.clear_comm_cache()
    checks = []
    for index, case in enumerate(measured["cases"]):
        repetitions = []
        for repetition in range(peers[0]["repetitions"]):
            times = []
            for ordinal in range(peers[0]["warmup_steps"],
                                 peers[0]["warmup_steps"] + peers[0]["measured_steps"]):
                samples = [next(row for row in peer["cases"][index]["samples"]
                                if row["repetition"] == repetition and row["ordinal"] == ordinal)
                           for peer in peers]
                if any(not row["measured"] or row["endpoint_values"] != [3, 3] for row in samples):
                    raise ValueError("Independent all-reduce sample is incomplete or invalid")
                times.append(max(row["event_ms"] for row in samples))
            repetitions.append(statistics.median(times))
        actual = statistics.median(repetitions)
        if (actual != case["duration_ms"]
                or measured["profile_table"][case["table_key"]] != actual):
            raise ValueError("Published all-reduce median differs from independent samples")
        predicted = float(nccl_comm.get_comm_op_exc_time(case["native_members"], case["data_size_bytes"], "allreduce"))
        absolute = abs(predicted - actual)
        relative = absolute / actual if actual else None
        checks.append({"case": case["name"], "members": case["native_members"],
            "data_size_bytes": case["data_size_bytes"], "predicted_ms": predicted,
            "actual_ms": actual, "absolute_error_ms": absolute,
            "relative_error_percent": relative * 100 if relative is not None else None,
            "table_kind": nccl_comm.get_across_comm_type_and_comm_func(case["native_members"], "allreduce")[0],
            "per_repetition_actual_ms": repetitions,
            "passed": relative is not None and relative <= options.relative_tolerance})
    report = {"execution_completed": True, "passed": all(row["passed"] for row in checks),
        "scope": "Independent all-reduce profile verification only; no compute, overlap or migration acceptance.",
        "python": sys.version, "measurements": str(options.measurements.resolve()),
        "local_size": options.local_size, "relative_tolerance": options.relative_tolerance,
        "checks": checks, "source_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (options.measurements, Path(__file__), Path(nccl_comm.__file__))}}
    with options.report.open("x") as output:
        json.dump(report, output, indent=2)
    print("DENSE_ALLREDUCE_PROFILE", report["passed"], [(row["case"], row["relative_error_percent"]) for row in checks])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
