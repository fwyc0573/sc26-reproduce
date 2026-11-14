"""Use independent all-reduce points in the existing Dense simulation entry."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import simulate_trace_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allreduce-measurements", type=Path, required=True)
    options, remaining = parser.parse_known_args()
    measured = json.loads(options.allreduce_measurements.read_text())
    peers = measured["rank_evidence"]
    if (not measured["execution_completed"] or len(peers) != 2
            or {peer["rank"] for peer in peers} != {0, 1}
            or not all(peer["execution_completed"] for peer in peers)):
        raise ValueError("Complete independent two-rank all-reduce measurements are required")
    points = []
    expected = sum(peer["rank"] + 1 for peer in peers)
    for index, case in enumerate(measured["cases"]):
        if case["table_key"] != f"allreduce|{case['domain_dim']}|2|{case['data_size_bytes']}":
            raise ValueError("Measured all-reduce table key differs from its payload")
        medians = []
        for repetition in range(peers[0]["repetitions"]):
            values = []
            for ordinal in range(peers[0]["warmup_steps"],
                                 peers[0]["warmup_steps"] + peers[0]["measured_steps"]):
                samples = [next(sample for sample in peer["cases"][index]["samples"]
                                if sample["repetition"] == repetition and sample["ordinal"] == ordinal)
                           for peer in peers]
                if any(not row["measured"] or row["endpoint_values"] != [expected, expected] for row in samples):
                    raise ValueError("Independent all-reduce sample is incomplete or invalid")
                values.append(max(row["event_ms"] for row in samples))
            medians.append(statistics.median(values))
        duration = statistics.median(medians)
        if duration != case["duration_ms"] or measured["profile_table"][case["table_key"]] != duration:
            raise ValueError("Measured duration does not match the retained independent samples")
        points.append({"data_size_bytes": case["data_size_bytes"], "duration_ms": duration,
                       "source_case": case["name"], "per_repetition_ms": medians})
    database = simulate_trace_step.nccl_comm.NCCL_COMM_DB
    table_kind, collective = simulate_trace_step.nccl_comm.get_across_comm_type_and_comm_func([0, 1], "allreduce")
    table = database[table_kind][collective][2]
    for point in points:
        point["original_predicted_ms"] = simulate_trace_step.nccl_comm.get_comm_op_exc_time(
            [0, 1], point["data_size_bytes"], "allreduce")
    for point in points:
        table[point["data_size_bytes"]] = point["duration_ms"] * 1000
    simulate_trace_step.nccl_comm._comm_time_cache.clear()
    for point in points:
        observed = simulate_trace_step.nccl_comm.get_comm_op_exc_time([0, 1], point["data_size_bytes"], "allreduce")
        if observed != round(point["duration_ms"], 2):
            raise ValueError("The analytical backend did not consume the independent all-reduce point")
    sys.argv = [str(Path(simulate_trace_step.__file__))] + remaining
    result = simulate_trace_step.main()
    report_path = Path(remaining[remaining.index("--report") + 1])
    report = json.loads(report_path.read_text())
    report["allreduce_measurements"] = {"path": str(options.allreduce_measurements.resolve()),
        "sha256": hashlib.sha256(options.allreduce_measurements.read_bytes()).hexdigest(), "points": points,
        "analytical_table_kind": table_kind, "analytical_collective": collective,
        "scope": "Only independently measured intra-node two-rank all-reduce costs change; other communication costs retain the original analytical table."}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
