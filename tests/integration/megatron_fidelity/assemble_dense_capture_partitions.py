"""Assemble completed Dense partitions into the existing strict control report."""

import argparse
import hashlib
import json
from pathlib import Path

from run_dense_capture_partition import partition


def assemble(prepared, reports):
    """Preserve every command while requiring the prepared worker and capture matrix."""
    count = len(reports)
    if {report["worker_index"] for report in reports} != set(range(count)):
        raise ValueError("Dense partition reports have missing or duplicate workers")
    devices = [report["nvidia_smi"] for report in reports]
    if len(set(devices)) != count or any(text.count("UUID:") != 1 for text in devices):
        raise ValueError("Dense partitions must use distinct singleton GPUs")
    commands = []
    for report in sorted(reports, key=lambda row: row["worker_index"]):
        if (not report.get("execution_completed") or not report.get("strict_work_qualified")
                or report["worker_count"] != count):
            raise ValueError("Dense partition has not completed strict work")
        for field in ("source", "repetitions", "warmup_steps", "measured_steps", "strict_reductions"):
            if report[field] != prepared[field]:
                raise ValueError("Dense partition differs from the prepared plan: " + field)
        expected = partition(prepared, report["worker_index"], count)
        observed = report["commands"]
        if len(observed) != len(expected):
            raise ValueError("Dense partition has missing or unexpected commands")
        for actual, planned in zip(observed, expected):
            if any(actual[field] != planned[field]
                   for field in ("tag", "command", "rank", "repetition", "mode")):
                raise ValueError("Dense capture differs from its prepared command")
            conservation = actual["compute_conservation"]
            optimizer = [row for row in conservation["observations"]
                         if row["name"] == "optimizer_step"]
            if (actual["returncode"] != 0 or not actual["results"]["qualified_work"]
                    or not conservation["execution_completed"]
                    or not conservation["compute_conserved"]
                    or len(optimizer) != prepared["measured_steps"]):
                raise ValueError("Dense capture lacks strict work or compute conservation")
        commands.extend(observed)
    result = {field: prepared[field] for field in (
        "scope", "source", "repetitions", "warmup_steps", "measured_steps", "strict_reductions")}
    result.update(commands=sorted(commands, key=lambda row: (row["repetition"], row["rank"])),
                  execution_completed=True, strict_work_qualified=True,
                  worker_count=count,
                  workers=[{field: report[field] for field in
                            ("worker_index", "worker_count", "python", "nvidia_smi", "scratch_directory")}
                           for report in sorted(reports, key=lambda row: row["worker_index"])],
                  scope="Complete strict CMD-on Dense controls; native compute and step accuracy require separate comparisons.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-report", type=Path, required=True)
    parser.add_argument("--partition-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    prepared = json.loads(options.prepared_report.read_text())
    reports = [json.loads(path.read_text()) for path in options.partition_reports]
    result = assemble(prepared, reports)
    paths = [options.prepared_report, *options.partition_reports]
    result["inputs_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in paths}
    with options.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print("DENSE_PARTITIONS_ASSEMBLED", result["worker_count"], len(result["commands"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
