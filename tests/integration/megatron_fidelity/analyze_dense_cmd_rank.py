"""Analyze a completed Dense rank's controls with GPU activity from the same CMD."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sqlite3

from analyze_nsys_launches import analyze
from analyze_old_dense_controls import difference, summarize_step, trace_totals


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--native-activity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    controls = json.loads(options.controls.read_text())
    native = json.loads(options.native_activity.read_text())
    assert controls["execution_completed"] and controls["strict_work_qualified"]
    assert native["execution_completed"] and native["qualified_activity"]
    assert (controls["repetitions"], controls["warmup_steps"], controls["measured_steps"]) == (3, 5, 10)
    references = {(row["repetition"], row["ordinal"]): row for row in native["samples"] if row["rank"] == controls["rank"]}
    assert len(references) == 30
    runs = [row for row in controls["commands"] if row["mode"] == "on_nvtx"]
    assert {row["repetition"] for row in runs} == set(range(3)) and len(runs) == 3
    results = []
    inputs = [options.controls, options.native_activity, Path(__file__),
        Path(__file__).with_name("analyze_nsys_launches.py"), Path(__file__).with_name("analyze_old_dense_controls.py")]
    for run in runs:
        assert run["returncode"] == run["export_returncode"] == 0 and run["results"]["qualified_work"]
        command = run["command"]
        capture_path = Path(command[command.index("--output") + 1])
        assert sha256(capture_path) == run["capture_sha256"]
        capture = json.loads(capture_path.read_text())
        assert len(capture["samples"]) == 15
        database = options.controls.parent / (run["tag"] + ".sqlite")
        with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as connection:
            projection = analyze(connection, "dense_fake_sample")
        steps = {}
        for step in projection["steps"]:
            fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
            assert int(fields["rank"]) == controls["rank"]
            ordinal = int(fields["sample"])
            assert ordinal not in steps
            steps[ordinal] = step
        assert set(steps) == set(range(15))
        for sample in capture["samples"]:
            ordinal = sample["ordinal"]
            assert sample["measured"] == (ordinal >= 5)
            if not sample["measured"]:
                continue
            gpu = summarize_step(steps[ordinal], sample["trace_records"])
            assert gpu["qualified"] and gpu["unknown_activity_count"] == gpu["unclassified_compute_count"] == 0
            trace = trace_totals(sample["trace_records"])
            actual = references[run["repetition"], ordinal]
            comparisons = {}
            for phase in ("total", "forward", "backward", "optimizer"):
                fake_elapsed = trace["total_ms"] if phase == "total" else trace["phases_ms"][phase]
                native_elapsed = actual["trace"]["total_ms"] if phase == "total" else actual["trace"]["phases_ms"][phase]
                fake_active = gpu["compute"]["active_ms"] if phase == "total" else gpu["phases"][phase]["active_ms"]
                native_active = actual["activity"]["compute"]["active_ms"] if phase == "total" else actual["activity"]["phases"][phase]["active_ms"]
                comparisons[phase] = {"coarse_elapsed": difference(fake_elapsed, native_elapsed),
                    "compute_active": difference(fake_active, native_active)}
            results.append({"repetition": run["repetition"], "ordinal": ordinal,
                "trace": trace, "gpu": gpu, "comparisons": comparisons})
        inputs.extend((capture_path, database))
        print("DENSE_RANK_SAME_CMD_ANALYZED", controls["rank"], run["repetition"], flush=True)
    assert len(results) == 30
    summaries = []
    for repetition in range(3):
        rows = [row for row in results if row["repetition"] == repetition]
        for phase in ("total", "forward", "backward", "optimizer"):
            row = {"repetition": repetition, "phase": phase}
            for metric in ("coarse_elapsed", "compute_active"):
                values = [item["comparisons"][phase][metric] for item in rows]
                row[metric] = difference(median(item["predicted_ms"] for item in values),
                                         median(item["actual_ms"] for item in values))
            summaries.append(row)
    aggregate = []
    for phase in ("total", "forward", "backward", "optimizer"):
        row = {"phase": phase}
        for metric in ("coarse_elapsed", "compute_active"):
            values = [item[metric] for item in summaries if item["phase"] == phase]
            row[metric] = difference(median(item["predicted_ms"] for item in values),
                                     median(item["actual_ms"] for item in values))
        aggregate.append(row)
    observer_wall = []
    for repetition in range(3):
        values = {}
        for mode in ("off", "on"):
            run = next(row for row in controls["commands"] if row["repetition"] == repetition and row["mode"] == mode)
            assert run["returncode"] == 0 and run["results"]["qualified_work"]
            values[mode] = run["results"]["wall_median_ms"]
        observer_wall.append({"repetition": repetition, "on_vs_off": difference(values["on"], values["off"]),
                              "scope": "Wall includes strict replay I/O; this alone cannot isolate compute observer overhead."})
    report = {"execution_completed": True, "rank": controls["rank"], "rank_complete": True,
        "repetitions": 3, "measured_samples": 30, "samples": results, "summaries": summaries,
        "aggregate": aggregate, "observer_wall": observer_wall,
        "inputs_sha256": {str(path): sha256(path) for path in inputs}, "formal_acceptance_passed": False,
        "scope": "One completed rank's same-CMD GPU activity and raw coarse elapsed comparisons. "
                 "Other ranks, observer perturbation, communication/waits, unperturbed step and "
                 "simulator acceptance remain separate. No scalar deduction or ordinary launch-gap removal."}
    with options.output.open("x") as output:
        json.dump(report, output, indent=2)
    report.pop("samples")
    report["cloud_report"] = str(options.output)
    report["cloud_report_sha256"] = sha256(options.output)
    with options.local_report.open("x") as output:
        json.dump(report, output, indent=2)
    print("DENSE_RANK_SAME_CMD_COMPLETE", controls["rank"], len(results), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
