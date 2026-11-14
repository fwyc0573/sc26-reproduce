"""Compare retained native and fake coarse CMD spans without declaring pure compute."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from analyze_old_dense_controls import difference, trace_totals
from build_active_compute_trace import trace_utils
from run_old_dense_native_controls import summarize_ranks


def native_samples(controls):
    """Require the accepted complete native CMD window and retain sub-operation costs."""
    if not controls.get("execution_completed"):
        raise ValueError("Native CMD execution is incomplete")
    warmup, measured, repetitions = (controls[name] for name in
        ("warmup_steps", "measured_steps", "repetitions"))
    runs = [row for row in controls["commands"] if row["mode"] == "on"]
    if len(runs) != repetitions or {row["repetition"] for row in runs} != set(range(repetitions)):
        raise ValueError("Native CMD repetitions are missing or duplicated")
    result = {}
    for run in runs:
        if run["returncode"] != 0:
            raise ValueError("Native CMD command failed")
        summarize_ranks(run["results"]["ranks"], warmup, measured)
        for rank in run["results"]["ranks"]:
            if not rank["cmd_timing_enabled"]:
                raise ValueError("Native CMD timer was disabled")
            for sample in rank["samples"][warmup:]:
                commands = sample["commands"]
                counts = Counter(row["name"] for row in commands)
                if counts["forward_step"] != 4 or counts["backward_step"] != 4 or counts["optimizer_step"] != 1:
                    raise ValueError("Native CMD sample has incomplete coarse operations")
                communication = []
                communication_commands = []
                for command in commands:
                    _, name, fields = trace_utils.parse_trace_line(command["trace"])
                    if name != command["name"] or fields["duration"] != command["duration_ms"]:
                        raise ValueError("Native CMD trace disagrees with its recorded duration")
                    if fields.get("group_kind") is not None:
                        communication_commands.append({"name": name, "duration_ms": fields["duration"],
                            "group_kind": fields["group_kind"], "op_semantics": fields.get("op_semantics")})
                    for text in fields["sub_operations"]:
                        subop = {key: trace_utils.parse_trace_value(value)
                                 for key, value in trace_utils.split_top_level_trace_fields(text)}
                        if subop.get("comm_func"):
                            communication.append(dict(parent=name, **subop))
                key = (run["repetition"], rank["rank"], sample["ordinal"])
                result[key] = {"wall_ms": sample["wall_ms"], "counts": dict(counts),
                    "trace": trace_totals([row["trace"] for row in commands]),
                    "communication_sub_operations": communication, "communication_commands": communication_commands}
    return result


def compare(native, fake, tolerance, required_modes=("on", "on_nvtx")):
    """Keep every sample and each repetition/rank/phase comparison independently."""
    if not fake.get("execution_completed") or not (
            fake.get("qualified_fake_activity") or fake.get("qualified_fake_work")):
        raise ValueError("Fake controls lack completed work qualification")
    references = native_samples(native)
    samples = []
    runs = defaultdict(list)
    identities = set()
    for run in fake["runs"]:
        if run["mode"] not in required_modes:
            continue
        for sample in run["samples"]:
            key = (run["repetition"], run["rank"], sample["ordinal"])
            identity = (run["mode"], *key)
            if identity in identities or key not in references:
                raise ValueError("Fake/native sample identity is duplicate or unmatched")
            identities.add(identity)
            actual = references[key]
            left, right = sample["trace"], actual["trace"]
            values = {}
            for phase in ("total", "forward", "backward", "optimizer"):
                predicted = left["total_ms"] if phase == "total" else left["phases_ms"][phase]
                measured = right["total_ms"] if phase == "total" else right["phases_ms"][phase]
                values[phase] = difference(predicted, measured)
            operations = {name: difference(left["operations_ms"].get(name, 0), right["operations_ms"].get(name, 0))
                          for name in sorted(left["operations_ms"].keys() | right["operations_ms"].keys())}
            row = {"mode": run["mode"], "repetition": key[0], "rank": key[1], "ordinal": key[2],
                "phases": values, "operations": operations, "native": actual}
            samples.append(row)
            runs[run["mode"], key[0], key[1]].append(row)
    expected = {(mode, *key) for mode in required_modes for key in references}
    if identities != expected:
        raise ValueError("Fake/native CMD coverage is incomplete")
    summaries = []
    for (mode, repetition, rank), rows in sorted(runs.items()):
        for phase in ("total", "forward", "backward", "optimizer"):
            values = [row["phases"][phase] for row in rows]
            summaries.append({"mode": mode, "repetition": repetition, "rank": rank, "phase": phase,
                **difference(median(row["predicted_ms"] for row in values),
                             median(row["actual_ms"] for row in values)),
                "max_sample_relative_difference_percent": max(row["relative_difference_percent"] for row in values),
                "samples_above_tolerance": sum(row["relative_difference_percent"] > tolerance * 100 for row in values)})
    operation_summaries = []
    for (mode, repetition, rank), rows in sorted(runs.items()):
        names = set().union(*(row["operations"] for row in rows))
        for name in sorted(names):
            values = [row["operations"][name] for row in rows]
            operation_summaries.append({"mode": mode, "repetition": repetition, "rank": rank, "name": name,
                **difference(median(row["predicted_ms"] for row in values), median(row["actual_ms"] for row in values)),
                "max_sample_relative_difference_percent": max((row["relative_difference_percent"] for row in values
                    if row["relative_difference_percent"] is not None), default=None)})
    return {"scope": "Matched raw coarse CMD elapsed spans. Native spans contain communication/waits; pure-compute acceptance is not established.",
        "compute_relative_tolerance": tolerance, "native_measured_rank_steps": len(references), "fake_matched_rank_steps": len(samples),
        "samples": samples, "summaries": summaries, "operation_summaries": operation_summaries, "execution_completed": True,
        "pure_compute_qualified": False, "formal_acceptance_passed": False}


def fake_control_samples(controls, required_modes):
    """Read complete strict CMD-only controls without claiming GPU activity qualification."""
    if not controls.get("execution_completed") or not controls.get("strict_work_qualified"):
        raise ValueError("Fake CMD controls lack completed strict work")
    warmup, measured, repetitions = (controls[name] for name in
        ("warmup_steps", "measured_steps", "repetitions"))
    expected = {(mode, rep, rank) for mode in required_modes
                for rep in range(repetitions) for rank in range(4)}
    identities = set()
    runs = []
    for run in controls["commands"]:
        if "rank" not in run:
            continue
        if run["mode"] not in required_modes:
            continue
        identity = (run["mode"], run["repetition"], run["rank"])
        if identity in identities or identity not in expected:
            raise ValueError("Fake CMD control identity is duplicate or unexpected")
        identities.add(identity)
        if run["returncode"] != 0 or not run["results"]["qualified_work"]:
            raise ValueError("Fake CMD control work is incomplete")
        command = run["command"]
        capture = json.loads(Path(command[command.index("--output") + 1]).read_text())
        samples = capture["samples"]
        if len(samples) != warmup + measured:
            raise ValueError("Fake CMD control sample window is incomplete")
        selected = []
        for ordinal, sample in enumerate(samples):
            if sample["ordinal"] != ordinal or sample["measured"] != (ordinal >= warmup):
                raise ValueError("Fake CMD control sample identity differs from its window")
            if not sample["measured"]:
                continue
            counts = Counter(row["name"] for row in sample["commands"])
            if (counts["forward_step"], counts["backward_step"], counts["optimizer_step"]) != (4, 4, 1):
                raise ValueError("Fake CMD control has incomplete coarse operations")
            selected.append({"ordinal": ordinal, "trace": trace_totals(sample["trace_records"])})
        runs.append({"mode": run["mode"], "repetition": run["repetition"],
                     "rank": run["rank"], "samples": selected})
    if identities != expected:
        raise ValueError("Fake CMD control rank/repetition/mode coverage is incomplete")
    return {"execution_completed": True, "qualified_fake_work": True, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-controls", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fake-compute", type=Path)
    source.add_argument("--fake-controls", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("on", "on_nvtx"), default=("on", "on_nvtx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compute-relative-tolerance", type=float, required=True)
    options = parser.parse_args()
    if len(set(options.modes)) != len(options.modes):
        parser.error("Comparison modes must not be duplicated")
    paths = (options.native_controls, options.fake_controls or options.fake_compute)
    native, fake = (json.loads(path.read_text()) for path in paths)
    if options.fake_controls is not None:
        fake = fake_control_samples(fake, options.modes)
    report = compare(native, fake, options.compute_relative_tolerance, options.modes)
    report["inputs_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2, default=str) + "\n")
    print("DENSE_NATIVE_FAKE_CMD_COMPLETE", report["native_measured_rank_steps"], report["fake_matched_rank_steps"])


if __name__ == "__main__":
    main()
