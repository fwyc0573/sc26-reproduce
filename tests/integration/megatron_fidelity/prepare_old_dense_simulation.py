"""Prepare every measured Dense step for event-span and active-time simulation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from build_active_compute_trace import convert_trace, oracle, replace_fields, trace_utils
from compare_old_dense_simulation import TRACE_MODES


def rebase_step_trace(lines):
    """Align capture counters with the single-step schedule without changing timings."""
    parsed = [trace_utils.parse_trace_line(line) for line in lines]
    batches = {}
    for _, name, fields in parsed:
        if fields["batch_id"] is not None:
            batches.setdefault(name, []).append(fields["batch_id"])
    offsets = {}
    for name, values in batches.items():
        first = min(values)
        if sorted(values) != list(range(first, first + len(values))):
            duplicates = [batch for batch, count in Counter(values).items() if count > 1]
            raise ValueError(f"Rank {parsed[0][0]} parent {name}: duplicate or missing batch IDs; "
                             f"duplicate batches {duplicates}, observed {values}")
        offsets[name] = first
    rebased = []
    for line, (_, name, fields) in zip(lines, parsed):
        if fields["batch_id"] is None:
            rebased.append(line)
            continue
        prefix, payload = line.split("(", 1)
        rebased.append(prefix + "(" + replace_fields(payload[:-1], {
            "batch_id": fields["batch_id"] - offsets[name]}) + ")")
    return rebased, offsets


def prepare(fake_controls, output_directory, required_modes=tuple(TRACE_MODES)):
    """Preserve each repetition, sample and rank instead of averaging trace operations."""
    if not (fake_controls.get("execution_completed")
            and fake_controls.get("strict_work_qualified")):
        raise ValueError("Simulation requires completed strict native-matched fake captures")
    if (not required_modes or len(set(required_modes)) != len(required_modes)
            or not set(required_modes).issubset(TRACE_MODES)):
        raise ValueError("Simulation modes must be unique supported timed captures")
    warmup = fake_controls["warmup_steps"]
    measured = fake_controls["measured_steps"]
    repetitions = fake_controls["repetitions"]
    captures = [item for item in fake_controls["commands"]
                if "rank" in item and item["mode"] in required_modes]
    expected = {(repetition, rank, mode) for repetition in range(repetitions)
                for rank in range(4) for mode in required_modes}
    identities = [(item["repetition"], item["rank"], item["mode"]) for item in captures]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("Dense simulation requires every requested timed mode, repetition and rank")
    output_directory.mkdir(parents=True, exist_ok=False)
    samples = []
    for item in captures:
        if item["returncode"] != 0 or not item["results"]["qualified_work"]:
            raise ValueError("An input capture did not complete matched work")
        command = item["command"]
        capture_path = Path(command[command.index("--output") + 1])
        capture = json.loads(capture_path.read_text())
        observed = {}
        if item["mode"] == "on_nvtx":
            database = capture_path.parent.parent / (item["tag"] + ".sqlite")
            with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as connection:
                analysis = oracle.analyze(connection, "dense_fake_sample")
            observed = {step["label"]: step for step in analysis["steps"]}
        selected = capture["samples"][warmup:]
        if len(selected) != measured:
            raise ValueError("Capture has an incomplete measured window")
        for ordinal, sample in enumerate(selected, start=warmup):
            if sample["ordinal"] != ordinal or not sample["measured"]:
                raise ValueError("Capture has a different sample identity or measurement window")
            lines, batch_offsets = rebase_step_trace(sample["trace_records"])
            if not lines:
                raise ValueError("Timed capture has no complete profiler trace")
            identity = f"repetition{item['repetition']}_sample{ordinal}"
            rank_filename = f"rank{item['rank']}.txt"
            event_directory = output_directory / ("event_" + item["mode"]) / identity
            event_directory.mkdir(parents=True, exist_ok=True)
            with (event_directory / rank_filename).open("x") as output:
                output.write("\n".join(lines) + "\n")
            record = {"repetition": item["repetition"], "rank": item["rank"],
                      "ordinal": ordinal, "mode": item["mode"],
                      "capture": str(capture_path), "event_directory": str(event_directory),
                      "source_batch_offsets": batch_offsets}
            if item["mode"] == "on_nvtx":
                label = f"dense_fake_sample|rank={item['rank']}|sample={ordinal}"
                corrected, projection = convert_trace(lines, observed[label])
                active_directory = output_directory / "active_on_nvtx" / identity
                active_directory.mkdir(parents=True, exist_ok=True)
                with (active_directory / rank_filename).open("x") as output:
                    output.write("\n".join(corrected) + "\n")
                record.update(active_directory=str(active_directory), projection=projection)
            samples.append(record)
        print("DENSE_SIMULATION_INPUT", item["tag"], flush=True)
    return {"scope": "Per-sample event and active traces; simulator accuracy is reported separately.",
            "repetitions": repetitions, "warmup_steps": warmup, "measured_steps": measured,
            "samples": samples, "execution_completed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-controls", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=tuple(TRACE_MODES), default=tuple(TRACE_MODES))
    options = parser.parse_args()
    directory = options.output_directory.resolve()
    directory.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    report = prepare(json.loads(options.fake_controls.read_text()), directory, options.modes)
    for destination in (directory / "simulation_inputs.json", options.local_report):
        with destination.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
