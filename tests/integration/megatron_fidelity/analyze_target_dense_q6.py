"""Analyze target Dense native/formal captures, or a clearly labelled local preview."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sqlite3
import subprocess
import sys

from analyze_nsys_launches import analyze, step_ordinal
from analyze_old_dense_native_controls import PHASE_OPERATIONS, export_commands, summarize_steps
from build_active_compute_trace import convert_trace, trace_utils
from prepare_old_dense_simulation import rebase_step_trace
from target_dense_q6 import PHASES, compare_compute, compare_steps, compare_overlap, error, render_markdown, spread
import target_dense_timing_matrix as timing
from target_timing_release import MatrixRelease
from target_timing_cases import CASES, get_case


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
CLOUD_BASE = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
PYTHON = "/data/ycfeng/envs/megatron-core020-cu130/bin/python"

NATIVE_BUCKET_TIMING_BASIS = (
    "Each interval starts at the bucket's NVTX launch marker and uses the elapsed host time from "
    "launch to observation. With a per-bucket future the observation is its callback; for pinned "
    "coalesced reductions it is the return from finish_grad_sync. Neither measures per-bucket GPU completion."
)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as output:
        os.fchmod(output.fileno(), 0o644)
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def json_sha256(value):
    def normalize(item):
        if isinstance(item, dict):
            return {str(key): normalize(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(value) for value in item]
        return item

    raw = json.dumps(normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.sources = {}
        self.expected = {}
        self.context_bindings = {}

    def resolve(self, filename):
        path = Path(filename)
        for base in (CLOUD_BASE, Path("/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112")):
            if path.is_relative_to(base):
                return self.root / path.relative_to(base)
        if not path.is_absolute():
            return self.root / path
        return path

    def bind(self, filename, expected=None):
        path = self.resolve(filename)
        self.verify(path, sha256(path), expected)
        return path

    def verify(self, path, actual, expected):
        if str(path) in self.expected and actual != self.expected[str(path)]:
            raise ValueError("Input differs from the producer digest: " + str(path))
        if expected is not None and actual != expected:
            raise ValueError("Input hash differs from its retained evidence: " + str(path))
        self.sources[str(path)] = actual

    def json(self, filename, expected=None):
        return json.loads(self.bytes(filename, expected))

    def bytes(self, filename, expected=None):
        path = self.resolve(filename)
        raw = path.read_bytes()
        self.verify(path, hashlib.sha256(raw).hexdigest(), expected)
        return raw

    def verify_manifest(self):
        path = self.root / "MANIFEST.json"
        if not path.exists():
            raise ValueError("Local preview requires the staged sha256 manifest")
        manifest = self.json(path)
        for filename, metadata in manifest["files"].items():
            self.bind(filename, metadata["sha256"])
        return {"manifest": str(path), "verified_files": len(manifest["files"])}


def require_policy_capture(case, kind, policy, capture):
    """Match residual sources to the checkout and target actually run by each profiled command."""
    observer = Path("megatron/profiler/core020_capture.py")
    pins = {Path(path): digest for path, digest in policy["source_sha256"].items()}
    observers = [path for path in pins if path.parts[-len(observer.parts):] == observer.parts]
    timing.require(capture.get("case", "dense") == case.name == policy.get("case")
                   and policy.get("capture_kind") == kind and len(observers) == 1,
                   f"{case.name}: expected a {kind} residual policy bound to its capture observer")
    policy_root = observers[0].parents[2]
    script = (f"target_{case.family}_fake_work.py" if kind == "fake" else "capture_target_native_timing.py")
    entry = Path("tests/integration/megatron_fidelity") / script
    if kind == "fake":
        timing.require(policy_root / entry in pins, "Fake residual policy does not bind its replay script")
    roots = set()
    for row in capture["commands"]:
        if row["mode"] not in ("nvtx", "on_nvtx"):
            continue
        argv = row["command"]
        script_at = argv.index("-u") + 1 if kind == "fake" else argv.index("--nproc-per-node") + 2
        executed = Path(argv[script_at])
        target = Path(argv[argv.index("--target-source") + 1])
        timing.require(executed.is_absolute() and executed.parts[-len(entry.parts):] == entry.parts
                       and target == timing.TARGET, f"Unexpected {kind} capture command: {executed}")
        roots.add(executed.parents[3])
    timing.require(roots, f"No profiled {kind} capture commands")
    for root in roots:
        for path, digest in pins.items():
            if path.is_relative_to(timing.TARGET):
                executed = path
            else:
                timing.require(path.is_relative_to(policy_root), f"Residual source outside the policy checkout: {path}")
                executed = root / path.relative_to(policy_root)
            timing.require(capture["source_sha256"].get(str(executed)) == digest,
                           f"{case.name}: {kind} residual source differs from the executed capture: {executed}")


def capture_residual_policy(inputs, case, kind, override, capture):
    policy = override if override is not None else case.residual_policies[kind]
    if policy is None or policy == "dense":
        return None
    if not isinstance(policy, dict):
        policy = inputs.json(policy)
    require_policy_capture(case, kind, policy, capture if isinstance(capture, dict) else inputs.json(capture))
    return policy


def native_steps(inputs, business_path, verified_path, case="dense"):
    case = get_case(case)
    verified = inputs.json(verified_path)
    if not verified.get("passed"):
        raise ValueError("Native trace-off reference must be independently verified")
    business = inputs.json(business_path, verified["business_sha256"])
    commands = [row for row in business["commands"] if "--timing-mode" in row["command"]
                and row["command"][row["command"].index("--timing-mode") + 1] == "off"]
    if (not business.get("execution_completed")
            or (business["warmup_steps"], business["measured_steps"], business["repetitions"]) != (5, 10, 3)
            or sorted(row["repetition"] for row in commands) != [0, 1, 2]):
        raise ValueError("Native trace-off reference is not the complete accepted protocol")
    samples = {}
    for run in commands:
        argv = run["command"]
        if run["returncode"] != 0 or argv[argv.index("--timing-mode") + 1] != "off":
            raise ValueError("Native step reference must be successful trace-off work")
        rank_samples = {}
        for filename, expected in run["rank_report_sha256"].items():
            report = inputs.json(filename, expected)
            rank = report["rank"]
            if rank in rank_samples or not report["execution_completed"] or report["timing_mode"] != "off":
                raise ValueError("Duplicate/incomplete native trace-off rank")
            if len(report["samples"]) != 15 or any(
                sample["ordinal"] != ordinal or sample["measured"] is not (ordinal >= 5)
                or (sample["forward_count"], sample["backward_count"], sample["optimizer_count"]) != (case.microbatches, case.microbatches, 1)
                for ordinal, sample in enumerate(report["samples"])):
                raise ValueError("Native step sample membership or work counts changed")
            rank_samples[rank] = report["samples"]
        if set(rank_samples) != set(range(case.world)):
            raise ValueError("Native step reference needs every case rank")
        values = []
        for ordinal in range(5, 15):
            value = max(rank_samples[rank][ordinal]["wall_ms"] for rank in range(case.world))
            samples[run["repetition"], ordinal] = value
            values.append(value)
        if values != run["distributed_step_ms"]:
            raise ValueError("Native distributed step is not the maximum rank completion")
    medians = [median(samples[repetition, ordinal] for ordinal in range(5, 15)) for repetition in range(3)]
    return samples, {"mode": "off", "distributed_step": "maximum corresponding rank completion",
                     "repetition_medians_ms": medians, "descriptive": spread(medians)}


def observed_profile(inputs, profile, database, destination, warmup_steps=5, include_overlap=False, residual_policy=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch_sqlite = None
    try:
        if database is not None and inputs.resolve(database).is_file():
            database = inputs.bind(database)
        else:
            profile = inputs.bind(profile)
            scratch_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "nsys_sqlite"
            scratch_dir.mkdir(parents=True, exist_ok=True)
            scratch_sqlite = scratch_dir / f"{os.getpid()}_{destination.parent.name}_{destination.name}"
            database = scratch_sqlite
            command = ["nsys", "export", "--type=sqlite", "--force-overwrite=true", "--output=" + str(database), str(profile)]
            with destination.with_suffix(".export.log").open("x") as output:
                subprocess.run(command, check=True, stdout=output, stderr=subprocess.STDOUT)
        with sqlite3.connect("file:" + str(Path(database).resolve()) + "?mode=ro", uri=True) as connection:
            witness = None
            if residual_policy and residual_policy.get("scalar_sources"):
                from expert_overlap_scalars import scalar_witness
                witness = scalar_witness
            result = analyze(connection, "dense_native_sample", warmup_steps=warmup_steps, residual_witness=witness)
            if include_overlap:
                result["overlap_ranges"] = overlap_profile_ranges(connection)
    finally:
        if scratch_sqlite is not None:
            scratch_sqlite.unlink(missing_ok=True)
    base_omitted = ("activities", "kernels", "replay_activities", "phase_ranges", "unknown_kernels")
    compact_steps = []
    for step in result["steps"]:
        ordinal = step_ordinal(step["label"])
        is_warmup = warmup_steps > 0 and ordinal is not None and ordinal < warmup_steps
        omitted = base_omitted + (("unknown_activities",) if is_warmup else ())
        summary = {
            key: value for key, value in step.items() if key not in omitted
        } | {
            "activity_count": len(step["activities"]),
            "kernel_count": len(step["kernels"]),
            "replay_activity_count": len(step["replay_activities"]),
            "phase_range_count": len(step["phase_ranges"]),
            "unknown_activity_count": len(step["unknown_activities"]),
            "unknown_kernel_count": len(step["unknown_kernels"]),
        }
        if is_warmup:
            summary["warmup"] = True
        compact_steps.append(summary)
    compact = {
        "qualified": result["qualified"],
        "activity_tables": result["activity_tables"],
        "orphan_correlations": result["orphan_correlations"],
        "steps": compact_steps,
    }
    write_json(destination.with_suffix(".launches.json"), compact)
    return result


def overlap_profile_ranges(connection):
    """Keep parent CMD ranges and bucket launch markers in Nsight's clock domain."""
    columns = {row[1] for row in connection.execute("PRAGMA table_info(NVTX_EVENTS)")}
    text = "COALESCE(n.text,s.value)" if "textId" in columns else "n.text"
    join = " LEFT JOIN StringIds s ON n.textId=s.id" if "textId" in columns else ""
    result = []
    for start, end, tid, label in connection.execute(
            "SELECT n.start,n.end,n.globalTid," + text + " FROM NVTX_EVENTS n" + join +
            " WHERE n.end>n.start ORDER BY n.start"):
        if not label or not label.startswith(("cmd_trace|", "ddp_grad_bucket|")):
            continue
        fields = dict(part.split("=", 1) for part in label.split("|")[1:] if "=" in part)
        if label.startswith("cmd_trace|") and ("phase" in fields or "autograd_node" in fields):
            continue
        result.append({"start_ns": start, "end_ns": end, "tid": tid, "fields": fields,
                       "kind": "bucket" if label.startswith("ddp_grad_bucket|") else "command"})
    return result


def native_overlap_timeline(lines, step, ranges, rank, ordinal):
    """Align actual bucket observations to their own NVTX launch markers.

    perf_counter and Nsight timestamps are not assumed to share an epoch. The
    marker begins just after the recorded launch sample; use its start as the
    profile-domain launch anchor and retain the launch-to-host-observation interval.
    """
    events = [fields for observed_rank, name, fields in map(trace_utils.parse_trace_line, lines)
              if name == "ddp_grad_comm" and observed_rank == rank and fields.get("iter") == ordinal]
    if not events:
        raise ValueError(f"Native overlap has no actual bucket events: rank {rank} sample {ordinal}")
    selected = [row for row in ranges if step["start_ns"] <= row["start_ns"] < step["end_ns"]
                and row["fields"].get("rank") == str(rank)]
    commands = [row for row in selected if row["kind"] == "command"]
    buckets = [row for row in selected if row["kind"] == "bucket"]
    compute = [{"name": row["fields"]["op"], "cmd_uid": row["fields"].get("cmd_uid"),
                "join_time": row["start_ns"] / 1e6, "finish_time": row["end_ns"] / 1e6}
               for row in commands]
    communication = []
    used_markers = set()
    for event in events:
        if event.get("timing_domain") != "actual" or event.get("metadata_only") is not False:
            raise ValueError("Native overlap requires actual, non-metadata-only bucket timing")
        triggers = [row for row in commands if row["fields"].get("cmd_uid") == event["trigger_cmd_uid"]]
        markers = [row for row in buckets if row["fields"].get("buffer") == str(event["buffer_id"])
                   and row["fields"].get("bucket") == str(event["bucket_id"])]
        if len(triggers) != 1 or len(markers) != 1:
            raise ValueError("Native bucket needs one matching trigger CMD and NVTX launch marker")
        marker = markers[0]
        marker_identity = (marker["start_ns"], marker["tid"])
        if marker_identity in used_markers:
            raise ValueError("Native bucket launch marker was matched more than once")
        used_markers.add(marker_identity)
        launch = event["launch_timestamp_ms"]
        observed_end = event["completion_observed_timestamp_ms"]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (launch, observed_end)) or observed_end < launch:
            raise ValueError("Native bucket has invalid launch or host observation timestamps")
        start = marker["start_ns"] / 1e6
        communication.append({"name": "dp_allreduce", "cmd_uid": event["comm_uid"],
            "join_time": start, "finish_time": start + observed_end - launch,
            "duration": observed_end - launch, "trace_metadata": {"trace_event_type": "ddp_grad_comm", **event},
            "launch_marker_start_ns": marker["start_ns"],
            "profile_minus_capture_launch_ms": start - launch})
    if len(used_markers) != len(buckets):
        raise ValueError("Native profile contains unmatched bucket launch markers")
    return {"rank": rank, "compute": compute, "communication": communication,
            "compute_intervals_ms": [[row["start_ns"] / 1e6, row["end_ns"] / 1e6]
                                     for row in step["activities"] if row["kind"] == "compute"],
            "timing_basis": NATIVE_BUCKET_TIMING_BASIS}


def attribute_native(inputs, directory, output, case="dense", residual_policy=None):
    case = get_case(case)
    native = inputs.json(Path(directory) / "native_controls.json")
    if (native["warmup_steps"], native["measured_steps"]) != (5, 10):
        raise ValueError("Native compute reference must preserve the five/ten window")
    commands = export_commands(native, Path(directory))
    if any(row["world_size"] != case.world for row in commands) or len(commands) != 3:
        raise ValueError("Native compute reference must be three complete case repetitions")
    repetitions = []
    overlap_samples = []
    for command in commands:
        tag = command["tag"]
        analysis = observed_profile(inputs, Path(directory) / (tag + ".nsys-rep"),
                                    Path(directory) / (tag + ".sqlite"), output / (tag + ".sqlite"),
                                    **({"include_overlap": True} if case.overlap_grad_reduce else {}),
                                    **({"residual_policy": residual_policy} if residual_policy else {}))
        summary = summarize_steps(analysis, 5, 10, case.world,
                                  residual_kind=None if case.overlap_grad_reduce and residual_policy is None else "native",
                                  residual_policy=residual_policy, case=case.name)
        summary.update(repetition=command["repetition"], tag=tag)
        repetitions.append(summary)
        if case.overlap_grad_reduce:
            source = next(row for row in native["commands"] if row["tag"] == tag)
            if source.get("case") != case.name:
                raise ValueError("Native overlap profile belongs to another case")
            rank_lines = {rank: inputs.bind(Path(source["directory"]) / f"rank{rank}.txt").read_text().splitlines()
                          for rank in range(case.world)}
            for ordinal in range(5, 15):
                ranks = []
                for rank in range(case.world):
                    steps = [step for step in analysis["steps"] if step_ordinal(step["label"]) == ordinal
                             and f"|rank={rank}|" in step["label"]]
                    if len(steps) != 1:
                        raise ValueError("Native overlap needs one profile step per rank/sample")
                    ranks.append(native_overlap_timeline(rank_lines[rank], steps[0], analysis["overlap_ranges"], rank, ordinal))
                overlap_samples.append({"repetition": command["repetition"], "ordinal": ordinal, "ranks": ranks})
        print("TARGET_DENSE_NATIVE_ATTRIBUTED", tag, summary["qualified_compute"], flush=True)
    result = {"repetitions": repetitions, "qualified_compute": all(row["qualified_compute"] for row in repetitions)}
    if case.overlap_grad_reduce:
        result["overlap_samples"] = overlap_samples
    return result


def capture_samples(inputs, business_path, trace_path, rank, mode, case="dense", *, allow_fixture=False):
    case = get_case(case)
    business = inputs.json(business_path)
    row = {"rank": rank, "mode": mode, "expected": timing.expected_counts(rank, mode, case), "case": case.name}
    if case.context_operands:
        lines = inputs.bytes(trace_path, business['trace_sha256']).decode().splitlines()
        timing.validate_capture(business, row, lines, binding=inputs.context_bindings.get(rank), allow_fixture=allow_fixture)
    else:
        lines = inputs.bind(trace_path).read_text().splitlines()
        timing.validate_capture(business, row, lines)
    from context_budget_protocol import measured_window
    window = measured_window(case)
    grouped, coarse = defaultdict(list), defaultdict(list)
    if mode in ("on", "on_nvtx"):
        parsed = [(line, *timing.trace_parser()(line)[1:]) for line in lines if line.strip()]
        offsets = {name: min(fields["batch_id"] for _, operation, fields in parsed if operation == name)
                   for _, name, _ in parsed if name != "ddp_grad_comm"}
        for line, name, fields in parsed:
            width = row["expected"]["coarse_per_measured_step"].get(name, case.microbatches)
            ordinal = (fields["iter"] if name == "ddp_grad_comm" else
                       window.start + (fields["batch_id"] - offsets[name]) // width)
            if ordinal not in window:
                raise ValueError("Trace command is outside the measured window")
            grouped[ordinal].append(line)
            if name in row["expected"]["coarse_per_measured_step"]:
                coarse[ordinal].append((line, name, fields.get("duration")))
    for sample in business["samples"][window.start:window.stop]:
        timing.match_business_commands(sample, coarse[sample["ordinal"]])
    return business, grouped


def event_totals(sample, case="dense"):
    case = get_case(case)
    operations = defaultdict(float)
    for command in sample["commands"]:
        _, name, fields = timing.trace_parser()(command["trace"])
        if name != command["name"] or fields["duration"] != command["duration_ms"]:
            raise ValueError("CMD event duration differs from its trace record")
        operations[command["name"]] += command["duration_ms"]
    unclassified = set(operations) - set().union(*case.phases.values())
    if unclassified:
        raise ValueError("Unclassified event compute operations: " + str(unclassified))
    phases = {phase: sum(operations[name] for name in names) for phase, names in case.phases.items()}
    return {"total": sum(operations.values()), **phases}


def prepare_sample(lines_by_rank, directory, case="dense"):
    case = get_case(case)
    if set(lines_by_rank) != set(range(case.world)):
        raise ValueError("Simulation assembly needs exactly every case rank")
    traces = directory / "traces"
    schedule = directory / "schedule"
    traces.mkdir(parents=True, exist_ok=False)
    schedule.mkdir()
    rebased = {}
    for rank in range(case.world):
        # Overlays are attached by trigger UID by the engine, never scheduled as coarse commands.
        coarse = [line for line in lines_by_rank[rank] if trace_utils.parse_trace_line(line)[1] != "ddp_grad_comm"]
        aligned, _ = rebase_step_trace(coarse)
        coarse_lines = iter(aligned)
        rebased[rank] = [line if trace_utils.parse_trace_line(line)[1] == "ddp_grad_comm" else next(coarse_lines)
                         for line in lines_by_rank[rank]]
        with (traces / f"rank{rank}.txt").open("x") as output:
            output.write("\n".join(rebased[rank]) + "\n")
    for stage in range(case.pp):
        stage_ranks = list(case.stage_ranks(stage))
        signatures = [[(name, fields["batch_id"], fields["mg_state"])
                       for _, name, fields in map(trace_utils.parse_trace_line, rebased[rank])
                       if name != "ddp_grad_comm"]
                      for rank in stage_ranks]
        if any(signature != signatures[0] for signature in signatures[1:]):
            raise ValueError("Same-stage rank schedules differ")
        stage_lines = []
        for line in rebased[stage_ranks[0]]:
            _, name, fields = trace_utils.parse_trace_line(line)
            if name == "ddp_grad_comm":
                continue
            keys = ("batch_id", "mg_state", "description", "group_kind", "input__shape", "input__dtype")
            values = ",".join(f"{key}={fields.get(key)}" for key in keys)
            stage_lines.append(f"stage:{stage}:{name}({values},duration=None)")
        with (schedule / f"stage{stage}_scheduling_plan.txt").open("x") as output:
            output.write("\n".join(stage_lines) + "\n")
    return traces, schedule


def check_prepared(case, rank, raw, sample, prepared, source_offsets, *, timed_replay):
    from context_exchanges import parse_megatron_cmd, rank_commands
    commands = list(rank_commands(case, rank, raw, sample["commands"], offsets=source_offsets))
    offsets = {}
    for name, fields in commands:
        batch = fields['batch_id']
        if batch is not None:
            offsets[name] = min(batch, offsets.get(name, batch))
    for index, ((name, fields), line) in enumerate(zip(commands, prepared, strict=True)):
        prefix, owner, cmd = line.split(':', 2)
        command, row = parse_megatron_cmd(cmd, rank)
        expected_row = fields.copy()
        if fields['batch_id'] is not None:
            expected_row['batch_id'] -= offsets[name]
        if (prefix, owner, command, row) != ('rank', str(rank), name, expected_row):
            changed = sorted(k for k in row.keys() | expected_row.keys()
                             if k not in row or k not in expected_row or row[k] != expected_row[k])
            raise ValueError(f'Rank {rank} parent {name} batch {fields["batch_id"]} command ordinal {index}: '
                             f'prepared trace changed source command or fields {changed}')
        if name in ("forward_step", "backward_step") and not (
                type(fields["batch_id"]) is int and (fields["batch_id"] - (offsets[name] if timed_replay else 0)) in range(case.microbatches) and fields.get("cmd_uid")):
            raise ValueError(f"Rank {rank}: invalid structural parent {name} batch {fields['batch_id']}")


def bind_structural_sample(case, lines_by_rank, reports, traces, repetition, ordinal, costs, budget=None, *, context_mode="structural"):
    """Bind the structural sample's resolved settings to the original and rebased rank files."""
    from context_exchanges import context_spec
    from probe_target_model_constructors import expected_control
    from target_timing_cases import training_arguments

    if reports is None or set(reports) != set(range(case.world)) or (costs is None) == (budget is None):
        raise ValueError("CP replay requires every rank sidecar and explicit attention compute costs")
    if context_mode == 'structural':
        timing.require(costs is not None and budget is None, 'Structural CP samples need explicit placeholder costs only')
    elif context_mode == 'budget_diagnostic':
        timing.require(budget and costs is None, 'Budget diagnostic needs its frozen diagnostic budget')
    else:
        raise ValueError('Structural sidecars cannot serve as released numerical inputs')
    expected = expected_control(case)
    arguments = training_arguments(case, None)
    ranks = []
    for rank, path in sorted(reports.items()):
        sidecar = path.read_bytes()
        report = json.loads(sidecar)
        raw = "\n".join(lines_by_rank[rank]) + "\n"
        digest = hashlib.sha256(raw.encode()).hexdigest()
        timed_replay = context_mode == 'budget_diagnostic' and 'recorded_steps' in report
        if timed_replay:
            from context_budget_protocol import measured_window
            require = timing.require
            measured = measured_window(case)
            require(report.get('recorded_steps') == case.steps and report.get('warmup_steps') == measured.start,
                    f'Rank {rank}: recorded_steps/warmup_steps differ from the {case.name} protocol')
            full_trace = path.with_name(f'rank{rank}.txt')
            require(report['trace_sha256'] == sha256(full_trace), f'Rank {rank}: replay trace changed')
            _, grouped = capture_samples(Inputs(path.parent), path.name, full_trace.name, rank, 'on', case.name, allow_fixture=True)
            require(grouped.get(ordinal) == lines_by_rank[rank], f'Rank {rank}: selected replay step changed')
            require(report['qualification_sha256'] == budget['qualification_sha256'], 'Budget and replay operands differ')
        if (report["rank"] != rank or report["case"] != case.name or not report["execution_completed"]
                or report["arguments"] != arguments or report["resolved_configuration"] != expected
                or report["timing_mode"] != "on" or (not timed_replay and report["trace_sha256"] != digest)):
            raise ValueError(f"Rank {rank}: structural sidecar differs from the selected trace or topology")
        samples = report["samples"]
        window = list(measured) if timed_replay else [len(samples)-1]
        if (len(samples) != expected["train_iters"] or ordinal not in window
                or [s["ordinal"] for s in samples if s["measured"]] != window):
            if timed_replay:
                raise ValueError(f"Rank {rank}: expected full {case.name} measured window {window}, got ordinal {ordinal}")
            raise ValueError(f"Rank {rank}: expected one measured final structural sample, got ordinal {ordinal}")
        sample = samples[ordinal]
        if not sample["measured"] or sample["ordinal"] != ordinal or "capture_error" in sample:
            raise ValueError(f"Rank {rank}: invalid structural sample {ordinal}")
        prepared = (traces / f'rank{rank}.txt').read_text().splitlines()
        # Rebase per-command counters only after validating the original all-step capture.
        source_offsets = {name: (ordinal-measured.start)*case.microbatches for name in timing.expected_counts(rank, 'on', case)['pp_per_measured_step']} if timed_replay else {}
        check_prepared(case, rank, raw, sample, prepared, source_offsets, timed_replay=timed_replay)
        ranks.append({"rank": rank, "context_attention": report["context_attention"],
                      "sidecar_sha256": hashlib.sha256(sidecar).hexdigest(), "trace_sha256": digest,
                      "prepared_sha256": sha256(traces / f"rank{rank}.txt")})
    spec = ranks[0]["context_attention"]
    if any(row["context_attention"] != spec for row in ranks):
        raise ValueError("Ranks disagree about the resolved context attention configuration")
    return {"context_mode": context_mode, "case": case.name, "repetition": repetition, "ordinal": ordinal, "ranks": ranks,
            **({"budget_ref": budget} if context_mode == "budget_diagnostic" else {"compute_costs": costs}), **context_spec(case, spec, expected, arguments)}


def bind_context_sample(case, inputs, rows, lines_by_rank, traces, repetition, ordinal, budget, *,
                        price_domain='H800_SXM', candidate=None):
    """Join only selected attempts, in their original ordinal, before rebasing counters."""
    from probe_target_model_constructors import expected_control
    from target_timing_cases import training_arguments
    expected = expected_control(case)
    arguments = training_arguments(case, None)
    measured = range(timing.replay_protocol()['warmup_steps'], case.steps)
    timing.require(ordinal in measured and sorted(r['rank'] for r in rows) == list(range(case.world)),
                   'CP numerical simulation requires all ranks of one measured ordinal')
    timing.require(all(row['mode'] == 'on' and row['repetition'] == repetition and all(
        str(inputs.resolve(row[k])) in inputs.expected for k in ('rank_business', 'trace')) for row in rows),
        'CP simulation needs the released unprofiled on sidecars and traces')
    from context_exchanges import context_spec
    ranks = []
    for selected in sorted(rows, key=lambda r: r['rank']):
        rank = selected['rank']
        fixture = price_domain == 'cpu-contract'
        timing.require(inputs.context_bindings.get(rank), 'CP sample lacks its selected operand binding')
        report, grouped = capture_samples(inputs, selected['rank_business'], selected['trace'], rank, 'on', case,
                                         allow_fixture=fixture)
        timing.require(report.get('synthetic_fixture', False) is fixture, 'CP trace and price measurement domains differ')
        timing.require(report['qualification_sha256'] == budget['qualification_sha256'] and
                       grouped.get(ordinal) == lines_by_rank[rank], 'CP budget qualification or selected ordinal differs')
        sample = report['samples'][ordinal]
        timing.require('capture_error' not in sample, 'CP capture failed')
        raw = '\n'.join(grouped[ordinal]) + '\n'
        prepared_bytes = (traces / f'rank{rank}.txt').read_bytes()
        prepared = prepared_bytes.decode().splitlines()
        # Rebase per-command counters only after validating the original all-step capture.
        source_offsets = {name: (ordinal-measured.start)*case.microbatches for name in timing.expected_counts(rank, 'on', case)['pp_per_measured_step']}
        check_prepared(case, rank, raw, sample, prepared, source_offsets, timed_replay=True)
        ranks.append({"rank": rank, "context_attention": report["context_attention"],
                      "sidecar_sha256": inputs.sources[str(inputs.resolve(selected['rank_business']))],
                      "full_trace_sha256": report['trace_sha256'], "trace_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                      "prepared_sha256": hashlib.sha256(prepared_bytes).hexdigest()})
    spec = ranks[0]["context_attention"]
    if any(row["context_attention"] != spec for row in ranks):
        raise ValueError("Ranks disagree about the resolved context attention configuration")
    budget_ref = dict(budget)
    if candidate is not None:
        timing.require(isinstance(candidate, str) and candidate,
                       'CP formal simulation requires an explicit declared budget candidate')
        budget_ref['candidate'] = candidate
    return {"context_mode": "formal", "case": case.name, "repetition": repetition, "ordinal": ordinal, "ranks": ranks,
            "budget_ref": budget_ref, **context_spec(case, spec, expected, arguments)}


def read_formal_budget(case, path, checksum, qualification, forbidden=(), *, submitted=(), price_domain='H800_SXM', candidate=None):
    """Resolve one content-bound price before opening comparison cells. Native callers use H800 only."""
    from context_readiness import read
    timing.require(path and checksum and qualification, 'CP analysis requires a separately frozen attention budget and SHA-256')
    timing.require(checksum not in forbidden, 'Acceptance input cannot serve as a CP budget')
    raw = Path(path).read_bytes()
    timing.require(hashlib.sha256(raw).hexdigest() == checksum, 'CP attention budget changed')
    budget = json.loads(raw)
    timing.require(budget.get('pilot_steps') is None and case.pilot_steps is None,
                   'A pilot cannot supply a formal CP price')
    timing.require(budget.get('qualification_sha256') == qualification, 'Budget uses foreign operands')
    timing.require(budget.get('case') == case.name and budget.get('transferable') is True and
                   budget.get('synthetic_fixture') is (price_domain == 'cpu-contract'),
                   'Budget is not held-out-qualified ordinary evidence for the selected operand release')
    timing.require(budget.get('format') != 'qualified-cp-role-medians-v5', 'GPU-active union budgets cannot price elapsed CP work')
    bound = read(case, budget, qualification, forbidden, price_domain)
    return bound.for_candidate(candidate) if candidate is not None else bound


def formal_budget(case, path, checksum, qualification, forbidden=(), *, submitted=()):
    read_formal_budget(case, path, checksum, qualification, forbidden, submitted=submitted)
    return dict(path=str(Path(path).resolve()), sha256=checksum, qualification_sha256=qualification)


def checked_budget(case, binding, inputs, *, submitted=(), price_domain='H800_SXM', candidate=None):
    timing.require(isinstance(binding, dict) and set(binding) == {'path', 'sha256', 'qualification_sha256'},
                   'CP analysis needs a frozen budget file and digest; placeholders refused')
    timing.require(set(inputs.context_bindings) == set(range(case.world)) and all(
        row['qualification_sha256'] == binding['qualification_sha256'] for row in inputs.context_bindings.values()),
        'Budget is not for all four selected operand releases')
    return read_formal_budget(case, binding['path'], binding['sha256'], binding['qualification_sha256'],
                              set(inputs.expected.values()) | set(inputs.sources.values()), submitted=submitted,
                              price_domain=price_domain, candidate=candidate)


def simulate_sample(mode, repetition, ordinal, lines_by_rank, actual_ms, output, python=PYTHON, case="dense",
                    *, context_mode=None, context_reports=None, attention_costs=None, attention_budget=None,
                    selected_inputs=None, selected_rows=None, candidate=None):
    case = get_case(case)
    if case.context_operands:
        if context_mode == 'formal':
            timing.require(mode == 'event_on' and selected_inputs and selected_rows and attention_budget
                           and attention_costs is None and context_reports is None,
                           'CP numerical simulation requires released on traces and a frozen budget; placeholders refused')
            timing.require(isinstance(candidate, str) and candidate,
                           'CP formal simulation requires an explicit declared budget candidate')
            checked_budget(case, attention_budget, selected_inputs, candidate=candidate)
        else:
            timing.require(context_mode in ('structural', 'budget_diagnostic') and actual_ms is None
                           and selected_inputs is None and selected_rows is None,
                           'Declare structural or budget_diagnostic CP replay without a native timing comparison; placeholders refused')
    base = output
    if candidate is not None:
        timing.require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', candidate) is not None,
                       'Invalid empirical candidate name')
        base = base / f'candidate_{candidate}'
    directory = base / mode / f"repetition{repetition}_sample{ordinal}"
    traces, schedule = prepare_sample(lines_by_rank, directory, case)
    destination = directory / "simulation.json"
    command = [python, "-B", str(Path(__file__).with_name("simulate_trace_step.py")),
               "--trace-directory", str(traces), "--schedule-directory", str(schedule), "--report", str(destination),
               "--case", case.name, "--world-size", str(case.world), "--local-size", str(case.world), "--pp-size", str(case.pp),
               "--tp-size", str(case.tp), "--exp-size", str(case.ep), "--microbatches", str(case.microbatches)]
    if case.context_operands:
        path = directory / 'context_attention.json'
        if context_mode == 'formal':
            spec = bind_context_sample(case, selected_inputs, selected_rows, lines_by_rank, traces, repetition, ordinal,
                                       attention_budget, candidate=candidate)
        else:
            spec = bind_structural_sample(case, lines_by_rank, context_reports, traces, repetition, ordinal,
                                          attention_costs, attention_budget, context_mode=context_mode)
        write_json(path, spec)
        command.extend(['--context-sample', str(path)])
    if case.family != "dense":
        command.append("--require-measured-collectives")
    env = dict(os.environ, SIMULATOR_HARDWARE_TYPE="H800_SXM", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with (directory / "simulation.log").open("x") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Simulator exited {completed.returncode}; evidence: {directory / 'simulation.log'}")
    simulation = read_json(destination)
    if not simulation["execution_completed"] or simulation["backend"] != "analytical":
        raise ValueError("Simulator did not complete the unchanged analytical path")
    if case.overlap_grad_reduce:
        for rank in simulation["ranks"]:
            expected = Counter(fields["comm_uid"] for _, name, fields in
                map(trace_utils.parse_trace_line, lines_by_rank[rank["rank"]]) if name == "ddp_grad_comm")
            observed = Counter(op["trace_metadata"]["comm_uid"] for op in rank["communication"]
                if op.get("trace_metadata", {}).get("trace_event_type") == "ddp_grad_comm")
            if expected != observed or any(count != 1 for count in observed.values()):
                raise ValueError(f"Simulated bucket UIDs differ from source trace on rank {rank['rank']}")
    return {"mode": mode, "candidate": candidate, "repetition": repetition, "ordinal": ordinal, "actual_ms": actual_ms,
            "predicted_ms": simulation["distributed_step_ms"], "command": command,
            "simulation": str(destination), "simulation_sha256": sha256(destination)}



def prediction_candidates(case, attention_budget, inputs, submitted=()):
    if not case.context_operands:
        timing.require(attention_budget is None, 'CP1 predictions cannot carry a CP price or policy')
        return [{'name': None, 'policy': None, 'holdout_passed': True}]
    bound = checked_budget(case, attention_budget, inputs, submitted=submitted)
    declared = list(bound.candidates or {})
    timing.require(declared, 'Empirical CP budget has no declared candidates')
    budget = json.loads(Path(attention_budget['path']).read_bytes())
    method_names = [row['name'] for row in budget['method']['policies']]
    candidate_rows = {row['policy']['name']: row for row in budget['candidates']}
    timing.require(method_names == declared and list(candidate_rows) == declared,
                   'Empirical budget candidate inventory differs from its frozen method')
    return [{'name': name, 'policy': candidate_rows[name]['policy'],
             'holdout_passed': candidate_rows[name]['passed']} for name in declared]


def prediction_sample_inventory(candidates):
    return [{'candidate': candidate['name'], 'repetition': repetition, 'ordinal': ordinal}
            for candidate in candidates for repetition in (0, 1, 2) for ordinal in range(5, 15)]


def prediction_manifest(path, expected_sha256, *, case=None, matrix_sha256=None,
                        replay_release_sha256=None, source_sha256=None, attention_budget=None,
                        require_all_succeeded=False):
    path = Path(path)
    raw = path.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    timing.require(actual_sha256 == expected_sha256, 'Prediction manifest changed after comparison plan preparation')
    manifest = json.loads(raw)
    timing.require(manifest.get('schema_version') == 1, 'Unknown prediction manifest schema')
    timing.require(manifest.get('manifest_sealed') is True, 'Prediction manifest is not sealed')
    timing.require(manifest.get('execution_completed') is True, 'Prediction execution did not complete')
    if case is not None:
        timing.require(manifest.get('case') == case, 'Prediction manifest belongs to another case')
    if matrix_sha256 is not None:
        timing.require(manifest.get('matrix_sha256') == matrix_sha256, 'Prediction manifest uses another replay matrix')
    if replay_release_sha256 is not None:
        timing.require(manifest.get('replay_release_sha256') == replay_release_sha256,
                       'Prediction manifest uses another replay release')
    if source_sha256 is not None:
        timing.require(manifest.get('source_sha256') == source_sha256,
                       'Prediction method, price, input or source identity changed after prediction')
    if attention_budget is not None:
        timing.require(manifest.get('attention_budget') == attention_budget,
                       'Prediction price binding changed after prediction')
        budget = json.loads(Path(attention_budget['path']).read_bytes())
        expected_method = {
            'sha256': budget['method_sha256'],
            'policy_names': [row['name'] for row in budget['method']['policies']],
        }
        timing.require(manifest.get('method') == expected_method,
                       'Prediction method changed after prediction')
        expected_candidates = {row['policy']['name']: row for row in budget['candidates']}
        for candidate in manifest.get('candidates', []):
            expected = expected_candidates.get(candidate.get('name'))
            timing.require(expected is not None
                           and candidate.get('policy') == expected['policy']
                           and candidate.get('holdout_passed') is expected['passed'],
                           'Prediction candidate policy changed after prediction')
    outputs = manifest.get('outputs')
    timing.require(isinstance(outputs, dict) and outputs, 'Prediction manifest has no sealed outputs')
    for filename, checksum in outputs.items():
        timing.require(Path(filename).is_file() and sha256(filename) == checksum,
                       'Prediction output changed after it was sealed: ' + filename)
    prediction_link = manifest.get('prediction')
    timing.require(isinstance(prediction_link, dict) and prediction_link.get('path') in outputs
                   and prediction_link.get('sha256') == outputs[prediction_link['path']],
                   'Prediction payload is not bound by its manifest')
    payload = read_json(prediction_link['path'])
    timing.require(payload.get('case') == manifest.get('case')
                   and payload.get('sample_inventory') == manifest.get('sample_inventory'),
                   'Prediction payload inventory differs from its manifest')
    candidates = manifest.get('candidates')
    timing.require(isinstance(candidates, list) and candidates, 'Prediction manifest has no candidate inventory')
    expected_inventory = prediction_sample_inventory(candidates)
    timing.require(manifest.get('sample_inventory') == expected_inventory,
                   'Prediction manifest omitted or duplicated a candidate/sample cell')
    cells = payload.get('cells')
    timing.require(isinstance(cells, list) and len(cells) == len(expected_inventory),
                   'Prediction payload omitted candidate/sample results')
    identities = []
    for cell, identity in zip(cells, expected_inventory, strict=True):
        actual_identity = {key: cell.get(key) for key in ('candidate', 'repetition', 'ordinal')}
        timing.require(actual_identity == identity, 'Prediction cell order or identity differs from its manifest')
        identities.append(actual_identity)
        status = cell.get('status')
        if status == 'PREDICTED':
            link = cell.get('simulation')
            timing.require(isinstance(link, dict) and link.get('path') in outputs
                           and link.get('sha256') == outputs[link['path']]
                           and isinstance(cell.get('predicted_ms'), (int, float)),
                           'Successful prediction cell is not output-bound')
        else:
            timing.require(status in ('FAILED', 'INCOMPLETE_INPUT') and cell.get('failure'),
                           'Failed prediction cell lacks a retained failure reason')
    timing.require(identities == expected_inventory, 'Prediction cell inventory is not exact')
    timing.require(manifest.get('prediction_inventory_complete') is True,
                   'Prediction manifest does not certify a complete inventory')
    all_cells_succeeded = all(cell.get('status') == 'PREDICTED' for cell in cells)
    timing.require(manifest.get('all_cells_succeeded') is all_cells_succeeded,
                   'Prediction manifest success flag disagrees with its cells')
    if require_all_succeeded:
        timing.require(all_cells_succeeded, 'Formal comparison requires every prediction cell to succeed')
    return manifest, payload


def seal_predictions(output, plan, payload, candidates):
    output = Path(output)
    payload_path = output / 'prediction.json'
    write_json(payload_path, payload)
    outputs = {str(payload_path): sha256(payload_path)}
    for cell in payload['cells']:
        if cell['status'] == 'PREDICTED':
            link = cell['simulation']
            outputs[link['path']] = link['sha256']
    attention_budget = plan.get('attention_budget')
    method = None
    if attention_budget:
        budget = json.loads(Path(attention_budget['path']).read_bytes())
        method = {'sha256': budget['method_sha256'], 'policy_names': [row['name'] for row in budget['method']['policies']]}
    inventory = prediction_sample_inventory(candidates)
    cells = payload['cells']
    inventory_complete = ([{key: cell.get(key) for key in ('candidate', 'repetition', 'ordinal')} for cell in cells]
                          == inventory)
    manifest = {
        'schema_version': 1,
        'manifest_sealed': True,
        'case': plan['case'],
        'matrix_sha256': plan['matrix_sha256'],
        'replay_release_sha256': json_sha256(plan['replay_release']),
        'source_sha256': plan['source_sha256'],
        'input_sha256': payload['input_sha256'],
        'attention_budget': attention_budget,
        'method': method,
        'candidates': candidates,
        'sample_inventory': inventory,
        'prediction_inventory_complete': inventory_complete,
        'all_cells_succeeded': inventory_complete and all(cell['status'] == 'PREDICTED' for cell in cells),
        'execution_completed': True,
        'prediction': {'path': str(payload_path), 'sha256': outputs[str(payload_path)]},
        'outputs': dict(sorted(outputs.items())),
    }
    manifest_path = output / 'prediction_manifest.json'
    write_json(manifest_path, manifest)
    return manifest_path, sha256(manifest_path), manifest


def predict_empirical(inputs, matrix, output, plan, fake_policy=None):
    case = get_case(plan['case'])
    timing.require(case.acceptance_contract is not None,
                   'Freeze-before-open prediction is registered only for the empirical CP1/CP2 cases')
    case_options = {} if case.name == 'dense' else {'case': case.name}
    submitted = plan['source_sha256']
    attention_budget = plan.get('attention_budget')
    candidates = prediction_candidates(case, attention_budget, inputs, submitted=submitted)
    output = Path(output)
    exports = output / 'exports'
    exports.mkdir(parents=True, exist_ok=True)
    selected = {}
    for repetition in (0, 1, 2):
        selected[repetition] = {mode: [row for row in matrix['commands']
                                      if row['repetition'] == repetition and row['mode'] == mode]
                                for mode in ('on', 'on_nvtx')}
        for mode in ('on', 'on_nvtx'):
            if sorted(row['rank'] for row in selected[repetition][mode]) != list(range(case.world)):
                raise ValueError(f'Prediction requires all {case.world} ranks for rep{repetition} {mode}')

    traces = {}
    elapsed_events = {}
    fake_repetitions = []
    limitations = []
    for repetition in (0, 1, 2):
        fake_ranks = []
        for rank in range(case.world):
            on_row = next(row for row in selected[repetition]['on'] if row['rank'] == rank)
            on_business, on_traces = capture_samples(inputs, on_row['rank_business'], on_row['trace'], rank, 'on', case.name)
            if sorted(on_traces) != list(range(5, 15)):
                raise ValueError(f'Prediction input lacks ten event-on samples for rep{repetition} rank{rank}')
            for ordinal, lines in on_traces.items():
                traces.setdefault((repetition, ordinal), {})[rank] = lines
            elapsed_events[repetition, rank] = [event_totals(sample, **case_options)
                                                 for sample in on_business['samples'][5:]]

            profile_row = next(row for row in selected[repetition]['on_nvtx'] if row['rank'] == rank)
            capture_samples(inputs, profile_row['rank_business'], profile_row['trace'], rank, 'on_nvtx', case.name)
            analysis = observed_profile(inputs, profile_row['profile'], None,
                exports / f'repetition{repetition}_rank{rank}_on_nvtx.sqlite',
                **({'residual_policy': fake_policy} if fake_policy else {}))
            if any(f'|rank={rank}|' not in step['label'] for step in analysis['steps']):
                raise ValueError('Fake profile rank differs from the matrix identity')
            summary = summarize_steps(analysis, 5, 10, case.world, residual_kind='fake',
                                     residual_policy=fake_policy, **case_options)
            rank_summary = next(row for row in summary['ranks'] if row['rank'] == rank)
            if (len(analysis['steps']) != 15
                    or sorted(int(step['label'].split('sample=')[1]) for step in analysis['steps']) != list(range(15))):
                raise ValueError('Fake profile does not cover all fifteen capture samples')
            fake_ranks.append({**rank_summary, 'orphan_correlation_count': summary['orphan_correlation_count']})
        fake_repetitions.append({
            'repetition': repetition,
            'ranks': fake_ranks,
            'complete_steps': all(len(rank['samples']) == 10 for rank in fake_ranks),
            'orphan_correlation_count': sum(rank['orphan_correlation_count'] for rank in fake_ranks),
            'qualified_compute': all(sample['qualified'] for rank in fake_ranks for sample in rank['samples'])
                                 and all(rank['orphan_correlation_count'] == 0 for rank in fake_ranks),
        })

    cells = []
    for candidate in candidates:
        candidate_name = candidate['name']
        for repetition in (0, 1, 2):
            selected_rows = selected[repetition]['on']
            for ordinal in range(5, 15):
                ranks = traces.get((repetition, ordinal), {})
                identity = {'candidate': candidate_name, 'repetition': repetition, 'ordinal': ordinal}
                if set(ranks) != set(range(case.world)):
                    cells.append({**identity, 'status': 'INCOMPLETE_INPUT',
                                  'failure': {'type': 'IncompleteInput', 'message': 'Not every rank supplied an event-on trace'}})
                    continue
                options = {}
                if case.context_operands:
                    options.update(context_mode='formal', attention_budget=attention_budget,
                                   selected_inputs=inputs, selected_rows=selected_rows, candidate=candidate_name)
                try:
                    result = simulate_sample('event_on', repetition, ordinal, ranks, None,
                                             output / 'simulations', case=case.name, **options)
                    cells.append({**identity, 'status': 'PREDICTED', 'predicted_ms': result['predicted_ms'],
                                  'simulation': {'path': result['simulation'], 'sha256': result['simulation_sha256']}})
                except (ValueError, RuntimeError) as failure:
                    cells.append({**identity, 'status': 'FAILED',
                                  'failure': {'type': type(failure).__name__, 'message': str(failure)}})

    explanatory = []
    for repetition in (0, 1, 2):
        fake_run = next(row for row in fake_repetitions if row['repetition'] == repetition)
        for rank in range(case.world):
            fake_rank = next(row for row in fake_run['ranks'] if row['rank'] == rank)
            for phase in PHASES:
                active = median(sample['compute']['active_ms'] if phase == 'total'
                                else sample['phases'][phase]['active_ms'] for sample in fake_rank['samples'])
                elapsed = median(sample[phase] for sample in elapsed_events[repetition, rank])
                explanatory.append({'comparison': 'Unprofiled CMD event vs on_nvtx active',
                                    'repetition': repetition, 'rank': rank, 'phase': phase,
                                    **error(active, elapsed, 0.05), 'diagnostic_only': True})

    payload = {
        'schema_version': 1,
        'case': case.name,
        'fake_compute': {'repetitions': fake_repetitions},
        'explanatory_compute': explanatory,
        'cells': cells,
        'sample_inventory': prediction_sample_inventory(candidates),
        'input_sha256': dict(sorted(inputs.sources.items())),
        'limitations': limitations,
    }
    manifest_path, manifest_sha256, manifest = seal_predictions(output, plan, payload, candidates)
    return {'prediction_manifest': str(manifest_path), 'prediction_manifest_sha256': manifest_sha256,
            'prediction_inventory_complete': manifest['prediction_inventory_complete'],
            'all_cells_succeeded': manifest['all_cells_succeeded'],
            'prediction_complete': manifest['prediction_inventory_complete'] and manifest['all_cells_succeeded'],
            'prediction_candidates': candidates, 'simulation_samples': [cell for cell in cells if cell['status'] == 'PREDICTED'],
            'simulation_failures': [cell for cell in cells if cell['status'] != 'PREDICTED'],
            'limitations': limitations}


def compare_frozen_predictions(inputs, matrix, native, actual_steps, prediction, manifest, *, case_name):
    case = get_case(case_name)
    timing.require(manifest.get('all_cells_succeeded') is True,
                   'Formal comparison requires an all-succeeded prediction manifest')
    timing.require(all(cell.get('status') == 'PREDICTED' for cell in prediction['cells']),
                   'Formal comparison cannot consume failed or incomplete prediction cells')
    case_options = {} if case.name == 'dense' else {'case': case.name}
    compute = compare_compute(native, prediction['fake_compute'], (0, 1, 2), **case_options)
    candidate_results = []
    combined_rows = []
    combined_descriptive = []
    for candidate in manifest['candidates']:
        name = candidate['name']
        cells = [dict(cell, actual_ms=actual_steps[cell['repetition'], cell['ordinal']])
                 for cell in prediction['cells'] if cell['candidate'] == name]
        complete = all(cell['status'] == 'PREDICTED' for cell in cells)
        if complete:
            predicted_rows = [{'mode': 'event_on', 'candidate': name, 'repetition': cell['repetition'],
                               'ordinal': cell['ordinal'], 'actual_ms': cell['actual_ms'],
                               'predicted_ms': cell['predicted_ms']}
                              for cell in cells]
            steps = compare_steps(predicted_rows, (0, 1, 2), **case_options)
        else:
            steps = {'rows': [], 'descriptive': [], 'complete': False, 'passed': False}
        candidate_results.append({'candidate': name, 'policy': candidate['policy'],
                                  'complete': complete and steps['complete'], 'passed': steps['passed'],
                                  'cells': cells, 'steps': steps})
        for row in steps['rows']:
            combined_rows.append({**row, 'candidate': name})
        for row in steps['descriptive']:
            combined_descriptive.append({**row, 'candidate': name})
    steps = {'rows': combined_rows, 'descriptive': combined_descriptive,
             'complete': bool(candidate_results) and all(row['complete'] for row in candidate_results),
             'passed': bool(candidate_results) and all(row['passed'] for row in candidate_results)}
    return {'compute': compute, 'steps': steps, 'step_candidates': candidate_results,
            'simulation_samples': prediction['cells'], 'simulation_failures': [
                cell for cell in prediction['cells'] if cell['status'] != 'PREDICTED'],
            'explanatory_compute': prediction['explanatory_compute'],
            'limitations': list(prediction.get('limitations', []))}


def write_acceptance_opening(path, *, prediction_manifest_sha256, native_reference_sha256,
                             replay_selection_sha256, comparison_plan_sha256):
    record = {
        'schema_version': 1,
        'opened_at': datetime.now(timezone.utc).isoformat(),
        'prediction_manifest_sha256': prediction_manifest_sha256,
        'native_reference_sha256': native_reference_sha256,
        'replay_selection_sha256': replay_selection_sha256,
        'comparison_plan_sha256': comparison_plan_sha256,
    }
    write_json(path, record)
    return {**record, 'path': str(Path(path)), 'sha256': sha256(path)}


def read_acceptance_opening(path, expected, *, expected_sha256=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        timing.require(digest == expected_sha256, 'Acceptance opening changed after it was written')
    record = json.loads(raw)
    timing.require(record.get('schema_version') == 1, 'Unknown acceptance opening schema')
    for key in ('prediction_manifest_sha256', 'native_reference_sha256',
                'replay_selection_sha256', 'comparison_plan_sha256'):
        timing.require(record.get(key) == expected[key],
                       'Acceptance opening binding changed: ' + key)
    return {
        'path': str(path),
        'sha256': digest,
        **{key: record[key] for key in ('prediction_manifest_sha256', 'native_reference_sha256',
                                        'replay_selection_sha256', 'comparison_plan_sha256')},
    }

def analyze_formal(inputs, matrix, native, actual_steps, output, fake_policy=None, repetitions=(0, 1, 2), *, attention_budget=None, submitted=()):
    case = get_case(matrix.get("case", "dense"))
    case_options = {"case": case.name}
    if case.context_operands:
        bound = checked_budget(case, attention_budget, inputs, submitted=submitted)
    by_mode = {mode: {"repetitions": []} for mode in ("nvtx", "on_nvtx")}
    traces, active_traces, events = {}, {}, {}
    limitations = []
    skipped_modes = ('event_on_nvtx', 'active_on_nvtx') if case.context_operands else ()
    for mode in skipped_modes:
        limitations.append(f"{mode} simulation NOT_RUN: CP scheduling requires the qualified, unprofiled event_on trace")
    for repetition in repetitions:
        summaries = {mode: [] for mode in by_mode}
        for rank in range(case.world):
            for mode in ("on", "nvtx", "on_nvtx"):
                item = next(row for row in matrix["commands"] if (row["repetition"], row["rank"], row["mode"]) == (repetition, rank, mode))
                business, lines = capture_samples(inputs, item["rank_business"], item["trace"], rank, mode, **case_options)
                if mode in ("on", "on_nvtx"):
                    for ordinal, values in lines.items():
                        traces.setdefault(("event_" + mode, repetition, ordinal), {})[rank] = values
                    events[mode, repetition, rank] = [event_totals(sample, **case_options) for sample in business["samples"][5:]]
                if mode == "on":
                    continue
                analysis = observed_profile(inputs, item["profile"], None,
                    output / "exports" / f"repetition{repetition}_rank{rank}_{mode}.sqlite",
                    **({"residual_policy": fake_policy} if fake_policy else {}))
                if any(f"|rank={rank}|" not in step["label"] for step in analysis["steps"]):
                    raise ValueError("Fake profile rank differs from the matrix identity")
                summary = summarize_steps(analysis, 5, 10, case.world, residual_kind="fake", residual_policy=fake_policy, **case_options)
                selected = next(row for row in summary["ranks"] if row["rank"] == rank)
                if len(analysis["steps"]) != 15 or sorted(int(step["label"].split("sample=")[1]) for step in analysis["steps"]) != list(range(15)):
                    raise ValueError("Fake profile does not cover all fifteen capture samples")
                summaries[mode].append({"rank": selected, "orphans": summary["orphan_correlation_count"]})
                if mode == "on_nvtx":
                    by_ordinal = {int(step["label"].split("sample=")[1]): step for step in analysis["steps"]}
                    for sample in selected["samples"]:
                        ordinal = sample["ordinal"]
                        step = by_ordinal[ordinal]
                        step["qualified"] = sample["qualified"]
                        try:
                            corrected, projection = convert_trace(lines[ordinal], step)
                            active_traces.setdefault(("active_on_nvtx", repetition, ordinal), {})[rank] = corrected
                            write_json(output / f"projection_rep{repetition}_rank{rank}_sample{ordinal}.json", projection)
                        except ValueError as failure:
                            limitations.append(f"active_on_nvtx rep{repetition} rank{rank} sample{ordinal} NOT_RUN: {failure}")
                print("TARGET_DENSE_FAKE_ATTRIBUTED", repetition, rank, mode, flush=True)
        for mode, values in summaries.items():
            ranks = [row["rank"] for row in values]
            by_mode[mode]["repetitions"].append({"repetition": repetition, "ranks": ranks,
                "complete_steps": all(len(rank["samples"]) == 10 for rank in ranks),
                "orphan_correlation_count": sum(row["orphans"] for row in values),
                "qualified_compute": all(sample["qualified"] for rank in ranks for sample in rank["samples"])})
    compute = compare_compute(native, by_mode["on_nvtx"], repetitions, **case_options)
    explanatory = []
    for repetition in repetitions:
        for rank in range(case.world):
            for phase in PHASES:
                active = {}
                for mode, capture in by_mode.items():
                    run = next(row for row in capture["repetitions"] if row["repetition"] == repetition)
                    samples = next(row for row in run["ranks"] if row["rank"] == rank)["samples"]
                    active[mode] = median(sample["compute"]["active_ms"] if phase == "total" else sample["phases"][phase]["active_ms"] for sample in samples)
                elapsed = median(sample[phase] for sample in events["on", repetition, rank])
                for label, actual, predicted in (("CMD toggle: on_nvtx vs nvtx", active["nvtx"], active["on_nvtx"]),
                                                 ("Unprofiled CMD event vs on_nvtx active", active["on_nvtx"], elapsed)):
                    explanatory.append({"comparison": label, "repetition": repetition, "rank": rank,
                                        "phase": phase, **error(actual, predicted, 0.05), "diagnostic_only": True})
    simulations = []
    failures = []
    incomplete_active = {repetition for repetition in repetitions if any(
        set(active_traces.get(("active_on_nvtx", repetition, ordinal), {})) != set(range(case.world))
        for ordinal in range(5, 15))}
    for (mode, repetition, ordinal), ranks in sorted({**traces, **active_traces}.items()):
        if mode in skipped_modes:
            continue
        if mode == "active_on_nvtx" and repetition in incomplete_active:
            limitations.append(f"{mode} rep{repetition} sample{ordinal} NOT_RUN: diagnostic repetition has incomplete qualified conversion; no partial-window median")
            continue
        if set(ranks) != set(range(case.world)):
            limitations.append(f"{mode} rep{repetition} sample{ordinal} NOT_RUN: not every rank has qualified active conversion")
            continue
        options = dict(case_options)
        if case.context_operands:
            options.update(context_mode='formal', attention_budget=attention_budget, selected_inputs=inputs, selected_rows=[row for row in matrix['commands']
                           if row['mode'] == 'on' and row['repetition'] == repetition])
        try:
            simulations.append(simulate_sample(mode, repetition, ordinal, ranks, actual_steps[repetition, ordinal], output / "simulations", **options))
        except (ValueError, RuntimeError) as failure:
            failures.append({"mode": mode, "repetition": repetition, "ordinal": ordinal,
                "actual_ms": actual_steps[repetition, ordinal], "error": str(failure)})
            limitations.append(f"{mode} rep{repetition} sample{ordinal} simulation FAIL: {failure}; simulator unchanged")
    complete_windows = {identity for identity in {(row["mode"], row["repetition"]) for row in simulations}
                        if sorted(row["ordinal"] for row in simulations if (row["mode"], row["repetition"]) == identity) == list(range(5, 15))}
    completed = [row for row in simulations if (row["mode"], row["repetition"]) in complete_windows]
    overlap = None
    if case.overlap_grad_reduce:
        observations = {(row["repetition"], row["ordinal"]): row["ranks"] for row in native["overlap_samples"]}
        comparisons = []
        for sample in simulations:
            if sample["mode"] != "event_on":
                continue
            comparison = compare_overlap(observations[sample["repetition"], sample["ordinal"]],
                                         read_json(sample["simulation"]), case)
            comparisons.append({"mode": sample["mode"], "repetition": sample["repetition"],
                                "ordinal": sample["ordinal"], **comparison})
        complete = {(row["repetition"], row["ordinal"]) for row in comparisons} == {
            (rep, ordinal) for rep in (0, 1, 2) for ordinal in range(5, 15)}
        overlap = {"samples": comparisons, "complete": complete,
                   "simulated_serialized": all(row["simulated_serialized"] for row in comparisons),
                   "exact_bucket_match": complete and all(row["exact_bucket_match"] for row in comparisons),
                   "thresholds": None,
                   "native_timing_basis": (NATIVE_BUCKET_TIMING_BASIS + " Hidden time is the intersection of this "
                       "interval with same-rank GPU compute activity. The marker follows the host launch "
                       "sample; there is no calibrated shared clock.")}
    native_label = "native_dw" if case.name == "dense" else "native_reference"
    result = {"attribution": {native_label: native, "fake_nvtx": by_mode["nvtx"], "fake_on_nvtx": by_mode["on_nvtx"]},
            "compute": compute, "explanatory_compute": explanatory,
            "steps": compare_steps(completed, repetitions, **case_options), "simulation_samples": simulations,
            "simulation_failures": failures, "limitations": limitations}
    if case.context_operands:
        result['harness_source_drift'] = {**matrix['prerequisite_evidence']['harness_source_drift'],
                                          'attention_budget': bound.source_drift}
    if overlap is not None:
        result["overlap_structure"] = overlap
    return result


def analyze_admission(inputs, matrix, output, *, attention_budget=None):
    case = get_case(matrix.get("case", "dense"))
    if case.context_operands and (inputs is None or not inputs.context_bindings or attention_budget is None):
        raise ValueError('Generic admission does not bind CP sidecars or prices; use simulate_sample for structural replay')
    # A release resolver has already validated the plan before selecting attempt paths.
    options = {} if case.name == "dense" else {"case": case.name}
    simulation_options = options.copy()
    selected = [row for row in matrix["commands"] if row["repetition"] == 0 and row["mode"] == "on"]
    if sorted(row["rank"] for row in selected) != list(range(case.world)):
        raise ValueError("Admission requires repetition-0 on from every case rank")
    if case.context_operands:
        checked_budget(case, attention_budget, inputs)
        simulation_options.update(context_mode='formal', attention_budget=attention_budget, selected_inputs=inputs, selected_rows=selected)
    samples = defaultdict(dict)
    for row in selected:
        _, traces = capture_samples(inputs, row["rank_business"], row["trace"], row["rank"], "on", **options)
        for ordinal, lines in traces.items():
            samples[ordinal][row["rank"]] = lines
    if set(samples) != set(range(5, 15)):
        raise ValueError("Admission must retain all ten measured samples")
    simulations, failures = [], []
    for ordinal, ranks in sorted(samples.items()):
        try:
            simulations.append(simulate_sample("event_on", 0, ordinal, ranks, None, output / "simulations", **simulation_options))
        except (ValueError, RuntimeError) as failure:
            failures.append({"repetition": 0, "ordinal": ordinal, "error": str(failure)})
    return {"simulation_samples": simulations, "simulation_failures": failures,
        "simulation_admission_completed": len(simulations) == 10 and not failures,
        "limitations": ["Admission tests simulator support only. Native timing and Q6 verdicts are not inferred; no native step reference is substituted."]}


def preview(inputs, actual_steps, native_compute, output):
    traces = {}
    explanatory = []
    for rank in range(4):
        directory = Path(f"target_dense_timing_fit_20261119zzdj_rank{rank}") / f"rank{rank}"
        business, lines = capture_samples(inputs, directory / "business.json", directory / f"rank{rank}.txt", rank, "on_nvtx")
        actual_rank = next(row for row in native_compute["repetitions"][0]["ranks"] if row["rank"] == rank)
        event_samples = [event_totals(sample) for sample in business["samples"][5:]]
        for phase in PHASES:
            actual = (actual_rank["compute_active_median_ms"] if phase == "total"
                      else actual_rank["phase_active_medians_ms"][phase])
            explanatory.append({"comparison": "DIAGNOSTIC zzdj event vs unqualified dl active",
                "repetition": 0, "rank": rank, "phase": phase,
                **error(actual, median(sample[phase] for sample in event_samples), 0.05), "diagnostic_only": True})
        for ordinal, values in lines.items():
            traces.setdefault(ordinal, {})[rank] = values
    samples = [simulate_sample("event_on_nvtx", 0, ordinal, ranks, actual_steps[0, ordinal], output / "simulations")
               for ordinal, ranks in sorted(traces.items())]
    return {"steps": compare_steps(samples, (0,)), "explanatory_compute": explanatory}


def main():
    os.umask(0o022)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--kind", choices=("native", "formal", "predict", "preview", "admission"), default="preview")
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--native-marker")
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--matrix-sha256")
    parser.add_argument("--attention-budget", type=Path)
    parser.add_argument("--attention-budget-sha256")
    parser.add_argument("--data-root", type=Path, default=Path("/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119"))
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--fake-residual-policy", type=Path)
    parser.add_argument("--native-residual-policy", type=Path)
    options = parser.parse_args()
    if options.job_plan and (not options.plan_sha256 or sha256(options.job_plan) != options.plan_sha256):
        raise ValueError("CPU analysis requires the exact source-bound job plan")
    plan = read_json(options.job_plan) if options.job_plan else None
    case = get_case(plan.get("case", "dense") if plan else options.case)
    native_marker = (plan.get("native_marker") if plan else options.native_marker) or case.native_timing_marker
    case_options = {"case": case.name}
    prerequisite_options = {"case": case.name, "native_marker": native_marker}
    if plan:
        from submit_target_dense_q6_analysis import require_prerequisites, verify_sources

        verify_sources(plan["source_sha256"])
        if plan["kind"] == "native":
            require_prerequisites("native", Path(plan["task_directory"]), plan["matrix_marker"], **prerequisite_options)
        options.kind = plan["kind"]
        options.data_root = Path(plan["data_root"])
        options.output_directory = Path(plan["output_directory"])
        options.fake_residual_policy = Path(plan["fake_residual_policy"]) if plan.get("fake_residual_policy") else None
        options.native_residual_policy = Path(plan["native_residual_policy"]) if plan.get("native_residual_policy") else None
    if options.output_directory is None:
        parser.error("--output-directory or --job-plan is required")
    if not plan and options.kind == "native":
        from submit_target_dense_q6_analysis import require_prerequisites

        matrix_path = options.matrix or TASK / f"{case.prefix}_timing_plan_{case.marker}.json"
        require_prerequisites(options.kind, TASK, read_json(matrix_path)["marker"], **prerequisite_options)
    if case.name != "dense" and options.kind == "preview":
        raise ValueError("Legacy Dense diagnostic preview requires the dense case")
    output = options.output_directory.resolve()
    if plan:
        output.relative_to(CLOUD_BASE)
    inputs = Inputs(options.data_root)
    selection = None
    budget = None
    if case.context_operands:
        timing.require(options.kind in ('admission', 'formal', 'predict'), 'CP numerical analysis requires a released replay and an independent price freeze')
    if options.kind in ("formal", "admission", "predict"):
        expected = plan["matrix_sha256"] if plan else options.matrix_sha256
        timing.require(expected, "Replay analysis needs the frozen matrix SHA-256")
        release = MatrixRelease(plan["matrix"] if plan else options.matrix, expected, cloud=True, locate=inputs.resolve)
        timing.require(case == release.case, "Foreign matrix case")
        selection = release.resolve(options.kind, native_marker)
        timing.require(not plan or selection == plan["replay_release"], "Selected replay release changed since CPU submission")
        if case.context_operands:
            binding = (plan.get('attention_budget') or {}) if plan else dict(path=options.attention_budget, sha256=options.attention_budget_sha256)
            inputs.context_bindings = {r: release.context_binding(r) for r in range(case.world)}
            budget = formal_budget(case, binding.get('path'), binding.get('sha256'), inputs.context_bindings[0]['qualification_sha256'],
                                   set(release.plan['source_sha256'].values()) | set(selection['artifacts'].values()),
                                   submitted=plan['source_sha256'] if plan else ())
            timing.require(not plan or budget == binding, 'Submitted budget differs from the released qualification')
        inputs.expected.update({str(inputs.resolve(k)): v for k, v in selection["artifacts"].items()})
        matrix = {**release.plan, "commands": selection["commands"]}
        if options.kind == "formal":
            reference = release.plan["prerequisite_evidence"]["native_timing_reference"]
            alias = CLOUD_BASE / f"{case.prefix}_native_timing_{native_marker}" / "native_controls.json"
            inputs.expected[str(inputs.resolve(alias))] = release.plan["source_sha256"][reference["business"]]
    if options.kind in ("native", "formal"):
        task = Path(plan["task_directory"]) if plan else TASK
        owner = (reference["submission"] if options.kind == "formal" else
                 task / f"{case.prefix}_native_timing_submission_{native_marker}.json")
        native_policy = capture_residual_policy(inputs, case, "native", options.native_residual_policy, owner)
    if options.kind in ("formal", "predict"):
        policy = capture_residual_policy(inputs, case, "fake", options.fake_residual_policy, matrix)
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "kind": options.kind, "python": sys.version,
              "case": case.name,
              "created_at": datetime.now(timezone.utc).isoformat(), "phase_mapping": {phase: sorted(names) for phase, names in case.phases.items()},
              "scope": f"Target {case.name} formal Q6 comparison; final acceptance remains with the lead.",
              "compute_total_scope": "Existing CMD-owned compute union over the complete step, formed independently of phases; residuals remain a separate audited quantity. The residual rule changes qualification, not attribution.",
              "q6_complete": False, "q6_passed": False, "limitations": []}
    if selection:
        report["repetition_placements"] = selection["placements"]
        report["release_sha256"] = selection["chain"]
    try:
        if options.kind == "preview":
            report["scope"] = "DIAGNOSTIC ONLY: zzdj on_nvtx is Nsight-perturbed, not a formal event_on input. dl compute is not residual-qualified."
            report["manifest"] = inputs.verify_manifest()
        if case.overlap_grad_reduce:
            report["limitations"].append("Overlap structural timings are descriptive; native NVTX launch markers follow the capture launch timestamp and are used as per-bucket clock anchors. Native GPU compute intervals and simulated coarse compute spans have different granularity; no calibrated clock-alignment error or structural tolerance is inferred.")
            report["limitations"].append("Overlap native residuals require an explicit case-bound policy; unexplained native work prevents compute qualification.")
        prediction = None
        prediction_manifest_data = None
        if options.kind == "formal" and case.acceptance_contract is not None:
            binding = plan.get("prediction_manifest") if plan else None
            timing.require(isinstance(binding, dict) and binding.get("path") and binding.get("sha256"),
                           "Empirical comparison requires a sealed prediction manifest")
            prediction_manifest_data, prediction = prediction_manifest(
                binding["path"], binding["sha256"], case=case.name,
                matrix_sha256=plan["matrix_sha256"] if plan else options.matrix_sha256,
                replay_release_sha256=json_sha256(selection),
                source_sha256=plan.get("prediction_source_sha256") if plan else None,
                attention_budget=(plan.get("attention_budget") if plan else None),
                require_all_succeeded=True)
            report["prediction_manifest"] = binding
        if options.kind not in ("native", "admission", "predict"):
            business_path = TASK / "target_dense_native_off_business_20261118ac.json"
            verified_path = TASK / "target_dense_native_off_verified_20261118af.json"
            if options.kind != "preview":
                business_path = TASK / f"{case.prefix}_native_timing_business_{native_marker}.json"
                verified_path = TASK / f"{case.prefix}_native_timing_verified_{native_marker}.json"
            actual, reference = native_steps(inputs, business_path, verified_path, **case_options)
            report["native_step_reference"] = reference
        native = None
        if options.kind in ("native", "formal"):
            directory = CLOUD_BASE / f"{case.prefix}_native_timing_{native_marker}"
            native = attribute_native(inputs, directory, output / "native", residual_policy=native_policy, **case_options)
            report["attribution"] = {"native_reference": native}
            report["native_compute_qualified"] = native["qualified_compute"]
        if options.kind == "admission":
            report.update(analyze_admission(inputs, matrix, output, **({"attention_budget": budget} if budget else {})))
        elif options.kind == "predict":
            if budget:
                report['attention_budget'] = budget
            report.update(predict_empirical(inputs, matrix, output, plan or {
                'case': case.name, 'matrix_sha256': options.matrix_sha256,
                'replay_release': selection, 'source_sha256': inputs.sources,
                'attention_budget': budget}, policy))
            report["prediction_complete"] = report["prediction_complete"] and not report["simulation_failures"]
        elif options.kind == "formal":
            if budget:
                report['attention_budget'] = budget
            if case.acceptance_contract is not None:
                opening_path = output / 'acceptance-opening.json'
                opening_bindings = {
                    'prediction_manifest_sha256': plan['prediction_manifest']['sha256'],
                    'native_reference_sha256': json_sha256({'native': native, 'steps': actual}),
                    'replay_selection_sha256': json_sha256(selection),
                    'comparison_plan_sha256': options.plan_sha256 or sha256(options.job_plan),
                }
                opening_written = write_acceptance_opening(opening_path, **opening_bindings)
                opening = read_acceptance_opening(opening_path, opening_bindings,
                                                  expected_sha256=opening_written['sha256'])
                report['acceptance_opening'] = opening
                report.update(compare_frozen_predictions(inputs, matrix, native, actual, prediction,
                                                         prediction_manifest_data, case_name=case.name))
            else:
                report.update(analyze_formal(inputs, matrix, native, actual, output, policy,
                    **({'attention_budget': budget, 'submitted': plan['source_sha256'] if budget else ()} if budget else {})))
            report["q6_complete"] = report["compute"]["complete"] and report["steps"]["complete"]
            report["q6_passed"] = report["compute"]["passed"] and report["steps"]["passed"]
            if case.overlap_grad_reduce:
                report["q6_complete"] &= report["overlap_structure"]["complete"]
                report["q6_passed"] &= (report["overlap_structure"]["exact_bucket_match"]
                                        and report["overlap_structure"]["simulated_serialized"])
            if policy is None:
                report["limitations"].append("Fake residual allowances are not inherited from native; any fake out-of-CMD work stays unexplained until independently source-bound policy evidence is supplied.")
        if options.kind == "preview":
            native_compute = inputs.json(TASK / "target_dense_native_nvtx_compute_20261119dl.json")
            report["attribution"] = {"native_dl_diagnostic_unqualified": native_compute}
            report.update(preview(inputs, actual, native_compute, output))
            report["limitations"].append("No staged Nsight profiles: fake GPU-active compute and active_on_nvtx conversion are NOT_RUN.")
        if case.family != "dense":
            report["residual_policy_status"] = {"native": case.residual_policies["native"] is not None or options.native_residual_policy is not None,
                "fake": case.residual_policies["fake"] is not None or options.fake_residual_policy is not None}
            if not all(report["residual_policy_status"].values()):
                report["limitations"].append("Qwen compute cannot qualify without independent accepted native and fake case policies. Complete per-sample out-of-CMD launch provenance is retained in attribution and .launches.json files.")
        report["execution_completed"] = (report["simulation_admission_completed"] if options.kind == "admission" else True)
    except Exception as failure:
        report.update(execution_completed=False, failure={"type": type(failure).__name__, "message": str(failure)})
        raise
    finally:
        report["input_sha256"] = inputs.sources
        if plan:
            report["source_hashes_unchanged"] = all(timing.verify_hashes(plan["source_sha256"]).values())
            if not report["source_hashes_unchanged"]:
                report.update(execution_completed=False, q6_complete=False, q6_passed=False)
        write_json(output / "analysis.json", report)
        with (output / "analysis.md").open("x") as stream:
            stream.write(render_markdown(report))
        if plan:
            write_json(plan["local_report"], report)
    if not report.get("execution_completed"):
        return 1
    print("TARGET_DENSE_Q6_ANALYSIS_COMPLETED", options.kind, "q6_passed=" + str(report["q6_passed"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
