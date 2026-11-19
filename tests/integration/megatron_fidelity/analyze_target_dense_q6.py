"""Analyze target Dense native/formal captures, or a clearly labelled local preview."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sqlite3
import subprocess
import sys

from analyze_nsys_launches import analyze
from analyze_old_dense_native_controls import PHASE_OPERATIONS, export_commands, summarize_steps
from build_active_compute_trace import convert_trace, trace_utils
from prepare_old_dense_simulation import rebase_step_trace
from target_dense_q6 import PHASES, compare_compute, compare_steps, error, render_markdown, spread
import target_dense_timing_matrix as timing


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
CLOUD_BASE = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
PYTHON = "/data/ycfeng/envs/megatron-core020-cu130/bin/python"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as output:
        os.fchmod(output.fileno(), 0o644)
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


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
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError("Input hash differs from its retained evidence: " + str(path))
        self.sources[str(path)] = actual
        return path

    def json(self, filename, expected=None):
        return read_json(self.bind(filename, expected))

    def verify_manifest(self):
        path = self.root / "MANIFEST.json"
        if not path.exists():
            raise ValueError("Local preview requires the staged sha256 manifest")
        manifest = self.json(path)
        for filename, metadata in manifest["files"].items():
            self.bind(filename, metadata["sha256"])
        return {"manifest": str(path), "verified_files": len(manifest["files"])}


def native_steps(inputs, business_path, verified_path):
    verified = inputs.json(verified_path)
    if not verified.get("passed"):
        raise ValueError("Native trace-off reference must be independently verified")
    business = inputs.json(business_path, verified["business_sha256"])
    if (not business.get("execution_completed")
            or (business["warmup_steps"], business["measured_steps"], business["repetitions"]) != (5, 10, 3)
            or sorted(row["repetition"] for row in business["commands"]) != [0, 1, 2]):
        raise ValueError("Native trace-off reference is not the complete accepted protocol")
    samples = {}
    for run in business["commands"]:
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
                or (sample["forward_count"], sample["backward_count"], sample["optimizer_count"]) != (4, 4, 1)
                for ordinal, sample in enumerate(report["samples"])):
                raise ValueError("Native step sample membership or work counts changed")
            rank_samples[rank] = report["samples"]
        if set(rank_samples) != set(range(4)):
            raise ValueError("Native step reference needs all four ranks")
        values = []
        for ordinal in range(5, 15):
            value = max(rank_samples[rank][ordinal]["wall_ms"] for rank in range(4))
            samples[run["repetition"], ordinal] = value
            values.append(value)
        if values != run["distributed_step_ms"]:
            raise ValueError("Native distributed step is not the maximum rank completion")
    medians = [median(samples[repetition, ordinal] for ordinal in range(5, 15)) for repetition in range(3)]
    return samples, {"mode": "off", "distributed_step": "maximum corresponding rank completion",
                     "repetition_medians_ms": medians, "descriptive": spread(medians)}


def observed_profile(inputs, profile, database, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if database is not None and inputs.resolve(database).is_file():
        database = inputs.bind(database)
    else:
        profile = inputs.bind(profile)
        database = destination
        command = ["nsys", "export", "--type=sqlite", "--output=" + str(database), str(profile)]
        with destination.with_suffix(".export.log").open("x") as output:
            subprocess.run(command, check=True, stdout=output, stderr=subprocess.STDOUT)
    with sqlite3.connect("file:" + str(Path(database).resolve()) + "?mode=ro", uri=True) as connection:
        result = analyze(connection, "dense_native_sample")
    return result


def attribute_native(inputs, directory, output):
    native = inputs.json(Path(directory) / "native_controls.json")
    if (native["warmup_steps"], native["measured_steps"]) != (5, 10):
        raise ValueError("Native compute reference must preserve the five/ten window")
    commands = export_commands(native, Path(directory))
    if any(row["world_size"] != 4 for row in commands) or len(commands) != 3:
        raise ValueError("Native Dense compute reference must be three four-rank repetitions")
    repetitions = []
    for command in commands:
        tag = command["tag"]
        analysis = observed_profile(inputs, Path(directory) / (tag + ".nsys-rep"),
                                    Path(directory) / (tag + ".sqlite"), output / (tag + ".sqlite"))
        summary = summarize_steps(analysis, 5, 10, 4, residual_kind="native")
        summary.update(repetition=command["repetition"], tag=tag)
        repetitions.append(summary)
        print("TARGET_DENSE_NATIVE_ATTRIBUTED", tag, summary["qualified_compute"], flush=True)
    return {"repetitions": repetitions, "qualified_compute": all(row["qualified_compute"] for row in repetitions)}


def capture_samples(inputs, business_path, trace_path, rank, mode):
    business = inputs.json(business_path)
    trace = inputs.bind(trace_path)
    lines = trace.read_text().splitlines()
    row = {"rank": rank, "mode": mode, "expected": timing.expected_counts(rank, mode)}
    timing.validate_capture(business, row, lines)
    grouped = defaultdict(list)
    if mode in ("on", "on_nvtx"):
        parsed = [(line, *trace_utils.parse_trace_line(line)[1:]) for line in lines]
        offsets = {name: min(fields["batch_id"] for _, operation, fields in parsed if operation == name)
                   for _, name, _ in parsed}
        for line, name, fields in parsed:
            width = 1 if name in ("dp_allreduce", "optimizer_step") else 4
            ordinal = 5 + (fields["batch_id"] - offsets[name]) // width
            if ordinal not in range(5, 15):
                raise ValueError("Trace command is outside the measured window")
            grouped[ordinal].append(line)
        for sample in business["samples"][5:]:
            business_traces = {command["trace"] for command in sample["commands"]}
            if not business_traces <= set(grouped[sample["ordinal"]]):
                raise ValueError("Trace commands do not match their exact business sample")
    return business, grouped


def event_totals(sample):
    operations = defaultdict(float)
    for command in sample["commands"]:
        _, name, fields = trace_utils.parse_trace_line(command["trace"])
        if name != command["name"] or fields["duration"] != command["duration_ms"]:
            raise ValueError("CMD event duration differs from its trace record")
        operations[command["name"]] += command["duration_ms"]
    unclassified = set(operations) - set().union(*PHASE_OPERATIONS.values())
    if unclassified:
        raise ValueError("Unclassified event compute operations: " + str(unclassified))
    phases = {phase: sum(operations[name] for name in names) for phase, names in PHASE_OPERATIONS.items()}
    return {"total": sum(operations.values()), **phases}


def prepare_sample(lines_by_rank, directory):
    traces = directory / "traces"
    schedule = directory / "schedule"
    traces.mkdir(parents=True, exist_ok=False)
    schedule.mkdir()
    rebased = {}
    for rank in range(4):
        rebased[rank], _ = rebase_step_trace(lines_by_rank[rank])
        with (traces / f"rank{rank}.txt").open("x") as output:
            output.write("\n".join(rebased[rank]) + "\n")
    for stage in (0, 1):
        signatures = [[(name, fields["batch_id"], fields["mg_state"])
                       for _, name, fields in map(trace_utils.parse_trace_line, rebased[rank])]
                      for rank in (2 * stage, 2 * stage + 1)]
        if signatures[0] != signatures[1]:
            raise ValueError("Same-stage rank schedules differ")
        stage_lines = []
        for line in rebased[2 * stage]:
            _, name, fields = trace_utils.parse_trace_line(line)
            keys = ("batch_id", "mg_state", "description", "group_kind", "input__shape", "input__dtype")
            values = ",".join(f"{key}={fields.get(key)}" for key in keys)
            stage_lines.append(f"stage:{stage}:{name}({values},duration=None)")
        with (schedule / f"stage{stage}_scheduling_plan.txt").open("x") as output:
            output.write("\n".join(stage_lines) + "\n")
    return traces, schedule


def simulate_sample(mode, repetition, ordinal, lines_by_rank, actual_ms, output, python=PYTHON):
    directory = output / mode / f"repetition{repetition}_sample{ordinal}"
    traces, schedule = prepare_sample(lines_by_rank, directory)
    destination = directory / "simulation.json"
    command = [python, "-B", str(Path(__file__).with_name("simulate_trace_step.py")),
               "--trace-directory", str(traces), "--schedule-directory", str(schedule), "--report", str(destination),
               "--world-size", "4", "--local-size", "4", "--pp-size", "2", "--tp-size", "1", "--exp-size", "1", "--microbatches", "4"]
    env = dict(os.environ, SIMULATOR_HARDWARE_TYPE="H800_SXM", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with (directory / "simulation.log").open("x") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Simulator exited {completed.returncode}; evidence: {directory / 'simulation.log'}")
    simulation = read_json(destination)
    if not simulation["execution_completed"] or simulation["backend"] != "analytical":
        raise ValueError("Simulator did not complete the unchanged analytical path")
    return {"mode": mode, "repetition": repetition, "ordinal": ordinal, "actual_ms": actual_ms,
            "predicted_ms": simulation["distributed_step_ms"], "command": command,
            "simulation": str(destination), "simulation_sha256": sha256(destination)}


def analyze_formal(inputs, matrix, native, actual_steps, output, fake_policy=None, repetitions=(0, 1, 2)):
    by_mode = {mode: {"repetitions": []} for mode in ("nvtx", "on_nvtx")}
    traces, active_traces, events = {}, {}, {}
    limitations = []
    for repetition in repetitions:
        summaries = {mode: [] for mode in by_mode}
        for rank in range(4):
            for mode in ("on", "nvtx", "on_nvtx"):
                item = next(row for row in matrix["commands"] if (row["repetition"], row["rank"], row["mode"]) == (repetition, rank, mode))
                business, lines = capture_samples(inputs, item["rank_business"], item["trace"], rank, mode)
                if mode in ("on", "on_nvtx"):
                    for ordinal, values in lines.items():
                        traces.setdefault(("event_" + mode, repetition, ordinal), {})[rank] = values
                    events[mode, repetition, rank] = [event_totals(sample) for sample in business["samples"][5:]]
                if mode == "on":
                    continue
                analysis = observed_profile(inputs, item["profile"], None,
                    output / "exports" / f"repetition{repetition}_rank{rank}_{mode}.sqlite")
                if any(f"|rank={rank}|" not in step["label"] for step in analysis["steps"]):
                    raise ValueError("Fake profile rank differs from the matrix identity")
                summary = summarize_steps(analysis, 5, 10, 4, residual_kind="fake", residual_policy=fake_policy)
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
    compute = compare_compute(native, by_mode["on_nvtx"], repetitions)
    explanatory = []
    for repetition in repetitions:
        for rank in range(4):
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
        set(active_traces.get(("active_on_nvtx", repetition, ordinal), {})) != set(range(4))
        for ordinal in range(5, 15))}
    for (mode, repetition, ordinal), ranks in sorted({**traces, **active_traces}.items()):
        if mode == "active_on_nvtx" and repetition in incomplete_active:
            limitations.append(f"{mode} rep{repetition} sample{ordinal} NOT_RUN: diagnostic repetition has incomplete qualified conversion; no partial-window median")
            continue
        if set(ranks) != set(range(4)):
            limitations.append(f"{mode} rep{repetition} sample{ordinal} NOT_RUN: not every rank has qualified active conversion")
            continue
        try:
            simulations.append(simulate_sample(mode, repetition, ordinal, ranks, actual_steps[repetition, ordinal], output / "simulations"))
        except (ValueError, RuntimeError) as failure:
            failures.append({"mode": mode, "repetition": repetition, "ordinal": ordinal,
                "actual_ms": actual_steps[repetition, ordinal], "error": str(failure)})
            limitations.append(f"{mode} rep{repetition} sample{ordinal} simulation FAIL: {failure}; simulator unchanged")
    complete_windows = {identity for identity in {(row["mode"], row["repetition"]) for row in simulations}
                        if sorted(row["ordinal"] for row in simulations if (row["mode"], row["repetition"]) == identity) == list(range(5, 15))}
    completed = [row for row in simulations if (row["mode"], row["repetition"]) in complete_windows]
    return {"attribution": {"native_dw": native, "fake_nvtx": by_mode["nvtx"], "fake_on_nvtx": by_mode["on_nvtx"]},
            "compute": compute, "explanatory_compute": explanatory,
            "steps": compare_steps(completed, repetitions), "simulation_samples": simulations,
            "simulation_failures": failures, "limitations": limitations}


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
    parser.add_argument("--kind", choices=("native", "formal", "preview"), default="preview")
    parser.add_argument("--data-root", type=Path, default=Path("/data/ycfeng/tmp/sc26-dense-compare-inputs-20261119"))
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--fake-residual-policy", type=Path)
    parser.add_argument("--partial-formal", action="store_true")
    options = parser.parse_args()
    if options.job_plan and (not options.plan_sha256 or sha256(options.job_plan) != options.plan_sha256):
        raise ValueError("CPU analysis requires the exact source-bound job plan")
    plan = read_json(options.job_plan) if options.job_plan else None
    if plan:
        from submit_target_dense_q6_analysis import require_prerequisites, verify_sources

        verify_sources(plan["source_sha256"])
        require_prerequisites(plan["kind"], Path(plan["task_directory"]), plan["matrix_marker"])
        options.kind = plan["kind"]
        options.data_root = Path(plan["data_root"])
        options.output_directory = Path(plan["output_directory"])
        options.fake_residual_policy = Path(plan["fake_residual_policy"]) if plan.get("fake_residual_policy") else None
    if options.output_directory is None:
        parser.error("--output-directory or --job-plan is required")
    if not plan and options.kind in ("native", "formal"):
        from submit_target_dense_q6_analysis import require_prerequisites

        require_prerequisites(options.kind)
    output = options.output_directory.resolve()
    if plan:
        output.relative_to(CLOUD_BASE)
    output.mkdir(parents=True, exist_ok=False)
    inputs = Inputs(options.data_root)
    report = {"schema_version": 1, "kind": options.kind, "python": sys.version,
              "created_at": datetime.now(timezone.utc).isoformat(), "phase_mapping": {phase: sorted(names) for phase, names in PHASE_OPERATIONS.items()},
              "scope": "Target Dense formal Q6 comparison; final acceptance remains with the lead.",
              "compute_total_scope": "Existing CMD-owned compute union over the complete step, formed independently of phases; residuals remain a separate audited quantity. The residual rule changes qualification, not attribution.",
              "q6_complete": False, "q6_passed": False, "limitations": []}
    try:
        if options.kind == "preview":
            report["scope"] = "DIAGNOSTIC ONLY: zzdj on_nvtx is Nsight-perturbed, not a formal event_on input. dl compute is not residual-qualified."
            report["manifest"] = inputs.verify_manifest()
        if options.kind != "native":
            actual, reference = native_steps(inputs, TASK / "target_dense_native_off_business_20261118ac.json",
                                              TASK / "target_dense_native_off_verified_20261118af.json")
            report["native_step_reference"] = reference
        if options.kind in ("native", "formal"):
            native = attribute_native(inputs, CLOUD_BASE / "target_dense_native_nvtx_20261119dw", output / "native")
            report["attribution"] = {"native_dw": native}
            report["native_compute_qualified"] = native["qualified_compute"]
        if options.kind == "formal":
            matrix = inputs.json(Path(plan["matrix"]) if plan else timing.DEFAULT_MATRIX)
            if sorted(row["trace"] for row in matrix["commands"] if row["mode"] == "on") != sorted(matrix["formal_simulator_inputs"]):
                raise ValueError("Formal simulator inputs differ from the settled on-only matrix")
            policy = inputs.json(options.fake_residual_policy) if options.fake_residual_policy else None
            report.update(analyze_formal(inputs, matrix, native, actual, output, policy))
            report["q6_complete"] = report["compute"]["complete"] and report["steps"]["complete"]
            report["q6_passed"] = report["compute"]["passed"] and report["steps"]["passed"]
            if policy is None:
                report["limitations"].append("Fake residual allowances are not inherited from native; any fake out-of-CMD work stays unexplained until independently source-bound policy evidence is supplied.")
        elif options.kind == "preview":
            native_compute = inputs.json(TASK / "target_dense_native_nvtx_compute_20261119dl.json")
            report["attribution"] = {"native_dl_diagnostic_unqualified": native_compute}
            report.update(preview(inputs, actual, native_compute, output))
            report["limitations"].append("No staged Nsight profiles: fake GPU-active compute and active_on_nvtx conversion are NOT_RUN.")
            if options.partial_formal:
                matrix = inputs.json(timing.DEFAULT_MATRIX)
                selected = [row for row in matrix["commands"] if row["repetition"] == 0 and row["mode"] == "on"]
                if not all(inputs.resolve(row["rank_business"]).is_file() and inputs.resolve(row["trace"]).is_file() for row in selected):
                    report["limitations"].append("Partial formal repetition-0 event_on preview NOT_RUN: all four on directories are not staged.")
                else:
                    ranks_by_sample = defaultdict(dict)
                    for row in selected:
                        _, lines = capture_samples(inputs, row["rank_business"], row["trace"], row["rank"], "on")
                        for ordinal, values in lines.items():
                            ranks_by_sample[ordinal][row["rank"]] = values
                    simulations = [simulate_sample("event_on", 0, ordinal, ranks, actual[0, ordinal], output / "partial_formal")
                                   for ordinal, ranks in sorted(ranks_by_sample.items())]
                    report["partial_formal_preview"] = compare_steps(simulations, (0,))
        report["execution_completed"] = True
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
