"""Export recorded native controls and qualify every distributed rank and step."""

import argparse
import json
from pathlib import Path
from statistics import median
import sqlite3
import subprocess
import sys

from analyze_nsys_launches import analyze, summarize


PHASE_OPERATIONS = {
    "forward": {"get_batch", "forward_step", "loss_func"},
    "backward": {"backward_step", "dp_allreduce", "ep_allreduce", "tp_allreduce", "finalize_model_grads"},
    "optimizer": {"optimizer_step"},
}


def summarize_steps(analysis, warmup_steps, measured_steps, world_size, residual_kind=None, residual_policy=None, case="dense"):
    """Preserve every step and refuse to qualify incomplete launch attribution."""
    results = []
    from target_timing_cases import get_case

    configuration = get_case(case)
    phase_membership = PHASE_OPERATIONS if configuration.family == "dense" else configuration.phases
    for step in analysis["steps"]:
        fields = dict(part.split("=", 1) for part in step["label"].split("|")[1:])
        ordinal = int(fields["sample"])
        measured = ordinal >= warmup_steps
        phase_operations = set().union(*phase_membership.values())
        unclassified_compute = [row for row in step["activities"]
            if row["kind"] == "compute" and row["op"] not in phase_operations]
        residual = None
        if residual_kind is not None and measured:
            from target_dense_residuals import explain_case, explain_fake, explain_native

            if (configuration.family == "dense" and not configuration.dense_te
                    and (residual_policy is None or residual_kind == "fake")):
                residual = (explain_native(step, int(fields["rank"])) if residual_kind == "native"
                            else explain_fake(step, int(fields["rank"]), residual_policy))
            else:
                residual = explain_case(step, int(fields["rank"]), configuration, residual_kind, residual_policy)
        attribution_qualified = (residual["qualified"] and bool(step["activities"]) and not analysis["orphan_correlations"]
                                 if residual is not None else step["qualified"])
        results.append({
            "rank": int(fields["rank"]), "ordinal": ordinal,
            "measured": measured, "host_ms": step["host_ms"],
            "compute": step["compute"], "communication": step["communication"],
            "phases": {phase: summarize([row for row in step["activities"]
                if row["kind"] == "compute" and row["op"] in operations])
                for phase, operations in phase_membership.items()},
            "unknown_activity_count": len(step["unknown_activities"]),
            "unknown_kernel_count": len(step["unknown_kernels"]),
            "unknown_activity_examples": step["unknown_activities"][:8] if measured else [],
            "out_of_cmd_activities": step["unknown_activities"] if measured else [],
            "unclassified_compute_count": len(unclassified_compute),
            "unclassified_compute_examples": unclassified_compute[:8],
            "qualified": attribution_qualified and not unclassified_compute,
            **({"residual": residual} if residual is not None else {}),
        })
    expected = {(rank, ordinal) for rank in range(world_size)
                for ordinal in range(warmup_steps + measured_steps)}
    identities = [(step["rank"], step["ordinal"]) for step in results]
    complete = len(identities) == len(set(identities)) and set(identities) == expected
    qualified = complete and all(step["qualified"] for step in results if step["measured"])
    ranks = []
    for rank in range(world_size):
        samples = sorted((step for step in results if step["rank"] == rank and step["measured"]),
                         key=lambda step: step["ordinal"])
        ranks.append({"rank": rank, "samples": samples,
            "compute_active_median_ms": median(step["compute"]["active_ms"] for step in samples)
                if samples else None,
            "phase_active_medians_ms": {phase: median(step["phases"][phase]["active_ms"]
                for step in samples) if samples else None for phase in phase_membership}})
    return {"complete_steps": complete, "qualified_compute": qualified, "ranks": ranks,
            "orphan_correlation_count": len(analysis["orphan_correlations"]),
            "scope": "Launch attribution only; unexplained work prevents compute acceptance."}


def export_commands(native, cloud):
    """Use completed runner records to identify each required native profile."""
    if not native.get("execution_completed") or native["repetitions"] != 3:
        raise ValueError("Native controls must complete the accepted three repetitions before analysis")
    cases = set(native["cases"]) if "cases" in native else {None}
    profiles = [item for item in native["commands"] if item["mode"] in ("nvtx", "on_nvtx")]
    expected = {(case, repetition) for case in cases for repetition in range(native["repetitions"])}
    identities = [(item.get("case"), item["repetition"]) for item in profiles]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("Native profiles have missing, duplicate or unexpected case/repetition identities")
    commands = []
    for item in profiles:
        if item.get("returncode") != 0 or not item["results"]["qualified_work"]:
            raise ValueError("Native profile capture did not complete qualified work")
        argv = item["command"]
        world_size = int(argv[argv.index("--nproc-per-node") + 1])
        if "world_size" in item and item["world_size"] != world_size:
            raise ValueError("Native profile world size differs from its actual launcher")
        tag = item["tag"]
        command = {"tag": tag, "repetition": item["repetition"], "world_size": world_size,
                   "command": ["nsys", "export", "--type=sqlite",
                               "--output=" + str(cloud / (tag + ".sqlite")),
                               str(cloud / (tag + ".nsys-rep"))]}
        if "case" in item:
            command["case"] = item["case"]
        commands.append(command)
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud-directory", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    cloud = options.cloud_directory.resolve()
    cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    native = json.loads((cloud / "native_controls.json").read_text())
    commands = export_commands(native, cloud)
    if options.dry_run:
        print(json.dumps({"commands": commands}, indent=2))
        return 0
    report = {"scope": "Native Nsight attribution; matched fake and simulator accuracy remain pending.",
              "source": str(Path(__file__).resolve()), "python": sys.version,
              "native_controls": str(cloud / "native_controls.json"), "commands": commands,
              "repetitions": []}
    for item in commands:
        tag = item["tag"]
        with (cloud / (tag + "_export.log")).open("x") as output:
            result = subprocess.run(item["command"], stdout=output, stderr=subprocess.STDOUT)
        item["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"Nsight export failed for {tag}: exit {result.returncode}")
        database = cloud / (tag + ".sqlite")
        with sqlite3.connect("file:" + str(database) + "?mode=ro", uri=True) as connection:
            analysis = analyze(connection, "dense_native_sample")
        raw = cloud / (tag + "_launches.json")
        with raw.open("x") as output:
            json.dump(analysis, output)
        summary = summarize_steps(analysis, native["warmup_steps"], native["measured_steps"],
                                  item["world_size"])
        summary.update({key: item[key] for key in ("tag", "repetition", "world_size")})
        if "case" in item:
            summary["case"] = item["case"]
        report["repetitions"].append(dict(summary, sqlite=str(database), launches=str(raw)))
    report["execution_completed"] = True
    report["qualified_compute"] = all(row["qualified_compute"] for row in report["repetitions"])
    for path in (cloud / "native_compute.json", options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            output.write(json.dumps(report, indent=2) + "\n")
    print("NATIVE_COMPUTE_ANALYSIS_COMPLETED", "qualified=" + str(report["qualified_compute"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
