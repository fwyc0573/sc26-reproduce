"""Prepare one cold Phase M diagnostic allocation without formal elapsed bounds."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import shlex

import target_dense_timing_matrix as timing
from target_timing_cases import CLOUD_MOUNTS, IMAGE, TimingCase, get_case, worker_recipe
from target_timing_release import attempt_rows, check_placement, ref, strict_verdict, utc


FORMAT = "phase-m-allocation-measurement-v1"
CASES = ("dense", "expert_replicas", "tensor_parallel", "dense_overlap", "expert_replicas_overlap")
UNITS = ("strict", "rep0", "rep1", "rep2")
PERSONAL_CLOUD = Path("/mnt/codesign-exp/ycfeng")


@dataclass(frozen=True)
class OperandInputs(TimingCase):
    """Select a report for this diagnostic without modifying the shared registry."""

    qualification_report: Path | None = None

    def evidence(self, task=timing.TASK):
        files = super().evidence(task)
        if self.qualification_report is not None:
            files["qualification"] = self.qualification_report
        return files


def protocol(unit):
    return {"warmup_steps": 5, "measured_steps": 10, "recorded_steps": 15,
            "repetitions": 1, "repetition": None if unit == "strict" else int(unit[3:]),
            "modes": ["strict"] if unit == "strict" else list(timing.MODES),
            "preserve_all_samples": True, "trimming": False, "scaling": False}


def read(path):
    path = Path(path)
    timing.require(path.is_file(), "Missing prepared CPU/native prerequisite: " + str(path))
    return json.loads(path.read_text())


def operand_sources(case, root, files):
    """Check small CPU records only; native payloads are checked by the worker."""
    docs = {key: read(path) for key, path in files.items() if key != "configuration"}
    native, qualified = docs["native_business"], docs["qualification"]
    timing.ordinary_capture(qualified)
    timing.ordinary_capture(native)
    timing.require(qualified.get("passed") is True and qualified.get("execution_completed") is True
                   and qualified.get("ranks") == case.world and qualified.get("steps") == 15
                   and qualified.get("total_rank_steps") == case.world * 15
                   and qualified.get("native_business_sha256") == timing.sha256(files["native_business"]),
                   "Qualification is incomplete or belongs to different native work")
    if case.family != "dense" or case.configuration is not None:
        timing.require(qualified.get("case") == case.name, "Qualification belongs to another case")
    pins = qualified.get("source_sha256", {})
    stale = [path for path, passed in timing.verify_hashes(pins).items() if not passed]
    timing.require(pins and not stale, "Qualification source pins are missing or stale: " + ", ".join(stale))
    names = {"qualify_target_dense_operands.py"}
    if case.family != "dense":
        names.update(("qualify_target_qwen_operands.py", "dense_reduction_replay.py", "parallel_collective_replay.py"))
        if case.overlap_grad_reduce:
            names.add("target_timing_cases.py")
    elif case.overlap_grad_reduce:
        names.update(("dense_reduction_replay.py", "target_work_audit.py", "target_timing_cases.py",
                      "audit_old_dense_work.py", "compare_dense_work_audits.py"))
    for name in names:
        current = Path(__file__).with_name(name)
        timing.require(any(Path(path).name == name and digest == timing.sha256(current) for path, digest in pins.items()),
                       "Qualification did not observe the current reconstruction source: " + name)
    initial_states = qualified.get("initial_states", [])
    timing.require(sorted(row["rank"] for row in initial_states) == list(range(case.world))
                   and all(row.get("model_optimizer_rng_scheduler_exact") is True
                           and type(row.get("bytes")) is int and row["bytes"] > 0
                           and type(row.get("mtime_ns")) is int for row in initial_states),
                   "Qualification lacks the complete native initialization inventory")
    native_directory = Path(qualified["native_directory"])
    timing.require(native_directory.is_absolute() and native_directory.is_relative_to(PERSONAL_CLOUD)
                   and ".." not in native_directory.parts, "Native directory is outside the personal cloud subtree")
    if case.configuration is not None:
        timing.require(native_directory == case.native_directory(), "Configured native directory differs from registered input")
    paths = {Path(path).resolve() for path in files.values()}
    paths.update(map(Path, pins))
    # The released native owner already inventories the pinned target checkout.
    paths.update(Path(path) for path in docs["native_submission"]["source_sha256"]
                 if Path(path).is_relative_to(timing.TARGET))
    if native.get("configuration_report"):
        paths.add(Path(native["configuration_report"]))
    if case.family == "dense" and case.configuration is None:
        for key in ("native_submission", "qualification_submission"):
            owner = docs[key]
            timing.require(owner.get("freeze_released") is True and owner.get("owner_exit_code") == 0
                           and owner.get("terminal", {}).get("phase") == "Succeeded",
                           "Dense original native/qualification owner is not released")
        native_target, native_drift = timing.target_source_drift(docs["native_submission"]["source_sha256"], paths)
        timing.require(native_target and all(native_target.values()), "Frozen native target source changed")
        timing.training_arguments(case, native)
        timing.require(qualified.get("pipeline_operands") == 240, "Incomplete Dense pipeline qualification")
        ready = docs["readiness"]
        timing.require(ready["passed"] and ready["execution_completed"] and ready["capture"]["passed"]
                       and ready["dense_replay"]["passed"] and ready["simulation2"]["execution_completed"]
                       and ready["simulation8"]["execution_completed"] and "97 passed" in ready["pytest"]["stdout"]
                       and ready["late_root"]["execution_completed"] and len(ready["late_root"]["cases"]) == 4,
                       "Dense CPU replay readiness is incomplete")
        evidence = {"harness_source_drift": {"native_submission": native_drift,
                                            "readiness": timing.readiness_source_drift(ready, paths)}}
    else:
        evidence = timing.prerequisites(paths, case, root)
    # A new CPU report is bound directly. The historical owner proves original release only.
    evidence.pop("operands_qualified_and_released", None)
    evidence.pop("qualification_released", None)
    evidence.update(qualification_report=ref(files["qualification"]),
                    original_qualification_owner=ref(files["qualification_submission"]),
                    fresh_qualification_release_asserted=False)
    return paths, evidence, docs, native_directory


def commands(cloud, rank, case, native, qualification, native_directory, unit):
    rows = timing.rank_commands(cloud, rank, case, native)
    for row in rows:
        for option, value in (("--qualification-report", qualification), ("--native-directory", native_directory)):
            row["command"][row["command"].index(option) + 1] = str(value)
    members = [row["tag"] for row in rows if row["repetition"] == (0 if unit == "strict" else int(unit[3:]))]
    skeleton = {"cloud_directory": str(cloud), "commands": rows,
                "units": {f"rank{rank}/{unit}": {"attempts": [0], "directory": "capture", "members": members}}}
    return attempt_rows(skeleton, rank, unit, 0)[1]


def prepare_plan(case_name, marker, rank, unit, *, qualification_report, prerequisite_records,
                 task=None, check_unused=True):
    timing.require(case_name in CASES and unit in UNITS, "Unsupported Phase M diagnostic case/unit")
    original = get_case(case_name)
    timing.require(type(rank) is int and rank in range(original.world), "Invalid Phase M diagnostic rank")
    timing.require(timing.re.fullmatch(r"[A-Za-z0-9_-]+", marker) and marker not in
                   (original.marker, original.native_timing_marker), "Use a fresh diagnostic marker")
    task, root = Path(task or timing.TASK).resolve(), Path(prerequisite_records).resolve()
    qualification_report = Path(qualification_report).resolve()
    case = OperandInputs(**vars(original), qualification_report=qualification_report)
    files = case.evidence(root)
    paths, evidence, docs, native_directory = operand_sources(case, root, files)
    paths.update(timing.task_module_sources([Path(__file__), Path(__file__).with_name("run_phase_m_allocation_measurement.py"),
                                           Path(__file__).with_name(f"target_{case.family}_fake_work.py")]))
    paths.discard(Path(__file__).with_name("target_timing_resource_approvals.py").resolve())
    timing.verify_readable(paths)
    runtime_policy, _ = timing.registered_policy(timing.registry.ACTIVE_POLICY)
    temporary = f"/workspace/tmp/pm-{marker}-r{rank}-{unit}"
    timing.require(len(timing.registry.socket_path(temporary + "/00").encode()) <= 107,
                   "Diagnostic AF_UNIX socket path too long; use a shorter marker")
    cloud = timing.CLOUD / f"phase_m_allocation_measurement_{case.name}_{marker}_rank{rank}_{unit}"
    stem = task / f"phase_m_allocation_measurement_{case.name}_{marker}_rank{rank}_{unit}"
    report = str(stem) + "_business.json"
    plan = {"format": FORMAT, "case": case.name, "marker": marker, "rank": rank, "unit": unit,
            "purpose": "operational-diagnostic-only", "formal_accuracy_passed": False, "formal_eligible": False,
            "resource_stage": "operand_diagnostic", "resource_allocation_id": f"rank{rank}/{unit}",
            "image": IMAGE, "gpu": 1, "cpu": runtime_policy["runtime"]["cpu"], "memory_gb": 128,
            "mounts": list(CLOUD_MOUNTS), "policy": deepcopy(runtime_policy), "cloud_directory": str(cloud),
            "protocol": protocol(unit), "prerequisite_records": str(root), "qualification_report": str(qualification_report),
            "residual_policy_missing": any(value is None for value in case.residual_policies.values()),
            "missing_residual_policies": [kind for kind, value in case.residual_policies.items() if value is None],
            "declared_residual_policies": {kind: str(value) if value is not None else None
                                           for kind, value in case.residual_policies.items()},
            "residual_policy_evaluated": False,
            "configuration_matching": evidence, "native_business": ref(files["native_business"]),
            "native_directory": str(native_directory),
            "commands": commands(cloud, rank, case, docs["native_business"], qualification_report, native_directory, unit),
            "source_sha256": {str(path): timing.sha256(path) for path in sorted(paths)},
            "plan_path": str(stem) + "_plan.json", "receipt_path": str(stem) + "_submission.json",
            "local_report": report, "observation_path": str(stem) + "_observations.jsonl",
            "recipe": worker_recipe(docs["native_submission"], temporary, cloud,
                                    runtime_policy["runtime"]["cpu"], case=case)
                      + f"export REPLAY_IMAGE={shlex.quote(runtime_policy['runtime']['image'])}\n"}
    if check_unused:
        for key in ("plan_path", "receipt_path", "local_report", "observation_path"):
            timing.require(not Path(plan[key]).exists(), "Diagnostic output already exists: " + plan[key])
    return plan


def check_plan(plan):
    expected = prepare_plan(plan["case"], plan["marker"], plan["rank"], plan["unit"],
        qualification_report=plan["qualification_report"], prerequisite_records=plan["prerequisite_records"],
        task=Path(plan["plan_path"]).parent, check_unused=False)
    timing.require(plan == expected, "Diagnostic plan, commands, protocol, input or source identity changed")


def capture_artifacts(plan, report):
    check_plan(plan)
    timing.require(report.get("passed") is True and report.get("execution_completed") is True
                   and report.get("source_hashes_unchanged") is True
                   and all(report.get(k) == plan[k] for k in ("format", "case", "rank", "unit", "marker"))
                   and report.get("plan_sha256") == timing.sha256(plan["plan_path"])
                   and len(report["commands"]) == len(plan["commands"]), "Incomplete diagnostic capture")
    artifacts = {}
    for row, result in zip(plan["commands"], report["commands"], strict=True):
        timing.require(all(result.get(k) == v for k, v in row.items()) and result.get("returncode") == 0
                       and result.get("verdict") == "PASS", "Diagnostic child identity/verdict changed")
        business = read(row["rank_business"])
        if row["tag"] == "strict":
            strict_verdict(get_case(plan["case"]), plan["rank"], business, read(row["audit"]))
            names = ("log", "rank_business", "audit")
        else:
            timing.validate_capture(business, row, Path(row["trace"]).read_text().splitlines())
            names = ("log", "rank_business", "trace", *(("profile",) if row["profile"] else ()))
        for name in names:
            entry = result["artifacts"][name]
            timing.require(entry == ref(row[name]), "Diagnostic artifact changed: " + row[name])
            if name == "profile":
                timing.require(Path(row[name]).stat().st_size > 0, "Empty Nsight profile")
            artifacts[entry["path"]] = entry["sha256"]
    return artifacts


def release_measurement(client, receipt, owner_exit_code, reader):
    from release_target_dense_timing_matrix import verify_release

    job, replicas = reader(client, receipt["name"], replicas=True)
    timing.require(job["metadata"]["uid"] == receipt["uid"] and len(replicas) == 1,
                   "Diagnostic owner or replica identity changed")
    evidence = verify_release(client, receipt, owner_exit_code, lambda *args, **kwargs: (job, replicas))
    if owner_exit_code == 0:
        plan = read(receipt["plan_path"])
        timing.require(receipt["source_sha256"] == plan["source_sha256"]
                       and receipt["local_report"] == plan["local_report"], "Diagnostic receipt differs from plan")
        report = read(plan["local_report"])
        capture_artifacts(plan, report)
        replica = replicas[0]
        timing.require(report["owner"] == {"name": receipt["name"], "uid": receipt["uid"], "replica": replica["name"]}
                       and report["placement"]["node"] == replica["status"]["nodeName"], "Diagnostic worker identity differs")
        check_placement(report["placement"], plan)
        events = [json.loads(line) for line in Path(plan["observation_path"]).read_text().splitlines()]
        timing.require(events and events[0]["kind"] == "worker_entry" and events[-1]["kind"] == "worker_report_complete"
                       and events[-1]["passed"] is True and events[-1]["report"] == ref(plan["local_report"])
                       and all(event["plan_sha256"] == report["plan_sha256"] for event in events),
                       "Diagnostic publication observations are incomplete or foreign")
        timing.require(all(type(event["start_ns"]) is int and type(event["end_ns"]) is int
                       and event["end_ns"] >= event["start_ns"]
                       and event["elapsed_ns"] == event["end_ns"] - event["start_ns"] for event in events)
                       and all(a["end_ns"] <= b["end_ns"] for a, b in zip(events, events[1:])),
                       "Invalid diagnostic monotonic observations")
        for kind in ("child", "validation"):
            selected = [event for event in events if event["kind"] == kind]
            timing.require([event["ordinal"] for event in selected] == list(range(len(plan["commands"]))),
                           "Incomplete diagnostic " + kind + " observations")
            for row, event in zip(plan["commands"], selected, strict=True):
                if kind == "child":
                    timing.require(event["command"] == row["command"] and event["cwd"] == str(timing.TARGET)
                                   and event["log"] == row["log"] and event["returncode"] == 0 and event["error"] is None,
                                   "Diagnostic child observation identity changed")
                else:
                    timing.require(event["verdict"] == "PASS" and event["capture_validation_attempted"] is True,
                                   "Diagnostic capture validation was skipped")
        publications = [event for event in events if event["kind"] == "publication"]
        timing.require([event["ordinal"] for event in publications] == list(range(events[-1]["publication_count"]))
                       and publications[-1]["report"] == events[-1]["report"]
                       and publications[-1]["bytes"] == Path(plan["local_report"]).stat().st_size,
                       "Diagnostic final publication is unobserved")
        container, = replica["status"]["containerStatuses"]
        timing.require(container["imageID"] == plan["image"], "Diagnostic container image changed")
        evidence.update(replica=replica["name"], replica_uid=replica["uid"],
                        node=replica["status"]["nodeName"], container_window=container["state"]["terminated"],
                        job_window={"creationTimestamp": job["metadata"].get("creationTimestamp"),
                                    "startTime": job["status"].get("startTime"),
                                    "finishTime": job["status"].get("finishTime")},
                        worker_report=ref(plan["local_report"]), observations=ref(plan["observation_path"]))
        receipt["business_sha256"] = timing.sha256(plan["local_report"])
    receipt.update(freeze_released=True, owner_exit_code=owner_exit_code,
                   source_release_evidence=evidence, source_release_checked_at=utc())
    return evidence


def execute(plan, *args, **kwargs):
    """Use the native executor's unchanged operand_diagnostic budget and lifecycle."""
    from submit_target_native_timing import execute as execute_native

    check_plan(plan)
    return execute_native(plan, *args, worker_entry="run_phase_m_allocation_measurement.py",
                          release=release_measurement, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--unit", choices=UNITS, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--prerequisite-records", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=timing.TASK)
    args = parser.parse_args()
    try:
        plan = prepare_plan(args.case, args.marker, args.rank, args.unit,
            qualification_report=args.qualification_report, prerequisite_records=args.prerequisite_records,
            task=args.task)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        print(json.dumps({"submitted": False, "admissible": False, "error_type": type(error).__name__, "error": str(error)}, indent=2))
        return 2
    # Only execute() may exclusively publish plan_path after staged resource approval.
    print(json.dumps({"submitted": False, "admissible": True, "plan": plan}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
