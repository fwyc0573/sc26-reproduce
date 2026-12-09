"""Prepare one cold Phase M diagnostic allocation without formal elapsed bounds."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shlex

import target_dense_timing_matrix as timing
from target_timing_cases import IMAGE, TimingCase, get_case, worker_recipe
from target_timing_release import (
    attempt_rows, check_audit_window, check_placement, ref, strict_content, strict_verdict, utc,
)


FORMAT = "phase-m-allocation-measurement-v1"
CASES = timing.registry.PHASE_M_TIMING_CASES
UNITS = ("strict", "rep0", "rep1", "rep2")
PERSONAL_CLOUD = Path("/mnt/codesign-exp/ycfeng")
# ResourceConfig.__iter__ requires this tenant mount before yielding its task.
MOUNTS = list(timing.phase_m_mounts())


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
    pins = timing.execution_source_hashes(qualified.get("source_sha256", {}))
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
    if case.family == "dense" and case.configuration is None:
        for key in ("native_submission", "qualification_submission"):
            timing.require_dense_release_owner(docs[key])
    if case.configuration is not None:
        # Configured cases validate the full producer inventories before constructing a replay plan.
        for key in ("native_submission", "qualification_submission", "cpu_qualification", "readiness"):
            paths.update(map(Path, timing.execution_source_hashes(docs[key]["source_sha256"])))
    # The released native owner already inventories the pinned target checkout.
    paths.update(Path(path) for path in docs["native_submission"]["source_sha256"]
                 if Path(path).is_relative_to(timing.TARGET))
    if native.get("configuration_report"):
        paths.add(Path(native["configuration_report"]))
    if case.family == "dense" and case.configuration is None:
        timing.require_qualification_release(
            case, files, docs["qualification_submission"], qualified,
            owner_report_path=get_case(case.name).evidence(root)["qualification"],
            native_business_digest=timing.sha256(files["native_business"]))
        native_target, native_drift = timing.target_source_drift(docs["native_submission"]["source_sha256"], paths)
        timing.require(native_target and all(native_target.values()), "Frozen native target source changed")
        timing.require_current_capture_sources(docs["native_submission"]["source_sha256"])
        timing.require(qualified.get("pipeline_operands") == 240, "Incomplete Dense pipeline qualification")
        ready = docs["readiness"]
        from dense_cpu_readiness import require_dense_readiness
        ready_evidence = require_dense_readiness(case, ready, files["native_submission"])
        timing.require_dense_native_owner(case, files, docs["native_submission"], native, docs["native_verified"],
                                        docs["qualification_submission"], docs["cpu_qualification"])
        paths.update(timing.dense_readiness_sources(case, ready, files["native_submission"]))
        paths.update(Path(__file__).with_name(name) for name in timing.DENSE_RECONSTRUCTION_MODULES)
        evidence = {"harness_source_drift": {"native_submission": native_drift, "readiness": ready_evidence}}
    else:
        import qwen_operand_archive as archive
        if archive.registered(case):
            paths.update(archive.source_paths(case, root, files))
            evidence = timing.prerequisites(paths, case, root)
            evidence.update(qualification_report=ref(files['qualification']),
                            original_qualification_owner=ref(files['qualification_submission']),
                            fresh_qualification_release_asserted=True)
            return paths, evidence, docs, native_directory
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
    files = timing.operand_evidence(case, root)
    paths, evidence, docs, native_directory = operand_sources(case, root, files)
    paths.update(timing.task_module_sources([Path(__file__), Path(__file__).with_name("run_phase_m_allocation_measurement.py"),
                                           Path(__file__).with_name(f"target_{case.family}_fake_work.py")]))
    paths = timing.execution_source_paths(paths)
    timing.verify_readable(paths)
    runtime_policy, _ = timing.registered_policy(timing.registry.allocation_policy(case))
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
            "mounts": list(MOUNTS), "policy": deepcopy(runtime_policy), "cloud_directory": str(cloud),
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
            "validation_summary": str(stem) + "_validation_summary.json",
            "recipe": worker_recipe(docs["native_submission"], temporary, cloud,
                                    runtime_policy["runtime"]["cpu"], case=case)
                      + f"export REPLAY_IMAGE={shlex.quote(runtime_policy['runtime']['image'])}\n"}
    if check_unused:
        for key in ("plan_path", "receipt_path", "local_report", "observation_path", "validation_summary"):
            timing.require(not Path(plan[key]).exists(), "Diagnostic output already exists: " + plan[key])
    return plan


def check_plan(plan):
    expected = prepare_plan(plan["case"], plan["marker"], plan["rank"], plan["unit"],
        qualification_report=plan["qualification_report"], prerequisite_records=plan["prerequisite_records"],
        task=Path(plan["plan_path"]).parent, check_unused=False)
    timing.require(plan == expected, "Diagnostic plan, commands, protocol, input or source identity changed")


def _summary_digest(summary):
    payload = {key: value for key, value in summary.items() if key != "summary_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _required_artifact_names(row):
    """Derive the worker artifact contract from the immutable command row."""
    if row["tag"] == "strict":
        return ("log", "rank_business", "audit")
    return ("log", "rank_business", "trace", *(('profile',) if row.get("profile") else ()))


def _artifact_facts(plan, row, result):
    required = _required_artifact_names(row)
    reported = result.get("artifacts")
    timing.require(isinstance(reported, dict) and set(reported) == set(required),
                   "Worker artifact set differs from the frozen command contract")
    facts = []
    for name in required:
        entry = reported[name]
        expected_path = row.get(name)
        timing.require(isinstance(entry, dict) and expected_path is not None
                       and entry.get("path") == expected_path,
                       "Worker artifact path differs from the frozen command")
        path = Path(expected_path)
        timing.require(path.is_file(), "Worker artifact is missing: " + expected_path)
        digest = timing.sha256(path)
        size = path.stat().st_size
        timing.require(entry.get("sha256") == digest
                       and type(entry.get("sha256")) is str and len(entry["sha256"]) == 64
                       and type(entry.get("bytes")) is int and entry["bytes"] == size,
                       "Worker artifact digest or byte count changed before summary publication")
        if name == "profile":
            timing.require(size > 0, "Empty Nsight profile")
        facts.append({"name": name, "path": expected_path, "sha256": digest, "bytes": size})
    timing.require(result.get("rank_business_sha256") == next(
        item["sha256"] for item in facts if item["name"] == "rank_business"),
                   "Worker rank business digest is not bound to its artifact")
    if row["tag"] != "strict" and row.get("profile"):
        timing.require(result.get("profile_bytes") == next(
            item["bytes"] for item in facts if item["name"] == "profile"),
                       "Worker profile byte count is not bound to its artifact")
    if row["tag"] != "strict" and result.get("trace_sha256") is not None:
        timing.require(result["trace_sha256"] == next(
            item["sha256"] for item in facts if item["name"] == "trace"),
                       "Worker trace digest is not bound to its artifact")
    return facts


def _semantic_facts(plan, row, result):
    """Re-run the worker semantic validators while their raw artifacts are available."""
    case = get_case(plan["case"])
    business = read(row["rank_business"])
    if row["tag"] == "strict":
        audit = read(row["audit"])
        window = strict_verdict(case, plan["rank"], business, audit)
        timing.require(result.get("strict_business") == business
                       and result.get("audit_window") == window,
                       "Worker strict semantic result differs from the raw artifacts")
        return {"kind": "strict", "audit_window": window,
                "strict_business_sha256": timing.sha256(row["rank_business"])}
    lines = Path(row["trace"]).read_text().splitlines()
    capture = timing.validate_capture(business, row, lines)
    for key, value in capture.items():
        timing.require(result.get(key) == value,
                       "Worker capture semantic result differs for " + key)
    return {"kind": "capture", "validation": capture}


def write_validation_summary(plan, report, journal_prefix_sha256):
    """Publish worker-verified artifact facts without requiring host artifact access."""
    timing.require(report.get("passed") is True and report.get("execution_completed") is True
                   and report.get("source_hashes_unchanged") is True
                   and report.get("formal_accuracy_passed") is False
                   and report.get("formal_eligible") is False,
                   "Cannot publish a validation summary for an incomplete or formal worker report")
    commands = []
    for ordinal, (row, result) in enumerate(zip(plan["commands"], report["commands"], strict=True)):
        timing.require(all(result.get(key) == value for key, value in row.items())
                       and result.get("tag") == row["tag"] and result.get("verdict") == "PASS"
                       and result.get("returncode") == 0,
                       "Worker command result is not a passing frozen command")
        commands.append({"ordinal": ordinal, "tag": row["tag"], "command": list(row["command"]),
                         "validation_result": "PASS", "returncode": 0,
                         "artifacts": _artifact_facts(plan, row, result),
                         "semantic": _semantic_facts(plan, row, result)})
    report_ref = ref(plan["local_report"])
    summary = {
        "format": "phase-m-validation-summary-v1",
        "plan_sha256": report["plan_sha256"],
        "case": plan["case"], "rank": plan["rank"], "unit": plan["unit"], "marker": plan["marker"],
        "owner": report["owner"], "validation_result": "PASS",
        "formal_accuracy_passed": False, "formal_eligible": False,
        "commands": commands, "report": report_ref, "report_sha256": report_ref["sha256"],
        "observation_path": plan["observation_path"], "journal_prefix_sha256": journal_prefix_sha256,
    }
    summary["summary_sha256"] = _summary_digest(summary)
    path = Path(plan["validation_summary"])
    timing.write_json(path, summary, exclusive=True)
    return summary, ref(path)


def validate_validation_summary(plan, report, events, summary, summary_path, journal_path):
    """Validate shared semantic evidence; worker-only raw artifacts stay off the host path."""
    timing.require(summary.get("format") == "phase-m-validation-summary-v1"
                   and summary.get("summary_sha256") == _summary_digest(summary)
                   and summary.get("formal_accuracy_passed") is False
                   and summary.get("formal_eligible") is False,
                   "Validation summary digest or formal status is invalid")
    timing.require(summary.get("plan_sha256") == timing.sha256(plan["plan_path"])
                   and report.get("plan_sha256") == summary["plan_sha256"],
                   "Validation summary or report belongs to another plan")
    timing.require(all(summary.get(key) == plan[key] for key in ("case", "rank", "unit", "marker"))
                   and report.get("owner") == summary.get("owner")
                   and report.get("formal_accuracy_passed") is False
                   and report.get("formal_eligible") is False
                   and report.get("observations") == summary.get("observation_path") == plan["observation_path"],
                   "Validation summary identity differs from the worker report or plan")
    report_ref = ref(plan["local_report"])
    timing.require(summary.get("report") == report_ref
                   and summary.get("report_sha256") == report_ref["sha256"]
                   and summary.get("validation_result") == "PASS"
                   and report.get("passed") is True and report.get("execution_completed") is True
                   and report.get("source_hashes_unchanged") is True,
                   "Worker validation summary is not a passing result")
    timing.require(len(summary.get("commands", [])) == len(plan["commands"]) == len(report.get("commands", [])),
                   "Validation summary command coverage is incomplete")
    for ordinal, (row, result, checked) in enumerate(zip(plan["commands"], report["commands"], summary["commands"], strict=True)):
        timing.require(checked.get("ordinal") == ordinal
                       and checked.get("tag") == row["tag"] == result.get("tag")
                       and checked.get("command") == row["command"]
                       and all(result.get(key) == value for key, value in row.items())
                       and checked.get("validation_result") == "PASS"
                       and result.get("verdict") == "PASS" and result.get("returncode") == 0,
                       "Validation summary command identity or verdict differs")
        required = _required_artifact_names(row)
        actual = checked.get("artifacts")
        timing.require(isinstance(actual, list) and len(actual) == len(required)
                       and [item.get("name") for item in actual] == list(required),
                       "Validation summary artifact coverage or order is incomplete")
        reported_artifacts = result.get("artifacts")
        timing.require(isinstance(reported_artifacts, dict)
                       and set(reported_artifacts) == set(required),
                       "Worker report artifact coverage is incomplete")
        expected_artifacts = []
        for artifact in actual:
            name = artifact.get("name")
            timing.require(name in required
                           and artifact.get("path") == row[name]
                           and type(artifact.get("sha256")) is str
                           and re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
                           and type(artifact.get("bytes")) is int and artifact["bytes"] >= 0,
                           "Validation summary artifact identity is invalid")
            reported = reported_artifacts.get(name)
            timing.require(isinstance(reported, dict)
                           and artifact == {"name": name, **reported},
                           "Validation summary artifact differs from worker report")
            expected_artifacts.append({"name": name, **reported})
        timing.require(actual == expected_artifacts,
                       "Validation summary artifact order or facts differ from worker report")
        if "profile" in required:
            timing.require(next(item["bytes"] for item in actual if item["name"] == "profile") > 0
                           and result.get("profile_bytes") == next(
                               item["bytes"] for item in actual if item["name"] == "profile"),
                           "Validation summary profile bytes are not bound to the worker report")
        if "trace" in required:
            timing.require(result.get("trace_sha256") == next(
                item["sha256"] for item in actual if item["name"] == "trace"),
                           "Validation summary trace digest is not bound to the worker report")
        semantic = checked.get("semantic")
        timing.require(isinstance(semantic, dict), "Validation summary semantic evidence is missing")
        if row["tag"] == "strict":
            timing.require(semantic.get("kind") == "strict"
                           and semantic.get("strict_business_sha256") == result["artifacts"]["rank_business"]["sha256"]
                           and semantic.get("audit_window") == result.get("audit_window"),
                           "Strict semantic evidence is not bound to the worker result")
            strict_content(get_case(plan["case"]), plan["rank"], result["strict_business"])
            check_audit_window(get_case(plan["case"]), plan["rank"], semantic["audit_window"], None)
        else:
            validation = semantic.get("validation")
            timing.require(semantic.get("kind") == "capture" and isinstance(validation, dict)
                           and {
                               "recorded_steps", "measured_steps", "coarse_records", "pp_records",
                               "raw_records", "pipeline_receives", "strict_reductions", "trace_name_counts"
                           }.issubset(validation)
                           and validation == {key: result[key] for key in validation},
                           "Capture semantic evidence is not bound to the worker result")
            expected = row["expected"]
            expected_trace_names = dict(expected.get("coarse_per_measured_step", {}))
            expected_trace_names.update(expected.get("pp_per_measured_step", {}))
            expected_trace_names = {name: count * 10 for name, count in expected_trace_names.items()}
            if expected.get("ddp_grad_comm_records"):
                expected_trace_names["ddp_grad_comm"] = expected["ddp_grad_comm_records"]
            expected_counts = {
                "recorded_steps": 15,
                "measured_steps": 10,
                "coarse_records": expected["coarse_records"],
                "pp_records": expected["pp_records"],
                "raw_records": expected["raw_records"] + expected.get("ddp_grad_comm_records", 0),
                "pipeline_receives": expected["pipeline_receives"],
                "strict_reductions": 15,
                "trace_name_counts": expected_trace_names,
            }
            timing.require(all(validation[key] == value for key, value in expected_counts.items()),
                           "Capture semantic evidence differs from the frozen expected counts")
    timing.require(events and events[-1]["kind"] == "worker_report_complete"
                   and events[-1]["report"] == ref(plan["local_report"])
                   and events[-1]["summary"] == ref(summary_path)
                   and events[-1]["summary_sha256"] == summary["summary_sha256"]
                   and events[-1]["journal_prefix_sha256"] == summary["journal_prefix_sha256"],
                   "Worker completion event is not bound to the validation summary")
    raw_lines = Path(journal_path).read_bytes().splitlines(keepends=True)
    timing.require(raw_lines and _sha256_bytes(b"".join(raw_lines[:-1])) == summary["journal_prefix_sha256"],
                   "Observation journal prefix differs from the worker completion binding")
    return summary


def release_measurement(client, receipt, owner_exit_code, reader):
    receipt["freeze_released"] = False
    from release_target_dense_timing_matrix import verify_release

    job, replicas = reader(client, receipt["name"], replicas=True)
    timing.require(job["metadata"]["uid"] == receipt["uid"] and len(replicas) == 1,
                   "Diagnostic owner or replica identity changed")
    evidence = verify_release(client, receipt, owner_exit_code, lambda *args, **kwargs: (job, replicas))
    if owner_exit_code == 0:
        timing.require(receipt.get("matrix") == receipt.get("plan_path")
                       and receipt.get("matrix_sha256") == timing.sha256(receipt["matrix"]),
                       "Diagnostic receipt matrix binding is invalid")
        plan = read(receipt["plan_path"])
        timing.require(receipt["matrix"] == plan.get("plan_path") == receipt["plan_path"]
                       and receipt["source_sha256"] == plan["source_sha256"]
                       and receipt["local_report"] == plan["local_report"]
                       and receipt["validation_summary"] == plan["validation_summary"],
                       "Diagnostic receipt differs from plan")
        check_plan(plan)
        report = read(plan["local_report"])
        summary_path = Path(plan["validation_summary"])
        summary = read(summary_path)
        replica = replicas[0]
        timing.require(report["owner"] == {"name": receipt["name"], "uid": receipt["uid"], "replica": replica["name"]}
                       and report["placement"]["node"] == replica["status"]["nodeName"], "Diagnostic worker identity differs")
        check_placement(report["placement"], plan)
        events = [json.loads(line) for line in Path(plan["observation_path"]).read_text().splitlines()]
        timing.require(events and events[0]["kind"] == "worker_entry" and events[-1]["kind"] == "worker_report_complete"
                       and events[-1]["passed"] is True and events[-1]["report"] == ref(plan["local_report"])
                       and all(event["plan_sha256"] == report["plan_sha256"] for event in events),
                       "Diagnostic publication observations are incomplete or foreign")
        validate_validation_summary(plan, report, events, summary, summary_path, plan["observation_path"])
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
                        worker_report=ref(plan["local_report"]), observations=ref(plan["observation_path"]),
                        validation_summary=ref(summary_path),
                        validation_summary_sha256=summary["summary_sha256"])
        receipt["business_sha256"] = timing.sha256(plan["local_report"])
    if owner_exit_code == 0:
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
