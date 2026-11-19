"""Source-bound, complete-step Dense timing matrix and CPU-only validation helpers."""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import stat

from target_timing_cases import CASES, IMAGE, get_case, training_arguments


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
ORIGINAL = Path("/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory") / TASK.name
TARGET = Path("/data/ycfeng/tmp/megatron-target-685fb8b")
PYTHON = "/data/ycfeng/envs/megatron-core020-cu130/bin/python"
CLOUD = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
NATIVE = CLOUD / "target_dense_operands_1115fk"
QUALIFICATION = CLOUD / "target_dense_qualification_1115fo/qualification.json"
MODES = ("off", "on", "nvtx", "on_nvtx")
TERMINAL_PHASES = ("Succeeded", "Failed", "Stopped")
LIVE_PHASES = ("Pending", "Starting", "Running")
MARKER = get_case("dense").marker
DEFAULT_MATRIX = TASK / f"target_dense_timing_plan_{MARKER}.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, exclusive=False):
    with Path(path).open("x" if exclusive else "w") as output:
        output.write(json.dumps(value, indent=2) + "\n")
    if exclusive:
        Path(path).chmod(0o644)


def expected_counts(rank, mode, case="dense"):
    case = get_case(case)
    require(rank in range(case.world) and mode in MODES, "Invalid case rank or observation mode")
    timed = mode in ("on", "on_nvtx")
    width = case.microbatches
    coarse = {"get_batch": width, "forward_step": width, "backward_step": width,
              "dp_allreduce": 1, "optimizer_step": 1}
    if rank in case.stage_ranks(case.pp - 1):
        coarse["loss_func"] = width
    pp = {"send_forward": width, "recv_backward": width} if rank in case.stage_ranks(0) else {
        "recv_forward": width, "send_backward": width}
    return {"recorded_steps": 15, "warmup_steps": 5, "measured_steps": 10,
            "pipeline_receives": 15 * width, "strict_reductions": 15,
            "coarse_per_measured_step": coarse if timed else {},
            "pp_per_measured_step": pp if timed else {},
            "coarse_records": sum(coarse.values()) * 10 if timed else 0,
            "pp_records": 20 * width if timed else 0,
            "raw_records": (sum(coarse.values()) + 2 * width) * 10 if timed else 0,
            "profile_required": mode in ("nvtx", "on_nvtx")}


def rank_commands(cloud, rank, case="dense"):
    case = get_case(case)
    rows = []
    for repetition in range(3):
        for mode in MODES:
            tag = f"repetition{repetition}_rank{rank}_{mode}"
            directory = Path(cloud) / f"rank{rank}" / tag
            samples = directory / "samples"
            command = [PYTHON, "-u", str(Path(__file__).with_name("target_dense_fake_work.py")),
                       "--target-source", str(TARGET), "--native-directory", str(NATIVE),
                       "--qualification-report", str(QUALIFICATION),
                       "--output-directory", str(samples), "--rank", str(rank),
                       "--timing-mode", mode, "--warmup-steps", "5"]
            if case.family != "dense":
                command = [PYTHON, "-u", str(Path(__file__).with_name("target_qwen_fake_work.py")),
                    "--target-source", str(TARGET), "--native-directory", str(case.native_directory()),
                    "--qualification-report", str(case.qualification_directory() / "qualification.json"),
                    "--output-directory", str(samples), "--case", case.name, "--rank", str(rank),
                    "--timing-mode", mode, "--warmup-steps", "5"]
            expected = expected_counts(rank, mode, case)
            profile = directory / "capture.nsys-rep" if expected["profile_required"] else None
            if profile:
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
                           "--cpuctxsw=none", "--output=" + str(directory / "capture"), *command]
            rows.append({"repetition": repetition, "rank": rank, "mode": mode, "tag": tag,
                         "directory": str(directory), "output_directory": str(samples),
                         "log": str(directory / "fake.log"),
                         "rank_business": str(samples / "business.json"),
                         "trace": str(samples / f"rank{rank}.txt"),
                         "profile": str(profile) if profile else None,
                         "command": command, "expected": expected})
    if case.family != "dense":
        first = next(row for row in rows if row["repetition"] == 0 and row["mode"] == "on")
        rows.remove(first)
        rows.insert(0, first)
        for row in rows:
            row["case"] = case.name
    return rows


def task_module_sources(entries):
    pending = list(entries)
    found = set()
    while pending:
        path = Path(pending.pop()).resolve()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                candidate = Path(__file__).parent / (name.split(".")[0] + ".py")
                if candidate.is_file():
                    pending.append(candidate)
    return found


def source_paths(case="dense", task=None):
    case = get_case(case)
    integration = Path(__file__).parent
    if case.family != "dense":
        evidence = case.evidence(task or TASK)
        paths = task_module_sources([integration / "target_qwen_fake_work.py"])
        paths.update(TARGET.rglob("*.py"))
        paths.update(integration / name for name in (
            "target_timing_cases.py", "target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py",
            "submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py"))
        paths.update(ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cmd.py"))
        paths.update(evidence.values())
        business = json.loads(evidence["native_business"].read_text())
        paths.add(Path(business["configuration_report"]))
        qualified = json.loads(evidence["qualification"].read_text())
        paths.update(Path(path) for path in qualified["source_sha256"])
        return sorted(paths)
    paths = task_module_sources([integration / "target_dense_fake_work.py"])
    paths.update(TARGET.rglob("*.py"))
    paths.update(integration / name for name in (
        "target_dense_timing_matrix.py", "run_target_dense_timing_matrix.py",
        "submit_target_dense_timing_matrix.py", "release_target_dense_timing_matrix.py", "target_timing_cases.py"))
    paths.update(ROOT / "megatron/profiler" / name for name in ("core020_capture.py", "cmd.py"))
    paths.update(ORIGINAL / name for name in (
        "target_dense_operand_submission_1115fk.json", "target_dense_operand_business_1115fk.json",
        "target_dense_operand_qualification_submission_1115fo.json",
        "target_dense_operand_qualification_1115fo.json"))
    paths.update(TASK / name for name in (
        "target_qwen_timing_replay_cpu_20261119zzdi.json", "target_dense_trace_admission_20261119do.json"))
    for rank in range(4):
        paths.add(TASK / f"target_dense_timing_fit_business_20261119zzdj_rank{rank}.json")
    return sorted(paths)


def verify_hashes(hashes):
    verdict = {}
    for path, expected in hashes.items():
        try:
            verdict[path] = sha256(path) == expected
        except OSError:
            verdict[path] = False
    return verdict


def verify_readable(paths):
    for path in paths:
        path = Path(path)
        require(bool(path.stat().st_mode & stat.S_IROTH), f"Worker source is not world-readable: {path}")
        require(all(parent.stat().st_mode & stat.S_IXOTH for parent in path.parents),
                f"Worker source has a non-traversable parent: {path}")


def prerequisites(paths, case="dense", task=None):
    case = get_case(case)
    if case.family != "dense":
        files = case.evidence(task or TASK)
        native = json.loads(files["native_submission"].read_text())
        qualification = json.loads(files["qualification_submission"].read_text())
        for receipt in (native, qualification):
            require(receipt["freeze_released"] and receipt["owner_exit_code"] == 0
                    and receipt["terminal"]["phase"] == "Succeeded", "Qwen prerequisite is not successfully released")
            require(receipt["image"] == IMAGE, "Qwen prerequisite image differs from frozen company digest")
        business = json.loads(files["native_business"].read_text())
        qualified = json.loads(files["qualification"].read_text())
        arguments = training_arguments(case, business)
        require(business["execution_completed"] and business["qualified_native_operands"], "Incomplete native Qwen work")
        require(qualified["passed"] and qualified["execution_completed"] and qualified["case"] == case.name
                and qualified["ranks"] == case.world and qualified["steps"] == 15
                and qualified["native_business_sha256"] == sha256(files["native_business"])
                and qualified["native_directory"] == str(case.native_directory()), "Qwen operands are not source-bound/complete")
        require(all(verify_hashes(qualified["source_sha256"]).values()), "Qualified Qwen reconstruction source changed")
        require(all(passed for path, passed in verify_hashes(native["source_sha256"]).items()
                    if Path(path).is_relative_to(TARGET)), "Frozen native target source changed")
        require(sha256(business["configuration_report"]) == business["configuration_report_sha256"], "Qwen configuration source changed")
        configuration = json.loads(Path(business["configuration_report"]).read_text())
        accepted = next(row["arguments"] for row in configuration["cases"] if row["case"] == case.name)
        require(arguments == accepted, "Native timing and fake replay training arguments differ")
        require(business["deterministic_backward"] is case.deterministic_backward,
                "Native operand deterministic_backward differs from case registry")
        ready = json.loads(files["readiness"].read_text())
        require(ready["passed"] and ready["execution_completed"] and ready["dense_replay"]["passed"]
                and ready["parallel_replay"]["timed_parallel_replay_boundaries_exact"] == 40
                and ready["parallel_replay"]["timed_parallel_metadata_records"] == 40, "Qwen CPU timing replay admission incomplete")
        capture_hashes = {str(ROOT / "megatron/profiler" / Path(path).name): digest
            for path, digest in ready["source_sha256"].items() if "/megatron/profiler/" in path}
        require(capture_hashes and all(verify_hashes(capture_hashes).values()), "CPU-qualified frozen capture changed")
        return {"operands_qualified_and_released": True, "timing_deterministic_backward": case.deterministic_backward,
                "audit_deterministic_backward": business["deterministic_backward"], "training_arguments": arguments,
                "routing_reference": "qualified native per-step MoE snapshots and exact parallel replay checks"}
    prior = json.loads((ORIGINAL / "target_dense_operand_submission_1115fk.json").read_text())
    qualification_receipt = json.loads((ORIGINAL / "target_dense_operand_qualification_submission_1115fo.json").read_text())
    qualified = json.loads((ORIGINAL / "target_dense_operand_qualification_1115fo.json").read_text())
    native_path = ORIGINAL / "target_dense_operand_business_1115fk.json"
    native = json.loads(native_path.read_text())
    for receipt in (prior, qualification_receipt):
        require(receipt["freeze_released"] and receipt["owner_exit_code"] == 0
                and receipt["terminal"]["phase"] == "Succeeded", "Native operands/qualification are not released")
    require(qualified["passed"] and qualified["execution_completed"]
            and qualified["total_rank_steps"] == 60 and qualified["pipeline_operands"] == 240
            and qualified["native_business_sha256"] == sha256(native_path), "Native qualification is not complete/source-bound")
    require(native["execution_completed"] and native["qualified_native_operands"]
            and sorted(row["rank"] for row in native["ranks"]) == list(range(4))
            and all(len(row["steps"]) == 15 for row in native["ranks"]), "Native window is not four complete 15-step ranks")
    readiness = json.loads((TASK / "target_qwen_timing_replay_cpu_20261119zzdi.json").read_text())
    require(readiness["passed"] and readiness["execution_completed"]
            and readiness["capture"]["passed"] and readiness["dense_replay"]["passed"]
            and readiness["simulation2"]["execution_completed"] and readiness["simulation8"]["execution_completed"]
            and "97 passed" in readiness["pytest"]["stdout"]
            and readiness["late_root"]["execution_completed"] and len(readiness["late_root"]["cases"]) == 4,
            "CPU readiness is incomplete")
    readiness_verdict = verify_hashes(readiness["source_sha256"])
    relevant = {str(path) for path in paths}
    require(all(passed for path, passed in readiness_verdict.items() if path in relevant),
            "A readiness-bound capture source changed")
    for rank in range(4):
        fit = json.loads((TASK / f"target_dense_timing_fit_business_20261119zzdj_rank{rank}.json").read_text())
        receipt = json.loads((TASK / f"target_dense_timing_fit_submission_20261119zzdj_rank{rank}.json").read_text())
        require(fit["passed"] and fit["execution_completed"] and fit["coarse_records"] == expected_counts(rank, "on_nvtx")["coarse_records"],
                f"get_batch fit not qualified for rank {rank}")
        require(receipt["freeze_released"] and receipt["owner_exit_code"] == 0
                and receipt["terminal"]["phase"] == "Succeeded", f"get_batch fit not released for rank {rank}")
        require(all(passed for path, passed in verify_hashes(receipt["source_sha256"]).items()
                    if path in relevant), f"get_batch fit capture source changed for rank {rank}")
    admission = json.loads((TASK / "target_dense_trace_admission_20261119do.json").read_text())
    require(admission["execution_completed"] and len(admission["samples"]) == 10
            and [row["ordinal"] for row in admission["samples"]] == list(range(5, 15))
            and all(row["returncode"] == 0 for row in admission["samples"]), "Four-rank simulator admission incomplete")
    require(sorted(row["rank"] for row in admission["ranks"]) == list(range(4))
            and all(row["pp_records"] == 80 and row["actual_collectives"] == row["expected_collectives"]
                    and row["capture_core_sha256"] == sha256(ROOT / "megatron/profiler/core020_capture.py")
                    for row in admission["ranks"]), "Simulator admission capture binding changed")
    return {"operands_qualified_and_released": True, "get_batch_fit_all_ranks_released": True,
            "four_rank_admission_completed": True, "capture_readiness_sources_unchanged": True,
            "readiness_changes_outside_capture_sources": sorted(
                path for path, passed in readiness_verdict.items() if not passed and path not in relevant)}


def prepare_matrix(case="dense", marker=None):
    case = get_case(case)
    if case.family != "dense":
        marker = marker or case.marker
        require(re.fullmatch(r"[A-Za-z0-9_-]+", marker), "Invalid timing marker")
        cloud = CLOUD / f"{case.prefix}_timing_{marker}"
        paths = source_paths(case)
        evidence = prerequisites(paths, case)
        verify_readable(paths)
        commands = [row for rank in range(case.world) for row in rank_commands(cloud, rank, case)]
        return {"created_at": datetime.now(timezone.utc).isoformat(), "case": case.name,
            "status": "prepared_not_submitted", "submitted": False, "marker": marker,
            "cloud_directory": str(cloud), "commands": commands, "prerequisite_evidence": evidence,
            "protocol": {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3,
                "preserve_all_samples": True, "trimming": False, "scaling": False,
                "compute_error_limit": 0.05, "simulated_step_error_limit": 0.10},
            "resources": {"gpu": 1, "cpu": 8, "memory_mi": 128000, "replicas": 1,
                "positive_tags": ["H800"], "aggregate_gpu_limit": 8},
            "source_sha256": {str(path): sha256(path) for path in paths},
            "source_aliases": {str(case.native_directory() / "business.json"): str(case.evidence(TASK)["native_business"]),
                str(case.qualification_directory() / "qualification.json"): str(case.evidence(TASK)["qualification"])},
            "formal_simulator_inputs": [row["trace"] for row in commands if row["mode"] == "on"],
            "verification": {"unique_outputs": len(commands), "planned_rank_steps": len(commands) * 15,
                "planned_coarse_records": sum(row["expected"]["coarse_records"] for row in commands),
                "planned_pp_records": sum(row["expected"]["pp_records"] for row in commands),
                "gpu_run_completed": False, "formal_accuracy_passed": False}}
    require(marker is None or marker == MARKER, "Dense retains its accepted formal matrix marker")
    cloud = CLOUD / f"target_dense_timing_{MARKER}"
    paths = source_paths()
    evidence = prerequisites(paths)
    verify_readable(paths)
    commands = [row for rank in range(4) for row in rank_commands(cloud, rank)]
    return {"created_at": datetime.now(timezone.utc).isoformat(), "status": "prepared_not_submitted",
            "submitted": False, "marker": MARKER, "cloud_directory": str(cloud),
            "supersedes": str(TASK / "target_dense_timing_plan_20261119formal.json"),
            "protocol": {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3,
                         "preserve_all_samples": True, "trimming": False, "scaling": False,
                         "compute_error_limit": 0.05, "simulated_step_error_limit": 0.10},
            "resources": {"gpu": 1, "cpu": 8, "memory_mi": 128000, "replicas": 1,
                          "positive_tags": ["H800"], "aggregate_gpu_limit": 8},
            "submission_rules": [
                "One job per logical rank, 12 fresh sequential processes on the same H800; repetition 0..2 x off/on/nvtx/on_nvtx.",
                "Submit through the operator one rank at a time; refuse any unresolved or unbound non-terminal task GPU job.",
                "Discover name/gpu receipts without a terminal phase in the task directory; query live phases; deduplicate job names; aggregate including the new rank <=8.",
                "An HTTP 404 means the RJob is absent: count zero GPUs, exclude no node, and list its name under absent_jobs in admission and submission receipts; all other query errors refuse submission. Historical receipts stay unchanged.",
                "Exclude every occupied task GPU node by temporarily wrapping Task.to_k8s_template to append one single-value metadata.name NotIn matchFields requirement per excluded node to every existing required nodeSelectorTerm (Kubernetes accepts one value per node field requirement; requirements within a term are ANDed), preserving the H800 positive tag and existing expressions. Verify serialized exclusions and H800, restore the original method afterwards, and leave templates unchanged when no nodes are excluded.",
                "Give each command a short worker-local TMPDIR (<rank TMPDIR>/<two-digit ordinal>) so multiprocessing AF_UNIX socket paths stay within the 107-byte limit.",
                "Stop the rank job after the first failed command, retaining its return code/log and marking remaining commands NOT_RUN.",
                "Freeze source hashes before submission and verify them at worker start and job termination; release only after live terminal/container verification."],
            "submission_commands": [["/data/ycfeng/tmp/stepmind-env/bin/python", "-B",
                str(Path(__file__).with_name("submit_target_dense_timing_matrix.py")),
                "--matrix", str(DEFAULT_MATRIX), "--rank", str(rank)] for rank in range(4)],
            "submission_environment": {"cwd": "/data/ycfeng", "STEPMIND_BACKEND": "rjob",
                "KUBEBRAIN_WORKSPACE_NAME": "ws-7fb014dfb4e3d7fe", "KUBEBRAIN_NAMESPACE": "shai-core",
                "KUBEBRAIN_CLUSTER_ENTRY": "https://platform.shaipower.com",
                "setup_script": "/data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh"},
            "formal_simulator_inputs": [row["trace"] for row in commands if row["mode"] == "on"],
            "mode_roles": {"off": "uninstrumented fake overhead control", "on": "formal CUDA-event timing/simulator input, no Nsight",
                           "nvtx": "Nsight GPU activity attribution only", "on_nvtx": "Nsight attribution only; observed host stalls, no trimming"},
            "expectation_provenance": ["CoarseCapture.cmd_args.do_trace and CMD._is_timing_enabled/no_trace_update gate both coarse and PP records to on/on_nvtx.",
                "zzdj released fits and do admission: get_batch/forward/backward=4 each, DP/optimizer=1 each, loss_func=4 only on ranks 2/3; 80 PP records per timed window.",
                "Every mode replays 15 strict original reduction steps and 60 original pipeline receives; off/nvtx write zero measured trace records."],
            "prerequisite_evidence": evidence, "commands": commands,
            "source_sha256": {str(path): sha256(path) for path in paths},
            "source_aliases": {str(NATIVE / "business.json"): str(ORIGINAL / "target_dense_operand_business_1115fk.json"),
                               str(QUALIFICATION): str(ORIGINAL / "target_dense_operand_qualification_1115fo.json")},
            "verification": {"unique_outputs": len({row["output_directory"] for row in commands}),
                             "planned_rank_steps": 720,
                             "planned_coarse_records": sum(row["expected"]["coarse_records"] for row in commands),
                             "planned_pp_records": sum(row["expected"]["pp_records"] for row in commands),
                             "gpu_run_completed": False, "formal_accuracy_passed": False}}


def validate_matrix(matrix):
    case = get_case(matrix.get("case", "dense"))
    if case.family != "dense":
        require(matrix["status"] == "prepared_not_submitted" and matrix["submitted"] is False,
                "Not a prepared formal case matrix")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", matrix["marker"]), "Invalid timing marker")
        require(matrix["cloud_directory"] == str(CLOUD / f"{case.prefix}_timing_{matrix['marker']}"), "Unexpected case cloud directory")
        require(matrix["commands"] == [row for rank in range(case.world)
                for row in rank_commands(matrix["cloud_directory"], rank, case)], "Case commands/counts/order differ from protocol")
        require(matrix["protocol"] == {"warmup_steps": 5, "measured_steps": 10, "repetitions": 3,
                "preserve_all_samples": True, "trimming": False, "scaling": False,
                "compute_error_limit": 0.05, "simulated_step_error_limit": 0.10}, "Case protocol changed")
        return
    require(matrix["marker"] == MARKER and matrix["status"] == "prepared_not_submitted"
            and matrix["submitted"] is False, "Not the prepared formal matrix")
    require(matrix["cloud_directory"] == str(CLOUD / f"target_dense_timing_{MARKER}"), "Unexpected matrix cloud directory")
    expected = [row for rank in range(4) for row in rank_commands(matrix["cloud_directory"], rank)]
    require(matrix["commands"] == expected, "Matrix commands/counts/order differ from the fixed protocol")


def validate_capture(verdict, row, trace_lines):
    case = get_case(row.get("case", "dense"))
    rank, mode, expected = row["rank"], row["mode"], row["expected"]
    require(verdict["rank"] == rank and verdict["passed"] and verdict["execution_completed"], "Fake capture did not complete/pass")
    require(verdict["timing_mode"] == mode and verdict["warmup_steps"] == 5
            and verdict["recorded_steps"] == 15 and verdict["pipeline_receives"] == expected["pipeline_receives"],
            "Fake mode/window/receive count mismatch")
    require("comparison" not in verdict and "recorded_state_steps" not in verdict, "Unexpected audit instrumentation in timing mode")
    if case.family != "dense":
        expected_scope = "train_step" if case.deterministic_backward else None
        require(verdict["case"] == case.name and verdict["timing_deterministic_backward"] is case.deterministic_backward,
                "Qwen case/algorithm context mismatch")
        parallel = verdict["parallel_replay"]
        require(len(parallel) == 15 and [item["step"] for item in parallel] == list(range(15))
                and all(item["checks"] and all(check["local_input_exact"] and check["input_only_output_exact"] for check in item["checks"])
                        and item["deterministic_graph_scope"] == expected_scope for item in parallel), "Incomplete/non-exact Qwen parallel replay")
        require([item["ordinal"] for item in verdict["routing_steps"]] == list(range(5, 15)), "Missing measured routing provenance")
    reductions = verdict["reductions"]
    require(len(reductions) == 15 and [item["ordinal"] for item in reductions] == list(range(15)), "Incomplete strict reduction window")
    require(all(item["collectives"] and all(check["local_input_exact"] is True and check["output_exact"] is True
                for check in item["collectives"]) for item in reductions), "Non-exact native reduction input/output")
    samples = verdict["samples"]
    require(len(samples) == 15, "Incomplete fake samples")
    for ordinal, sample in enumerate(samples):
        require(sample["ordinal"] == ordinal and sample["measured"] is (ordinal >= 5), "Measured sample membership changed")
        require((sample["forward_count"], sample["backward_count"], sample["optimizer_count"]) ==
                (case.microbatches, case.microbatches, 1), "Fake work counts changed")
        counts = Counter(item["name"] for item in sample["commands"])
        require(counts == Counter(expected["coarse_per_measured_step"] if ordinal >= 5 else {}), "Per-step coarse command counts changed")
        require(all(math.isfinite(item["duration_ms"]) and item["duration_ms"] >= 0
                    for item in sample["commands"]), "Invalid coarse timing duration")
    actual = Counter()
    for line in trace_lines:
        if not line.strip():
            continue
        match = re.match(r"rank:(\d+):([a-z_]+)\(", line)
        require(match is not None and int(match.group(1)) == rank, "Invalid/wrong-rank raw trace")
        actual[match.group(2)] += 1
    wanted = Counter({name: count * 10 for name, count in {
        **expected["coarse_per_measured_step"], **expected["pp_per_measured_step"]}.items()})
    require(actual == wanted, "Raw coarse/PP trace counts changed")
    return {"recorded_steps": len(samples), "measured_steps": sum(sample["measured"] for sample in samples),
            "coarse_records": sum(len(sample["commands"]) for sample in samples),
            "pp_records": sum(actual[name] for name in expected["pp_per_measured_step"]),
            "raw_records": sum(actual.values()), "pipeline_receives": verdict["pipeline_receives"],
            "strict_reductions": len(reductions), "trace_name_counts": dict(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="dense")
    parser.add_argument("--marker")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    case = get_case(options.case)
    options.output = options.output or TASK / f"{case.prefix}_timing_plan_{options.marker or case.marker}.json"
    require(options.output.resolve().parent == TASK, "Write the new matrix only in the task directory")
    matrix = prepare_matrix(options.case, options.marker)
    write_json(options.output, matrix, exclusive=True)
    print(json.dumps({"matrix": str(options.output), "commands": len(matrix["commands"]), "source_count": len(matrix["source_sha256"]),
                      "status": matrix["status"]}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
