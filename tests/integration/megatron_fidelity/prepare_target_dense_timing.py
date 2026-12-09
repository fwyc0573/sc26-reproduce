"""Prepare current Dense captures and publish source-bound simulator admission."""

import argparse
import json
import os
from pathlib import Path

import target_dense_timing_matrix as timing
from target_timing_cases import IMAGE, worker_recipe
from target_timing_release import ref, utc


FORMAT = "dense-timing-preparation-v1"
MODES = ("on", "on_nvtx")


def protocol():
    return {"warmup_steps": 5, "measured_steps": 10, "repetitions": 1, "modes": list(MODES),
            "preserve_all_samples": True, "trimming": False, "scaling": False}


def capture_commands(cloud, rank):
    return [row for row in timing.rank_commands(cloud, rank, "dense")
            if row["repetition"] == 0 and row["mode"] in MODES]


def preparation_sources(task):
    from simulate_trace_step import simulator_source_hashes

    paths = set(timing.dense_preparation_sources(task))
    paths.update(timing.task_module_sources([Path(__file__), Path(__file__).with_name("run_target_dense_preparation.py")]))
    paths.update(map(Path, simulator_source_hashes()))
    simulator = timing.ROOT / "megatron-sim-engine"
    paths.update(path for suffix in ("*.json", "*.yaml", "*.yml", "*.csv") for path in simulator.rglob(suffix)
                 if not {"tests", "examples", ".git", "__pycache__"}.intersection(path.relative_to(simulator).parts))
    return sorted(timing.execution_source_paths(paths))


def preparation_record(task):
    marker = timing.get_case("dense").operand_marker
    return Path(task) / f"target_dense_preparation_{marker}.json"


def require_operand_pins(sources, files):
    timing.require(all(str(files[key]) in sources for key in ("qualification", "qualification_submission")),
                   "Dense preparation did not freeze the selected operand qualification and owner")


def require_dataloader_flags(task=None):
    from target_dataloader_flags import bits

    qualification = json.loads(timing.operand_evidence("dense", task)["qualification"].read_text())
    timing.require(bits(qualification.get("dataloader_flags_sent")),
                   "Dense native qualification lacks recorded dataloader flags; capture native operands again "
                   "and qualify them before GPU submission")
    return qualification


def prepare_plan(marker, rank, task=None):
    task = Path(task or timing.TASK).resolve()
    timing.require(timing.re.fullmatch(r"[A-Za-z0-9_-]+", marker) and marker != timing.MARKER,
                   "Use a fresh Dense preparation marker")
    timing.require(rank in range(timing.get_case("dense").world), "Invalid Dense preparation rank")
    require_dataloader_flags(task)
    paths = preparation_sources(task)
    evidence = timing.dense_operand_prerequisites(paths, task)
    timing.verify_readable(paths)
    cloud = timing.CLOUD / f"target_dense_preparation_{marker}"
    stem = f"target_dense_preparation_{marker}_rank{rank}"
    prior = json.loads(timing.operand_evidence("dense", task)["native_submission"].read_text())
    policy, _ = timing.registered_policy(timing.registry.ACTIVE_POLICY)
    plan = {"format": FORMAT, "case": "dense", "marker": marker, "rank": rank,
        "purpose": "capture-and-simulator-preparation", "formal_accuracy_passed": False,
        "image": IMAGE, "gpu": 1, "cpu": policy["runtime"]["cpu"], "memory_gb": 128,
        "mounts": list(timing.phase_m_mounts()), "cloud_directory": str(cloud),
        "resource_stage": "operand_diagnostic", "resource_allocation_id": f"rank{rank}",
        "protocol": protocol(), "configuration_matching": evidence,
        "commands": capture_commands(cloud, rank), "source_sha256": {str(path): timing.sha256(path) for path in paths},
        "plan_path": str(task / (stem + "_plan.json")),
        "receipt_path": str(task / (stem + "_submission.json")),
        "local_report": str(task / (stem + "_business.json")),
        "recipe": worker_recipe(prior, f"/workspace/tmp/dprep-{marker}-r{rank}", cloud,
                                policy["runtime"]["cpu"], case=timing.get_case("dense"))}
    for key in ("plan_path", "receipt_path", "local_report"):
        timing.require(not Path(plan[key]).exists(), "Preparation marker already exists: " + plan[key])
    return plan


def check_plan(plan):
    task = Path(plan["plan_path"]).parent
    qualified = require_dataloader_flags(task)
    files = timing.operand_evidence("dense", task)
    owner = json.loads(files["qualification_submission"].read_text())
    timing.require_qualification_release(timing.get_case("dense"), files, owner, qualified,
                                        owner_report_path=files["qualification"],
                                        native_business_digest=timing.sha256(files["native_business"]))
    require_operand_pins(plan["source_sha256"], files)
    timing.require(plan["format"] == FORMAT and plan["case"] == "dense" and plan["protocol"] == protocol()
                   and plan["formal_accuracy_passed"] is False
                   and plan["commands"] == capture_commands(plan["cloud_directory"], plan["rank"]),
                   "Dense preparation plan commands or protocol changed")
    timing.require_current_capture_sources(plan["source_sha256"])
    timing.require(all(timing.verify_hashes(plan["source_sha256"]).values()), "Dense preparation sources changed")


def capture_artifacts(plan, report):
    check_plan(plan)
    timing.require(report.get("passed") is True and report.get("execution_completed") is True
                   and report.get("source_hashes_unchanged") is True
                   and report.get("case") == "dense" and report.get("rank") == plan["rank"]
                   and report.get("plan_sha256") == timing.sha256(plan["plan_path"])
                   and len(report["commands"]) == len(plan["commands"]), "Incomplete Dense preparation capture")
    artifacts = {}
    for expected, actual in zip(plan["commands"], report["commands"], strict=True):
        timing.require(all(actual.get(key) == value for key, value in expected.items())
                       and actual.get("verdict") == "PASS" and actual.get("returncode") == 0
                       and actual.get("coarse_records") == expected["expected"]["coarse_records"]
                       and actual.get("pp_records") == expected["expected"]["pp_records"],
                       "Dense preparation capture identity/counts changed")
        for name in ("log", "rank_business", "trace", *(["profile"] if expected["profile"] else [])):
            artifact = actual["artifacts"][name]
            timing.require(artifact["path"] == expected[name], "Dense preparation artifact path changed")
            artifacts[artifact["path"]] = artifact["sha256"]
    return artifacts


def verify_capture_artifacts(artifacts):
    """Reopen capture bytes on the selected filesystem and compare all producer digests."""
    from dense_capture_files import ssh_digests

    location = os.environ.get("DENSE_CAPTURE_SSH_ROOT")
    if location:
        actual = ssh_digests(location, timing.CLOUD, artifacts)
        passed = actual == artifacts
    else:
        passed = all(timing.verify_hashes(artifacts).values())
    timing.require(passed, "Dense preparation capture artifacts changed or are missing")


def fit_replica(replicas):
    replica, = replicas
    return {"name": replica["name"], "uid": replica["uid"], "node": replica["status"]["nodeName"]}


def check_fit_worker(report, receipt, evidence):
    timing.require(evidence["uid"] == receipt["uid"], "Dense fit job UID changed")
    replica = fit_replica(receipt["terminal"]["replicas"])
    timing.require(replica == evidence["replica"], "Dense fit terminal replica differs from live release evidence")
    worker = report.get("worker")
    timing.require(isinstance(worker, dict) and (worker.get("job"), worker.get("replica"), worker.get("node")) ==
                   (receipt["name"], replica["name"], replica["node"]),
                   "Dense fit worker differs from terminal job, replica or node")
    policy, _ = timing.registered_policy(timing.registry.ACTIVE_POLICY)
    model = timing.re.escape(policy["runtime"]["model"])
    uuid = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    timing.require(timing.re.fullmatch(rf"{model}, *{uuid}", worker.get("nvidia_smi", "")),
                   "Dense fit worker did not report the expected GPU model and UUID")


def release_fit(client, receipt, owner_exit_code, reader):
    receipt["freeze_released"] = False
    from release_target_dense_timing_matrix import verify_release

    def inspect_fit(client, name, *, replicas):
        nonlocal live_replicas
        job, live_replicas = reader(client, name, replicas=replicas)
        return job, live_replicas

    live_replicas = None
    evidence = verify_release(client, receipt, owner_exit_code, inspect_fit)
    if owner_exit_code == 0:
        plan = json.loads(Path(receipt["plan_path"]).read_text())
        timing.require(receipt["matrix_sha256"] == timing.sha256(plan["plan_path"])
                       and receipt["source_sha256"] == plan["source_sha256"], "Dense fit owner differs from plan")
        report = json.loads(Path(receipt["local_report"]).read_text())
        evidence["replica"] = fit_replica(live_replicas)
        check_fit_worker(report, receipt, evidence)
        verify_capture_artifacts(capture_artifacts(plan, report))
        receipt["business_sha256"] = timing.sha256(receipt["local_report"])
    if owner_exit_code == 0:
        receipt.update(freeze_released=True, owner_exit_code=owner_exit_code,
                       source_release_evidence=evidence, source_release_checked_at=utc())
    return evidence


def released_fit(task, marker, rank):
    stem = Path(task) / f"target_dense_preparation_{marker}_rank{rank}"
    plan_path = Path(str(stem) + "_plan.json")
    receipt_path = Path(str(stem) + "_submission.json")
    plan = json.loads(plan_path.read_text())
    check_plan(plan)
    timing.require(plan["marker"] == marker and plan["rank"] == rank and plan["plan_path"] == str(plan_path),
                   "Foreign Dense preparation marker/rank")
    receipt = json.loads(receipt_path.read_text())
    timing.require(receipt["freeze_released"] is True and receipt["owner_exit_code"] == 0
                   and receipt["terminal"]["phase"] == "Succeeded" and receipt["source_hashes_unchanged"] is True
                   and receipt["matrix"] == str(plan_path) and receipt["matrix_sha256"] == timing.sha256(plan_path)
                   and receipt["source_sha256"] == plan["source_sha256"]
                   and receipt["local_report"] == plan["local_report"]
                   and receipt["business_sha256"] == timing.sha256(plan["local_report"])
                   and receipt["source_release_evidence"]["live_phase"] == "Succeeded"
                   and receipt["source_release_evidence"]["owner_exit_code"] == 0,
                   "Dense preparation needs a successfully released fit owner")
    report = json.loads(Path(plan["local_report"]).read_text())
    check_fit_worker(report, receipt, receipt["source_release_evidence"])
    artifacts = capture_artifacts(plan, report)
    verify_capture_artifacts(artifacts)
    inputs = {str(path): timing.sha256(path) for path in (plan_path, receipt_path, Path(plan["local_report"]))}
    return plan, artifacts, inputs


def admit(marker, output, task=None):
    from analyze_target_dense_q6 import Inputs, analyze_admission

    task, output = Path(task or timing.TASK).resolve(), Path(output).resolve()
    record_path = preparation_record(task)
    timing.require(not record_path.exists(), "Dense preparation record already exists; retain its frozen inputs")
    plans, artifacts, inputs = [], {}, {}
    for rank in range(timing.get_case("dense").world):
        plan, rank_artifacts, rank_inputs = released_fit(task, marker, rank)
        plans.append(plan)
        artifacts.update(rank_artifacts)
        inputs.update(rank_inputs)
    sources = plans[0]["source_sha256"]
    timing.require(all(plan["source_sha256"] == sources for plan in plans), "Dense preparation mixed source revisions")
    selected = Inputs(timing.CLOUD)
    selected.expected = artifacts
    output.mkdir(parents=True, exist_ok=False)
    result = analyze_admission(selected, {"case": "dense", "commands": [row for plan in plans for row in plan["commands"]]}, output)
    result.update(format=FORMAT, case="dense", marker=marker, source_sha256=sources,
                  admission_capture_sha256=timing.sha256(timing.ROOT / "megatron/profiler/core020_capture.py"),
                  formal_accuracy_passed=False)
    admission_path = task / f"target_dense_preparation_{marker}_admission.json"
    timing.write_json(admission_path, result, exclusive=True)
    timing.require(result["simulation_admission_completed"], "Dense simulator admission failed; retained its failure report")
    timing.require(all(timing.verify_hashes(sources | inputs | artifacts).values()),
                   "Dense preparation inputs or capture artifacts changed during admission")
    timing.require(all(timing.verify_hashes({sample["simulation"]: sample["simulation_sha256"]
        for sample in result["simulation_samples"]}).values()), "Dense simulator artifacts changed during admission")
    inputs[str(admission_path)] = timing.sha256(admission_path)
    record = {"format": FORMAT, "case": "dense", "marker": marker, "protocol": protocol(),
        "passed": True, "execution_completed": True, "formal_accuracy_passed": False,
        "source_sha256": sources, "input_sha256": inputs, "artifacts": artifacts,
        "admission": ref(admission_path), "admission_capture_sha256": result["admission_capture_sha256"]}
    timing.write_json(record_path, record, exclusive=True)
    return record


def read_preparation(task):
    record_path = preparation_record(task)
    timing.require(record_path.is_file(), "Missing current Dense preparation record; run prepare_target_dense_timing.py")
    record = json.loads(record_path.read_text())
    timing.require(record["format"] == FORMAT and record["case"] == "dense" and record["protocol"] == protocol()
                   and record["passed"] is True and record["execution_completed"] is True
                   and record["formal_accuracy_passed"] is False, "Incomplete or foreign Dense preparation record")
    require_operand_pins(record["source_sha256"], timing.operand_evidence("dense", task))
    timing.require_current_capture_sources(record["source_sha256"])
    timing.require(record["admission_capture_sha256"] == timing.sha256(timing.ROOT / "megatron/profiler/core020_capture.py"),
                   "Four-rank simulator admission capture is stale; rerun admission with the current capture")
    timing.require(all(timing.verify_hashes(record["source_sha256"] | record["input_sha256"]).values()),
                   "Dense preparation source or input changed")
    expected_inputs, expected_artifacts = {}, {}
    for rank in range(timing.get_case("dense").world):
        plan, artifacts, inputs = released_fit(task, record["marker"], rank)
        timing.require(plan["source_sha256"] == record["source_sha256"], "Dense preparation mixed source revisions")
        expected_inputs.update(inputs)
        expected_artifacts.update(artifacts)
    admission = record["admission"]
    expected_inputs[admission["path"]] = admission["sha256"]
    timing.require(record["input_sha256"] == expected_inputs and record["artifacts"] == expected_artifacts,
                   "Dense preparation input inventory changed")
    observed = json.loads(Path(admission["path"]).read_text())
    timing.require(observed["marker"] == record["marker"] and observed["case"] == "dense"
                   and observed["source_sha256"] == record["source_sha256"]
                   and observed["admission_capture_sha256"] == record["admission_capture_sha256"]
                   and observed["simulation_admission_completed"] is True and not observed["simulation_failures"]
                   and [sample["ordinal"] for sample in observed["simulation_samples"]] == list(range(5, 15)),
                   "Four-rank simulator admission incomplete")
    timing.require(all(timing.verify_hashes({sample["simulation"]: sample["simulation_sha256"]
        for sample in observed["simulation_samples"]}).values()), "Dense simulator artifacts changed")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "admission"))
    parser.add_argument("--marker", required=True)
    parser.add_argument("--task", type=Path, default=timing.TASK)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        plans = [prepare_plan(args.marker, rank, args.task) for rank in range(timing.get_case("dense").world)]
        # The existing executor publishes each frozen plan exclusively before submission.
        print(json.dumps({"submitted": False, "plans": plans}, indent=2))
    else:
        timing.require(args.output_directory is not None, "Admission needs an output directory")
        print(json.dumps(admit(args.marker, args.output_directory, args.task), indent=2))


if __name__ == "__main__":
    main()
