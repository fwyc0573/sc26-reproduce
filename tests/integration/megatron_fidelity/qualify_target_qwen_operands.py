"""Qualify target Qwen initialization and input-only collective/pipeline replay."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch
import numpy as np

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity
from dense_reduction_replay import (
    exact_scalar_reduction, four_member_sums, peer_collective, scalar_sum_trees, simple_ring_sum,
    tree_sum_reduction,
)
from parallel_collective_replay import qualify_parallel_collectives
from qualify_target_dense_operands import input_identity, reduction_identity
from target_timing_cases import CASES, get_case


def qualify_initial(audit, directory):
    """Check the original CPU checkpoint against every audited native state field."""
    from target_work_audit import state_identities

    path = Path(audit["initial_state"]["path"]).resolve()
    path.relative_to(directory)
    before = path.stat()
    if before.st_size != audit["initial_state"]["bytes"]:
        raise ValueError("Native Qwen initial checkpoint size differs from its audit")
    initial = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if initial["rank"] != audit["logical_rank"]:
        raise ValueError("Native Qwen initial checkpoint belongs to another rank")
    weights = [{"name": row["name"], **tensor_identity(
        initial["model"][int(row["name"].split(".", 1)[0])][row["name"].split(".", 1)[1]])}
        for row in audit["parameter_shapes"]]
    if identity(weights) != identity(audit["parameter_shapes"]):
        raise ValueError("Native Qwen initial model differs from its audited initialization")
    if identity(json.loads(json.dumps(state_identities(initial["optimizer"])))) != identity(audit["optimizer_initial_state"]):
        raise ValueError("Native Qwen initial optimizer differs from its audited initialization")
    if identity(state_identities(initial["rng_state"])) != identity(audit["initial_rng_state"]):
        raise ValueError("Native Qwen initial RNG differs from its audited initialization")
    if initial["scheduler"] != audit["scheduler_initial_state"]:
        raise ValueError("Native Qwen initial scheduler differs from its audited initialization")
    with path.open("rb") as stream:
        snapshot_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Native Qwen initial checkpoint changed during qualification")
    return {"rank": audit["logical_rank"], "path": str(path), "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns, "sha256": snapshot_sha256, "model_optimizer_rng_scheduler_exact": True}


def qualify_pipeline(audits, row):
    """Match each original receive with the corresponding native pipeline send."""
    directory = Path(row["directory"]).resolve()
    command = row["command"]
    stages = int(command[command.index("--pipeline-model-parallel-size") + 1])
    if stages != 2:
        raise ValueError("Target Qwen qualification requires the selected two-stage cases")
    stride = row["world_size"] // stages
    results = []
    for rank, audit in audits.items():
        peer = rank + stride if rank < stride else rank - stride
        for ordinal, step in enumerate(audit["steps"]):
            if len(step["pipeline"]) != row["microbatches"]:
                raise ValueError("Native Qwen pipeline has incomplete microbatch boundaries")
            for microbatch, boundary in enumerate(step["pipeline"]):
                remote = audits[peer]["steps"][ordinal]["pipeline"][microbatch]
                for prefix, field, peer_field in (("activation", "input", "output"),
                                                  ("grad", "output_gradient", "input_gradient")):
                    path = directory / "samples/audit/pipeline" / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
                    expected = boundary[field]
                    if expected is None:
                        if path.exists():
                            raise ValueError("Native Qwen terminal pipeline boundary has an unexpected operand")
                        continue
                    tensor = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                    observed = identity(tensor_identity(tensor))
                    if observed != identity(expected) or observed != identity(remote[peer_field]):
                        raise ValueError("Native Qwen pipeline receive differs from its boundary or peer send")
                    results.append({"rank": rank, "peer": peer, "step": ordinal, "microbatch": microbatch,
                        "kind": prefix, "path": str(path), "bytes": path.stat().st_size,
                        "receive_and_peer_send_exact": True})
    if len(results) != row["world_size"] * row["steps"] * row["microbatches"]:
        raise ValueError("Native Qwen pipeline operand count differs from the selected complete schedule")
    return results


def qualify_moe(audits, directory):
    """Verify retained native MoE inputs against the recorded forward boundaries."""
    results = []
    for rank, audit in audits.items():
        for step, entry in enumerate(audit["steps"]):
            receipt = entry["native_moe_snapshot"]
            path = Path(receipt["path"]).resolve()
            path.relative_to(directory)
            if path.stat().st_size != receipt["bytes"]:
                raise ValueError("Native Qwen MoE snapshot size differs from its receipt")
            snapshot = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
            if (snapshot["rank"], snapshot["step"]) != (rank, step):
                raise ValueError("Native Qwen MoE snapshot belongs to another rank or step")
            if len(snapshot["records"]) != receipt["record_count"] or len(entry["moe"]) != receipt["record_count"]:
                raise ValueError("Native Qwen MoE snapshot has incomplete boundaries")
            for actual, expected in zip(snapshot["records"], entry["moe"], strict=True):
                if (actual["layer"], actual["microbatch"]) != (expected["layer"], expected["microbatch"]):
                    raise ValueError("Native Qwen MoE layer or microbatch order differs")
                for field in ("input", "routing_scores", "routing_indices", "dispatched_input", "expert_output", "output"):
                    if identity(tensor_identity(actual[field])) != identity(expected[field]):
                        raise ValueError("Native Qwen retained MoE operand differs from its audit: " + field)
                if actual["tokens_per_expert"].tolist() != expected["tokens_per_expert"]:
                    raise ValueError("Native Qwen expert token counts differ from their audit")
                for field in ("input", "dispatched_input", "expert_output", "output"):
                    gradient = actual[field + "_gradient"]
                    if gradient.shape != actual[field].shape or gradient.dtype != actual[field].dtype:
                        raise ValueError("Native Qwen retained MoE gradient layout differs from its operand")
            results.append({"rank": rank, "step": step, "path": str(path), "bytes": path.stat().st_size,
                "records": receipt["record_count"], "forward_identities_exact": True,
                "backward_operand_layouts_checked": True})
            print("TARGET_QWEN_MOE_INPUTS_QUALIFIED", rank, step, flush=True)
    return results


def qualify_reductions(audits, directory, chunk_elements, ring, results, *, overlap_case=None, native_business=None):
    """Reconstruct each group call once and check every completed native output."""
    layouts = {}
    if overlap_case is not None:
        layouts = {rank: overlap_case.bucket_layout(rank, native_business) for rank in audits}
    manifests = {}
    for rank, audit in audits.items():
        for ordinal, step in enumerate(audit["steps"]):
            path = Path(step["native_reduction_inputs"]).resolve()
            path.relative_to(directory)
            manifest = json.loads(path.read_text())
            if not manifest["completed"] or (manifest["rank"], manifest["step"]) != (rank, ordinal):
                raise ValueError("Native Qwen reduction manifest is incomplete or mismatched")
            for index, record in enumerate(manifest["records"]):
                if (record["rank"], record["step"], record["ordinal"]) != (rank, ordinal, index):
                    raise ValueError("Native Qwen reduction manifest order differs")
            if overlap_case is None and any("ddp_bucket" in record or
                    "ddp_bucket_metadata" in record for record in manifest["records"]):
                raise ValueError("Native Qwen DDP bucket operands require an overlap qualification case")
            if overlap_case is not None:
                expected = {json.dumps(item, sort_keys=True) for item in layouts[rank]}
                observed = []
                for record in manifest["records"]:
                    metadata = record.get("ddp_bucket_metadata")
                    if record.get("ddp_bucket") is not (metadata is not None):
                        raise ValueError("Native Qwen bucket flag and metadata disagree")
                    if metadata is not None:
                        if metadata not in layouts[rank] or record["members"] != metadata["group_ranks"]:
                            raise ValueError("Native Qwen bucket metadata or participants differ from layout")
                        observed.append(json.dumps(metadata, sort_keys=True))
                if len(observed) != len(set(observed)) or set(observed) != expected:
                    raise ValueError("Native Qwen step omits, duplicates or changes a DDP bucket")
            manifests[rank, ordinal] = manifest["records"]
    scalar_groups = {}
    for (rank, step), records in manifests.items():
        for ordinal, record in enumerate(records):
            members = record["members"]
            if rank not in members:
                raise ValueError("Native Qwen reduction has an unsupported group")
            if rank != min(members):
                continue
            peers = [peer_collective(records, ordinal, manifests[peer, step]) for peer in members]
            inputs = []
            for peer, metadata in zip(members, peers, strict=True):
                path = Path(metadata["path"]).resolve()
                path.relative_to(directory)
                if path.stat().st_size != metadata["bytes"]:
                    raise ValueError("Native Qwen reduction payload size differs")
                payload = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                if any(payload[key] != metadata[key] for key in ("rank", "step", "ordinal", "members", "op")):
                    raise ValueError("Native Qwen reduction payload belongs to another boundary")
                if payload["rank"] != peer or input_identity(payload["input"], chunk_elements) != metadata["input_identity"]:
                    raise ValueError("Native Qwen original reduction input changed")
                inputs.append(payload["input"])
            if overlap_case is not None and any(
                    peer.get("ddp_bucket") != record.get("ddp_bucket")
                    or peer.get("ddp_bucket_metadata") != record.get("ddp_bucket_metadata")
                    for peer in peers):
                raise ValueError("Native Qwen peer DDP bucket identity or layout differs")
            expected = identity(peers[0]["output_identity"])
            if any(identity(peer["output_identity"]) != expected for peer in peers):
                raise ValueError("Native Qwen reduction peers report different results")
            result = {"step": step, "ordinal": ordinal, "members": members, "op": record["op"],
                "peer_ordinals": [peer["ordinal"] for peer in peers], "original_inputs_exact": True,
                "completed_outputs_exact": False, "shape": list(inputs[0].shape), "dtype": str(inputs[0].dtype)}
            if overlap_case is not None:
                result.update(rank=rank, ddp_bucket_metadata=record.get("ddp_bucket_metadata"))
            results.append(result)
            exact_scalar = exact_scalar_reduction(inputs[0], record["op"])
            scalar = tree_sum_reduction(inputs[0], record["op"], members) and not exact_scalar
            if scalar:
                if record["op"] != "SUM":
                    raise ValueError("Target Qwen FP32 scalar tree requires SUM")
                if len(members) == 8:
                    group = scalar_groups.setdefault((tuple(members), tuple(inputs[0].shape)), {"members": members, "shape": list(inputs[0].shape),
                        "steps": [], "calls": []})
                    group["calls"].append((inputs, expected, result))
                    if step not in group["steps"]:
                        group["steps"].append(step)
                    continue
                matches = [name for name, value in four_member_sums(inputs)
                           if identity(tensor_identity(value)) == expected]
                result["matching_scalar_trees"] = matches
                group = scalar_groups.setdefault((tuple(members), tuple(inputs[0].shape)), {"members": members, "shape": list(inputs[0].shape),
                    "steps": [], "trees": matches})
                group["trees"] = [name for name in group["trees"] if name in matches]
                if step not in group["steps"]:
                    group["steps"].append(step)
                result["completed_outputs_exact"] = bool(matches)
            elif len(members) == 4 and inputs[0].numel() > 1 and not exact_scalar:
                if ring is None or record["op"] != "SUM":
                    raise ValueError("Target Qwen four-member buffer requires a fixed ring hypothesis")
                group = next((group for group in ring["groups"] if group["members"] == members), None)
                if group is None:
                    raise ValueError("Native Qwen reduction group is absent from the fixed ring hypothesis")
                schedule = dict(ring["parameters"], cycle=group["cycle"])
                actual = identity(tensor_identity(simple_ring_sum(inputs, schedule)))
                result.update(ring_parameters=schedule, completed_outputs_exact=actual == expected)
            else:
                actual = reduction_identity(inputs, record["op"], chunk_elements)
                result["completed_outputs_exact"] = all(actual[key] == expected[key] for key in actual)
            if not result["completed_outputs_exact"]:
                raise ValueError("Input-only target Qwen reduction differs from native: " + json.dumps(result))
            print("TARGET_QWEN_REDUCTION_QUALIFIED", step, ordinal, members, flush=True)
    groups = []
    for group in scalar_groups.values():
        if "calls" in group:
            calls = group["calls"]
            values = np.array([[float(value.item()) for value in inputs] for inputs, _, _ in calls], dtype=np.float32).T
            trees = []
            for name, outputs in scalar_sum_trees(values):
                if all(identity(tensor_identity(torch.tensor([value], dtype=torch.float32))) == expected
                       for value, (_, expected, _) in zip(outputs, calls, strict=True)):
                    trees.append(name)
                    break
            group["trees"] = trees
            if trees:
                for _, _, result in calls:
                    result["completed_outputs_exact"] = True
        if not group["trees"] or sorted(group["steps"]) != list(range(len(next(iter(audits.values()))["steps"]))):
            raise ValueError("No single FP32 scalar addition tree matches every native group call")
        groups.append({"members": group["members"], "shape": group["shape"],
            "steps": sorted(group["steps"]), "tree": group["trees"][0]})
    return {"passed": True, "execution_completed": True, "native_input_directory": str(directory / "samples/audit/reductions"),
            "groups": groups, "scope": "One fixed scalar tree per group, exact for every captured call; no NCCL protocol claim."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--case", choices=tuple(name for name, case in CASES.items() if case.family == "qwen"), required=True)
    parser.add_argument("--ring-schedule", type=Path)
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    if min(options.chunk_elements, options.threads) <= 0:
        parser.error("chunk-elements and threads must be positive")
    case = get_case(options.case)
    if (case.world // (case.tp * case.pp) == 4) != (options.ring_schedule is not None):
        parser.error("A four-member data-parallel group requires its fixed ring hypothesis")
    torch.set_num_threads(options.threads)
    sys.path.insert(0, str(options.target_source.resolve()))
    overlap_case = case if case.overlap_grad_reduce else None
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if case.overlap_grad_reduce and native != case.native_directory():
        raise ValueError("Qwen overlap qualification requires the registered native directory")
    business_path = native / "business.json"
    business = json.loads(business_path.read_text())
    if not business["execution_completed"] or not business["qualified_native_operands"]:
        raise ValueError("Target Qwen native capture has not completed")
    row = next(row for row in business["commands"] if row["case"] == options.case)
    directory = Path(row["directory"]).resolve()
    if case.overlap_grad_reduce and directory != case.native_directory():
        raise ValueError("Native Qwen command directory differs from the registered overlap directory")
    directory.relative_to(native)
    if row["returncode"] != 0 or sorted(item["rank"] for item in row["ranks"]) != list(range(row["world_size"])):
        raise ValueError("Target Qwen case has not completed every native rank")
    audits = {}
    for item in row["ranks"]:
        path = Path(item["report"]).resolve()
        path.relative_to(directory)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["report_sha256"]:
            raise ValueError("Target Qwen rank audit changed after publication")
        audit = json.loads(path.read_text())
        if not audit["execution_completed"] or not audit["optimizer_norms_finite"] or len(audit["steps"]) != row["steps"]:
            raise ValueError("Target Qwen rank audit has incomplete or non-finite work")
        if any([step[field] for field in ("forward_count", "backward_count", "finalization_count", "optimizer_count")]
               != [row["microbatches"], row["microbatches"], 1, 1] for step in audit["steps"]):
            raise ValueError("Target Qwen rank has incomplete step work")
        if audit["logical_rank"] != item["rank"]:
            raise ValueError("Target Qwen rank audit belongs to another logical rank")
        audits[item["rank"]] = audit
    ring = json.loads(options.ring_schedule.read_text()) if options.ring_schedule else None
    report = {"execution_completed": False, "passed": False, "case": options.case,
        "native_directory": str(native), "case_directory": str(directory),
        "native_business_sha256": hashlib.sha256(business_path.read_bytes()).hexdigest(),
        "python": sys.version, "torch": torch.__version__, "threads": options.threads,
        "chunk_elements": options.chunk_elements, "initial_states": [], "pipeline": [], "reductions": [],
        "scope": "CPU original target Qwen initialization/pipeline/TP/EP/reduction qualification; no fake or timing acceptance."}
    if ring is not None:
        report["ring_hypothesis"] = {"path": str(options.ring_schedule),
            "sha256": hashlib.sha256(options.ring_schedule.read_bytes()).hexdigest(),
            "scope": "Previously verified fixed arithmetic tested unchanged on the new native inputs; no protocol inference."}
    try:
        for rank, audit in audits.items():
            report["initial_states"].append(qualify_initial(audit, directory))
            print("TARGET_QWEN_INITIAL_STATE_QUALIFIED", options.case, rank, flush=True)
        report["pipeline"] = qualify_pipeline(audits, row)
        report["moe"] = qualify_moe(audits, directory)
        report["parallel"] = qualify_parallel_collectives(directory / "parallel", sorted(audits), row["steps"])
        report["parallel"].update(execution_completed=True, native_directory=str(directory / "parallel"),
            native_work_report=str(business_path), native_work_sha256=report["native_business_sha256"],
            source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("parallel_collective_replay.py", "qwen_parallel_replay.py")})
        if not report["parallel"]["passed"]:
            raise ValueError("Input-only target Qwen TP/EP assembly differs from native")
        report["scalar_schedule"] = qualify_reductions(audits, directory, options.chunk_elements, ring, report["reductions"], overlap_case=overlap_case, native_business=business)
        if ring is not None:
            report["ring_schedule"] = dict(ring, native_input_directory=str(directory / "samples/audit/reductions"))
        report.update(execution_completed=True, passed=True, ranks=row["world_size"], steps=row["steps"],
            total_rank_steps=row["world_size"] * row["steps"], pipeline_operands=len(report["pipeline"]),
            input_only_reductions=len(report["reductions"]),
            reduction_group_sizes=dict(Counter(len(item["members"]) for item in report["reductions"])))
        if overlap_case is not None:
            report.update(case=overlap_case.name, overlap_grad_reduce=True, ddp_bucket_size=overlap_case.bucket_size,
                bucket_layouts={str(rank): overlap_case.bucket_layout(rank, business) for rank in audits})
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        names = (Path(__file__), Path(__file__).with_name("qualify_target_dense_operands.py"),
                 Path(__file__).with_name("dense_reduction_replay.py"), Path(__file__).with_name("parallel_collective_replay.py"))
        if overlap_case is not None:
            names += (Path(__file__).with_name("target_timing_cases.py"),)
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in names}
        for path in (options.output, options.local_report):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as output:
                json.dump(report, output, indent=2)
    print("TARGET_QWEN_NATIVE_INPUTS_QUALIFIED", options.case, report["total_rank_steps"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
