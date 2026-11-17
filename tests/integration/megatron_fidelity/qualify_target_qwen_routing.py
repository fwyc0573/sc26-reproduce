"""Reconstruct native dispatcher metadata from qualified original routing maps."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity


def dispatcher_metadata(module, routing_map, peer_counts, *, tp_size, ep_size, tp_rank, experts):
    """Run the pinned native preprocess with CPU allocation/synchronization fixtures."""
    fixture = SimpleNamespace(drop_and_pad=False,
        config=SimpleNamespace(moe_expert_capacity_factor=None,
            moe_router_padding_for_quantization=False, moe_router_topk=int(routing_map.sum(1)[0]),
            moe_permute_fusion=False),
        num_experts=routing_map.size(1), num_local_experts=len(experts), ep_size=ep_size,
        tp_size=tp_size, tp_rank=tp_rank, local_expert_indices=experts, tp_ep_group=object(),
        _maybe_update_cuda_sync_point=lambda point: None,
        cuda_sync_point_priority={None: 0}, cuda_dtoh_point=None, cuda_sync_point=None)
    with patch.object(module, "gather_from_sequence_parallel_region", return_value=peer_counts):
        tokens = module.MoEAlltoAllTokenDispatcher.preprocess(fixture, routing_map)
    return {"input_splits": fixture.input_splits.tolist(), "output_splits": fixture.output_splits.tolist(),
        "output_splits_tp": fixture.output_splits_tp.tolist(), "tokens_per_expert": tokens.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.target_source.resolve()))
    from megatron.core.transformer.moe import token_dispatcher

    if not Path(token_dispatcher.__file__).resolve().is_relative_to(args.target_source.resolve()):
        raise ValueError("Routing qualification requires the pinned native dispatcher")
    qualified = json.loads(args.qualification_report.read_text())
    if not (qualified["passed"] and qualified["execution_completed"] and qualified["case"] == "tensor_parallel"):
        raise ValueError("Complete original TP qualification is required")
    for name, digest in qualified["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Original qualified source changed: " + name)
    native = Path(qualified["native_directory"])
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    business_path = native / "business.json"
    if hashlib.sha256(business_path.read_bytes()).hexdigest() != qualified["native_business_sha256"]:
        raise ValueError("Original native business changed")
    business = json.loads(business_path.read_text())
    case = next(row for row in business["commands"] if row["case"] == qualified["case"])
    audits = {}
    for row in case["ranks"]:
        path = Path(row["report"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["report_sha256"]:
            raise ValueError("Original native rank audit changed")
        audits[row["rank"]] = json.loads(path.read_text())
    report = {"execution_completed": False, "passed": False, "case": qualified["case"],
        "native_directory": str(native), "qualification_sha256": hashlib.sha256(args.qualification_report.read_bytes()).hexdigest(),
        "python": sys.version, "torch": torch.__version__, "steps": case["steps"], "ranks": list(audits),
        "checks": [], "scope": "CPU native dispatcher metadata from original routing inputs; no GPU/state/timing acceptance."}
    try:
        for step in range(case["steps"]):
            routes, manifests = {}, {}
            for rank, audit in audits.items():
                entry = audit["steps"][step]
                receipt = entry["native_moe_snapshot"]
                path = Path(receipt["path"])
                if path.stat().st_size != receipt["bytes"]:
                    raise ValueError("Original MoE snapshot size changed")
                snapshot = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                if (snapshot["rank"], snapshot["step"]) != (rank, step):
                    raise ValueError("Original MoE snapshot identity changed")
                records = []
                for actual, recorded in zip(snapshot["records"], entry["moe"], strict=True):
                    routing_map = actual["routing_indices"]
                    if identity(tensor_identity(routing_map)) != identity(recorded["routing_indices"]):
                        raise ValueError("Original router input changed")
                    records.append({"layer": recorded["layer"], "microbatch": recorded["microbatch"],
                        "map": routing_map.clone(), "counts": routing_map.sum(0).long(),
                        "experts": recorded["local_expert_indices"], "tokens": recorded["tokens_per_expert"]})
                routes[rank] = records
                manifests[rank] = json.loads((Path(qualified["case_directory"]) / "parallel" / f"rank{rank}" /
                    f"step{step}" / "collectives.json").read_text())["records"]
            for rank, rows in routes.items():
                tp = next(row["members"] for row in manifests[rank] if row["kind"] == "reduce_scatter")
                ep = next(row["members"] for row in manifests[rank] if row["kind"] == "all_to_all")
                members = sorted({peer for member in tp for row in manifests[member]
                    if row["kind"] == "all_to_all" for peer in row["members"]})
                if len(members) != len(tp) * len(ep):
                    raise ValueError("Original TP and EP groups do not form the configured joint group")
                checks, expected_splits = [], Counter()
                for ordinal, row in enumerate(rows):
                    peers = [routes[peer][ordinal] for peer in members]
                    if any((peer["layer"], peer["microbatch"]) != (row["layer"], row["microbatch"]) for peer in peers):
                        raise ValueError("Original peer routing order differs")
                    counts = torch.cat([peer["counts"] for peer in peers])
                    metadata = dispatcher_metadata(token_dispatcher, row["map"], counts,
                        tp_size=len(tp), ep_size=len(ep), tp_rank=tp.index(rank), experts=row["experts"])
                    if metadata["tokens_per_expert"] != row["tokens"]:
                        raise ValueError("Original peer routing inputs do not reconstruct native expert token counts")
                    sent, received = tuple(metadata["input_splits"]), tuple(metadata["output_splits"])
                    expected_splits[sent, received] += 3
                    expected_splits[received, sent] += 3
                    checks.append({"ordinal": ordinal, "layer": row["layer"], "microbatch": row["microbatch"],
                        "members": members, "inputs": [peer["counts"].tolist() for peer in peers], **metadata})
                actual_splits = Counter((tuple(row["input_splits"]), tuple(row["output_splits"]))
                    for row in manifests[rank] if row["kind"] == "all_to_all")
                if actual_splits != expected_splits:
                    raise ValueError("Reconstructed forward/backward split inventory differs from native")
                report["checks"].append({"rank": rank, "step": step, "records": checks,
                    "expert_tokens_exact": True, "all_to_all_split_inventory_exact": True})
                print("TARGET_ROUTING_INPUTS_QUALIFIED", rank, step, len(checks), flush=True)
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(token_dispatcher.__file__))}
        for path in (args.output, args.local_report):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as stream:
                json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
