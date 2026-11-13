"""Compare first-dispatch native peer payloads with the actual fake self contribution."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from typing import List


def expert_groups(source, arguments):
    """Resolve groups through the same rank generator as native initialization."""
    path = source / "megatron/core/parallel_state.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in
             ("generate_masked_orthogonal_rank_groups", "RankGenerator")]
    initialize = next(node for node in tree.body if getattr(node, "name", None) == "initialize_model_parallel")
    order = ast.literal_eval(initialize.args.defaults[-1])
    namespace = {"List": List}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    sizes = {name: int(arguments[field]) for name, field in
             (("tp", "tensor_model_parallel_size"), ("ep", "expert_model_parallel_size"),
              ("dp", "data_parallel_size"), ("pp", "pipeline_model_parallel_size"),
              ("cp", "context_parallel_size"))}
    if sizes["tp"] != 1:
        raise ValueError("This first-dispatch peer diagnosis requires the expert-replicas TP1 case")
    groups = namespace["RankGenerator"](**sizes, order=order).get_ranks("ep", independent_ep=True)
    return groups, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--native-audit-directory", type=Path, required=True)
    parser.add_argument("--fake-work-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    for path in (options.native_audit_directory, options.fake_work_directory, options.output):
        path.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    import torch
    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity

    first = json.loads((options.native_audit_directory / "rank0.json").read_text())
    groups, group_hash = expert_groups(options.native_source, first["arguments"])
    report = {"scope": "First native MoE dispatch peer reconstruction only; no CUDA or timing.",
              "python": sys.version, "torch": torch.__version__, "expert_groups": groups,
              "rank_generator_sha256": group_hash, "ranks": []}
    for group in groups:
        records = {}
        audits = {}
        paths = {}
        for rank in group:
            path = options.native_audit_directory / ("rank" + str(rank) + ".json")
            raw = path.read_bytes()
            audit = json.loads(raw)
            step = audit["steps"][0]
            expected = min(step["moe"], key=lambda row: (row["microbatch"], row["layer"]))
            snapshot = Path(step["native_moe_snapshot"]["path"])
            snapshot.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
            if snapshot.stat().st_size != step["native_moe_snapshot"]["bytes"]:
                raise ValueError("Native MoE snapshot size differs from its retained audit")
            saved = torch.load(snapshot, map_location="cpu")
            if saved["rank"] != rank or saved["step"] != 0:
                raise ValueError("Native MoE snapshot has a different rank/step")
            selected = next(row for row in saved["records"] if
                            (row["layer"], row["microbatch"]) == (expected["layer"], expected["microbatch"]))
            for name in ("input", "routing_indices", "dispatched_input"):
                if identity(tensor_identity(selected[name])) != identity(expected[name]):
                    raise ValueError("Native tensor differs from its actual audit: " + name)
            records[rank] = {name: selected[name].clone() for name in
                             ("input", "routing_indices", "dispatched_input")}
            audits[rank] = audit
            paths[rank] = {"native_audit_sha256": hashlib.sha256(raw).hexdigest(),
                           "native_snapshot": str(snapshot), "snapshot_bytes": snapshot.stat().st_size}
            del saved, selected
        for rank in group:
            expected = min(audits[rank]["steps"][0]["moe"], key=lambda row: (row["microbatch"], row["layer"]))
            full_parts, self_parts = [], []
            peer_rows = 0
            for expert in expected["local_expert_indices"]:
                for peer in group:
                    source = records[peer]
                    token_rows = (source["routing_indices"] == expert).nonzero(as_tuple=True)[0]
                    part = source["input"].reshape(-1, source["input"].shape[-1])[token_rows]
                    full_parts.append(part)
                    self_parts.append(part if peer == rank else torch.zeros_like(part))
                    if peer != rank:
                        peer_rows += part.shape[0]
            full = torch.cat(full_parts)
            self_only = torch.cat(self_parts)
            fake_path = options.fake_work_directory / ("rank" + str(rank)) / ("expert_replicas_rank" + str(rank)) / "rank0.json"
            fake_raw = fake_path.read_bytes()
            fake = json.loads(fake_raw)
            actual = next(row for row in fake["steps"][0]["moe"] if
                          (row["layer"], row["microbatch"]) == (expected["layer"], expected["microbatch"]))
            result = {"rank": rank, "layer": expected["layer"], "microbatch": expected["microbatch"],
                      **paths[rank], "fake_audit_sha256": hashlib.sha256(fake_raw).hexdigest(),
                      "native_dispatch_shape": list(records[rank]["dispatched_input"].shape),
                      "peer_token_rows": peer_rows, "total_token_rows": full.shape[0],
                      "native_peer_assembly_exact": torch.equal(full, records[rank]["dispatched_input"]),
                      "fake_self_assembly_exact": identity(tensor_identity(self_only)) == identity(actual["dispatched_input"]),
                      "fake_input_exact": identity(expected["input"]) == identity(actual["input"]),
                      "fake_routing_exact": identity(expected["routing_indices"]) == identity(actual["routing_indices"]),
                      "missing_peer_elements": int(torch.count_nonzero(full - self_only))}
            report["ranks"].append(result)
        del records, audits
    report["passed"] = all(row[name] for row in report["ranks"] for name in
                           ("native_peer_assembly_exact", "fake_self_assembly_exact", "fake_input_exact", "fake_routing_exact"))
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_EXPERT_PEER_DIAGNOSIS", report["passed"], len(report["ranks"]), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
