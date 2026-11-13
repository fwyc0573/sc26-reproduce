"""Qualify native Qwen operands and test exact local-plus-peer reduction arithmetic."""

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

from audit_old_dense_work import tensor_identity
from dense_reduction_replay import DenseReductionReplay


def four_member_sums(inputs):
    """Evaluate the fifteen distinct binary FP32 addition trees for four operands."""
    for pair in combinations(range(4), 2):
        remaining = [index for index in range(4) if index not in pair]
        for third, last in (remaining, remaining[::-1]):
            name = f"((({pair[0]}+{pair[1]})+{third})+{last})"
            yield name, ((inputs[pair[0]] + inputs[pair[1]]) + inputs[third]) + inputs[last]
    for second in range(1, 4):
        remaining = [index for index in range(1, 4) if index != second]
        name = f"((0+{second})+({remaining[0]}+{remaining[1]}))"
        yield name, (inputs[0] + inputs[second]) + (inputs[remaining[0]] + inputs[remaining[1]])


def inspect(native, threads, chunk_mask_directory=None):
    import torch

    torch.set_num_threads(threads)
    report = {"scope": "CPU operand qualification and arithmetic hypotheses; no fake-state or timing acceptance.",
              "python": sys.version, "torch": torch.__version__, "threads": threads,
              "created_at": datetime.now(timezone.utc).isoformat(), "payloads": [], "groups": []}
    if not native.get("execution_completed"):
        raise ValueError("Native work is incomplete")
    for case in native["commands"]:
        groups = {}
        directories = {}
        for rank in case["ranks"]:
            if rank["complete_steps"] != len(rank["reduction_collectives"]):
                raise ValueError("Native reduction manifest count differs from complete steps")
            for entry in rank["reduction_collectives"]:
                path = Path(entry["manifest"]).resolve()
                path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
                raw = path.read_bytes()
                manifest = json.loads(raw)
                expected = {"rank": rank["rank"], "step": entry["step"]}
                if not manifest.get("completed") or any(manifest[key] != value for key, value in expected.items()):
                    raise ValueError("Native manifest rank/step/completion differs from work report")
                if len(manifest["records"]) != entry["collective_count"]:
                    raise ValueError("Native collective count differs from work report")
                directories[rank["rank"]] = path.parents[2]
                for ordinal, record in enumerate(manifest["records"]):
                    if any(record[key] != value for key, value in dict(expected, ordinal=ordinal).items()):
                        raise ValueError("Native record rank/step/ordinal differs from its manifest")
                    if rank["rank"] not in record["members"]:
                        raise ValueError("Native collective omits its recording rank")
                    group_key = (entry["step"], ordinal, tuple(record["members"]), record["op"])
                    peer_records = groups.setdefault(group_key, {})
                    if rank["rank"] in peer_records:
                        raise ValueError("Duplicate native collective peer")
                    peer_records[rank["rank"]] = (record, hashlib.sha256(raw).hexdigest())
        for (step, ordinal, members, op), peer_records in sorted(groups.items()):
            if set(peer_records) != set(members):
                raise ValueError("Native group has missing peer operands")
            tensors = []
            records = []
            reduced_output = None
            for rank in members:
                record, manifest_sha256 = peer_records[rank]
                path = Path(record["path"]).resolve()
                path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
                if path.stat().st_size != record["bytes"]:
                    raise ValueError("Native payload size differs from manifest")
                payload = torch.load(path, map_location="cpu", weights_only=True)
                for key in ("rank", "step", "ordinal", "op", "members", "input_identity"):
                    if payload[key] != record[key]:
                        raise ValueError("Native payload metadata differs from manifest")
                identity = tensor_identity(payload["input"])
                if identity != record["input_identity"] or not torch.isfinite(payload["input"]).all():
                    raise ValueError("Native input fingerprint or finiteness failed")
                item = {"case": case["case"], "rank": rank, "step": step, "ordinal": ordinal,
                        "members": list(members), "op": op, "path": str(path), "bytes": record["bytes"],
                        "manifest_sha256": manifest_sha256, "input_identity": identity,
                        "output_identity": record["output_identity"], "payload_exact": True}
                if "output_path" in record:
                    output_path = Path(record["output_path"]).resolve()
                    output_path.relative_to(Path("/mnt/codesign-exp/ycfeng"))
                    if output_path.stat().st_size != record["output_bytes"]:
                        raise ValueError("Native reduced tensor size differs from manifest")
                    output_payload = torch.load(output_path, map_location="cpu", weights_only=True)
                    for key in ("rank", "step", "ordinal", "op", "members", "input_identity", "output_identity"):
                        if output_payload[key] != record[key]:
                            raise ValueError("Native reduced tensor metadata differs from manifest")
                    if tensor_identity(output_payload["output"]) != record["output_identity"]:
                        raise ValueError("Native reduced tensor fingerprint differs from manifest")
                    if reduced_output is None:
                        reduced_output = output_payload["output"]
                    item.update(output_path=str(output_path), output_payload_exact=True)
                    del output_payload
                report["payloads"].append(item)
                tensors.append(payload["input"])
                records.append(record)
            expected = records[0]["output_identity"]
            if any(record["output_identity"] != expected for record in records):
                raise ValueError("Native peers report different output identities")
            if any(tensor.shape != tensors[0].shape or tensor.dtype != tensors[0].dtype for tensor in tensors):
                raise ValueError("Native peer input shape/dtype differs")
            result = {"case": case["case"], "step": step, "ordinal": ordinal, "members": list(members),
                      "op": op, "shape": list(tensors[0].shape), "dtype": str(tensors[0].dtype),
                      "output_identity": expected, "candidates": []}
            if len(members) == 2:
                for rank, tensor in zip(members, tensors):
                    replay = DenseReductionReplay(directories[rank], rank, step)
                    replay.ordinal = ordinal
                    replay.all_reduce(tensor.clone(), op, members)
                    result.setdefault("two_member_replay", []).append(dict(rank=rank, **replay.results[0]))
                result["exact_reconstruction"] = True
            elif len(members) == 4 and op == "SUM" and tensors[0].dtype == torch.float32:
                candidate_masks = (torch.zeros_like(reduced_output, dtype=torch.int32)
                                   if reduced_output is not None else None)
                if reduced_output is not None and chunk_mask_directory is None:
                    raise ValueError("Reduced-tensor diagnosis requires a chunk mask directory")
                for candidate_index, (name, value) in enumerate(four_member_sums(tensors)):
                    identity = tensor_identity(value)
                    exact = all(identity[key] == expected[key] for key in ("shape", "dtype", "sha256"))
                    candidate = {"tree": name, "identity": identity, "output_exact": exact}
                    if reduced_output is not None:
                        # Preserve tensor_identity equality, which normalizes signed zeros.
                        matches = value == reduced_output
                        candidate_masks.bitwise_or_(matches.to(torch.int32) * (1 << candidate_index))
                        delta = (value.double() - reduced_output.double()).abs()
                        candidate["different_elements"] = int(torch.count_nonzero(~matches))
                        candidate["max_absolute_difference"] = float(delta.max())
                        del delta, matches
                    result["candidates"].append(candidate)
                result["exact_reconstruction"] = any(item["output_exact"] for item in result["candidates"])
                if candidate_masks is not None:
                    import numpy as np

                    mask_path = chunk_mask_directory / f"{case['case']}_step{step}_ordinal{ordinal}_rank{members[0]}.npy"
                    with mask_path.open("xb") as output:
                        np.save(output, candidate_masks.numpy().astype("uint16"))
                    result["zero_candidate_elements"] = int(torch.count_nonzero(candidate_masks == 0))
                    result["candidate_masks"] = {"path": str(mask_path), "bytes": mask_path.stat().st_size,
                        "elements": candidate_masks.numel(), "dtype": "uint16",
                        "trees": [candidate["tree"] for candidate in result["candidates"]]}
                    del candidate_masks
            else:
                raise ValueError("Native Qwen capture contains an unsupported reduction hypothesis")
            report["groups"].append(result)
            print("QWEN_NATIVE_REDUCTION_GROUP", case["case"], step, ordinal, members,
                  "exact", result["exact_reconstruction"], flush=True)
            del tensors
    report["output_payload_count"] = sum(item.get("output_payload_exact", False) for item in report["payloads"])
    report["payload_count"] = len(report["payloads"])
    report["bytes"] = sum(item["bytes"] for item in report["payloads"])
    report["group_count"] = len(report["groups"])
    report["two_member_groups_exact"] = all(item["exact_reconstruction"] for item in report["groups"] if len(item["members"]) == 2)
    report["four_member_groups_exact"] = all(item["exact_reconstruction"] for item in report["groups"] if len(item["members"]) == 4)
    report["execution_completed"] = True
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-work-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--chunk-mask-directory", type=Path)
    options = parser.parse_args()
    native = json.loads(options.native_work_report.read_text())
    if native.get("reduction_output_directory") is not None and options.chunk_mask_directory is None:
        parser.error("reduced-tensor diagnosis requires --chunk-mask-directory")
    if options.chunk_mask_directory is not None:
        options.chunk_mask_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
        options.chunk_mask_directory.mkdir(parents=True, exist_ok=False)
    report = inspect(native, options.threads, options.chunk_mask_directory)
    report["native_work_sha256"] = hashlib.sha256(options.native_work_report.read_bytes()).hexdigest()
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with options.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print("QWEN_NATIVE_REDUCTION_INPUTS_QUALIFIED", report["payload_count"], report["group_count"],
          "DP2", report["two_member_groups_exact"], "DP4", report["four_member_groups_exact"], flush=True)


if __name__ == "__main__":
    main()
