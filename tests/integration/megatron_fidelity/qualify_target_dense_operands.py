"""Qualify completed target Dense native operands before singleton fake execution."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity


REDUCTIONS = {"SUM": torch.add, "MAX": torch.maximum, "MIN": torch.minimum}


def input_identity(tensor, chunk_elements):
    """Hash large contiguous native sends without copying the entire buffer."""
    if not tensor.is_contiguous():
        raise ValueError("Native reduction qualification requires contiguous inputs")
    flat = tensor.reshape(-1)
    raw_digest = hashlib.sha256()
    normalized_digest = hashlib.sha256()
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start:start + chunk_elements]
        raw_digest.update(chunk.view(torch.uint8).numpy().tobytes())
        if chunk.is_floating_point():
            chunk = chunk.clone()
            chunk[chunk == 0] = 0
        normalized_digest.update(chunk.view(torch.uint8).numpy().tobytes())
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": normalized_digest.hexdigest(), "raw_sha256": raw_digest.hexdigest()}


def reduction_identity(inputs, op, chunk_elements):
    """Fingerprint an input-only reduction without retaining a full output buffer."""
    if op not in REDUCTIONS:
        raise ValueError("Target Dense qualification requires SUM, MAX or MIN")
    if len(inputs) not in (1, 2) and not (len(inputs) == 4 and op == "SUM"
            and inputs[0].numel() == 1 and inputs[0].dtype == torch.int32):
        raise ValueError("Target Dense qualification requires singleton/two-member reductions or four-member int32 scalar SUM")
    if any(tensor.shape != inputs[0].shape or tensor.dtype != inputs[0].dtype for tensor in inputs):
        raise ValueError("Native reduction operands have different shapes or dtypes")
    values = [tensor.reshape(-1) for tensor in inputs]
    digest = hashlib.sha256()
    for start in range(0, values[0].numel(), chunk_elements):
        output = values[0][start:start + chunk_elements].clone()
        for value in values[1:]:
            output = REDUCTIONS[op](output, value[start:start + chunk_elements])
        if output.is_floating_point():
            output[output == 0] = 0
        digest.update(output.view(torch.uint8).numpy().tobytes())
    return {"shape": list(inputs[0].shape), "dtype": str(inputs[0].dtype), "sha256": digest.hexdigest()}


def peer_collective(reference_records, ordinal, peer_records):
    """Match ordered calls within the same members, preserving each rank's ordinal."""
    reference = reference_records[ordinal]
    members = reference["members"]
    group_ordinal = sum(row["members"] == members for row in reference_records[:ordinal])
    candidates = [row for row in peer_records if row["members"] == members]
    if group_ordinal >= len(candidates):
        raise ValueError("Native peer has fewer collective calls for the same members")
    peer = candidates[group_ordinal]
    if any(peer[key] != reference[key] for key in ("step", "op")) or any(
            peer["input_identity"][key] != reference["input_identity"][key] for key in ("shape", "dtype")):
        raise ValueError("Native peer collective order/op/shape/dtype differs")
    return peer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    options = parser.parse_args()
    if options.chunk_elements <= 0:
        parser.error("chunk-elements must be positive")
    sys.path.insert(0, str(options.target_source.resolve()))
    from target_work_audit import state_identities
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    business = json.loads((native / "business.json").read_text())
    if not business.get("execution_completed") or not business.get("qualified_native_operands"):
        raise ValueError("Target native operand capture is incomplete")
    audits = {}
    for row in business["ranks"]:
        path = Path(row["report"])
        path.resolve().relative_to(native)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["report_sha256"]:
            raise ValueError("Target native audit changed after publication")
        audits[row["rank"]] = json.loads(path.read_text())
    if sorted(audits) != list(range(4)):
        raise ValueError("Target Dense native publication must contain all four ranks")
    steps = {len(audit["steps"]) for audit in audits.values()}
    if len(steps) != 1 or next(iter(steps)) == 0:
        raise ValueError("Target native ranks have unequal or empty step windows")
    step_count = next(iter(steps))
    report = {"scope": "CPU native initialization/pipeline and input-only reduction qualification; not fake or timing acceptance.",
        "execution_completed": False, "native_directory": str(native), "python": sys.version,
        "torch": torch.__version__, "chunk_elements": options.chunk_elements,
        "native_business_sha256": hashlib.sha256((native / "business.json").read_bytes()).hexdigest(),
        "initial_states": [], "reductions": [], "pipeline": []}
    for rank, audit in audits.items():
        initial_path = Path(audit["initial_state"]["path"])
        initial_path.resolve().relative_to(native)
        before = initial_path.stat()
        if before.st_size != audit["initial_state"]["bytes"]:
            raise ValueError("Native initial checkpoint has a different size")
        initial = torch.load(initial_path, mmap=True, map_location="cpu", weights_only=False)
        if initial["rank"] != rank:
            raise ValueError("Native initial checkpoint belongs to another rank")
        actual = [{"name": f"{index}.{name}", **tensor_identity(chunk[name])}
            for index, chunk in enumerate(initial["model"])
            for name in [row["name"].split(".", 1)[1] for row in audit["parameter_shapes"]
                         if row["name"].startswith(f"{index}.")]]
        if identity(actual) != identity(audit["parameter_shapes"]):
            raise ValueError("Initial checkpoint model differs from the audited initialization")
        if identity(json.loads(json.dumps(state_identities(initial["optimizer"])))) != identity(audit["optimizer_initial_state"]):
            raise ValueError("Initial checkpoint optimizer differs from the audited initialization")
        if identity(state_identities(initial["rng_state"])) != identity(audit["initial_rng_state"]):
            raise ValueError("Initial checkpoint RNG differs from the audited initialization")
        if initial["scheduler"] != audit["scheduler_initial_state"]:
            raise ValueError("Initial checkpoint scheduler differs from the audited initialization")
        after = initial_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Initial checkpoint changed during qualification")
        report["initial_states"].append({"rank": rank, "path": str(initial_path),
            "bytes": after.st_size, "mtime_ns": after.st_mtime_ns, "model_optimizer_rng_scheduler_exact": True})
        del initial, actual
        print("TARGET_DENSE_INITIAL_STATE_QUALIFIED", rank, after.st_size, flush=True)
    for rank, audit in audits.items():
        if not audit["execution_completed"] or not audit["optimizer_norms_finite"]:
            raise ValueError("Target native audit has incomplete work or a non-finite optimizer")
        for ordinal, step in enumerate(audit["steps"]):
            if [step[key] for key in ("forward_count", "backward_count", "finalization_count", "optimizer_count")] != [4, 4, 1, 1]:
                raise ValueError("Target native step does not contain all required work")
            manifest = Path(step["native_reduction_inputs"])
            manifest.resolve().relative_to(native)
            records = json.loads(manifest.read_text())
            if not records["completed"] or (records["rank"], records["step"]) != (rank, ordinal):
                raise ValueError("Target native reduction manifest is incomplete or mismatched")
            for index, row in enumerate(records["records"]):
                members = row["members"]
                if len(members) not in (1, 2, 4) or rank not in members:
                    raise ValueError("Target Dense native reduction has an unqualified group size")
                # Each group/ordinal is reconstructed once, then checked against both native outputs.
                if rank != min(members):
                    continue
                inputs = []
                peers = []
                for peer in members:
                    peer_step = audits[peer]["steps"][ordinal]
                    peer_manifest = json.loads(Path(peer_step["native_reduction_inputs"]).read_text())
                    peer_record = peer_collective(records["records"], index, peer_manifest["records"])
                    if any(peer_record[key] != row[key] for key in ("step", "members", "op")):
                        raise ValueError("Native peer collective order/group/op differs")
                    path = Path(peer_record["path"])
                    path.resolve().relative_to(native)
                    if path.stat().st_size != peer_record["bytes"]:
                        raise ValueError("Native collective input has a different size")
                    payload = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                    if payload["rank"] != peer or any(payload[key] != peer_record[key] for key in
                            ("step", "ordinal", "members", "op")):
                        raise ValueError("Native collective payload belongs to another boundary")
                    if input_identity(payload["input"], options.chunk_elements) != peer_record["input_identity"]:
                        raise ValueError("Native original collective input changed")
                    inputs.append(payload["input"])
                    peers.append(peer_record)
                reconstructed = reduction_identity(inputs, row["op"], options.chunk_elements)
                if any(any(reconstructed[key] != peer["output_identity"][key] for key in reconstructed) for peer in peers):
                    raise ValueError("Input-only native reduction differs from a completed native output")
                report["reductions"].append({"step": ordinal, "ordinal": index, "members": members,
                    "op": row["op"], "peer_ordinals": [peer["ordinal"] for peer in peers],
                    "shape": reconstructed["shape"], "dtype": reconstructed["dtype"],
                    "original_inputs_exact": True, "completed_outputs_exact": True})
                del inputs, peers, payload
            for microbatch, boundary in enumerate(step["pipeline"]):
                peer = rank + 2 if rank < 2 else rank - 2
                peer_boundary = audits[peer]["steps"][ordinal]["pipeline"][microbatch]
                for prefix, field, peer_field in (("activation", "input", "output"),
                                                  ("grad", "output_gradient", "input_gradient")):
                    value = boundary[field]
                    if value is None:
                        continue
                    path = native / "samples" / "audit" / "pipeline" / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
                    tensor = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                    observed = identity(tensor_identity(tensor))
                    if observed != identity(value) or observed != identity(peer_boundary[peer_field]):
                        raise ValueError("Native pipeline receive differs from its recorded boundary or peer send")
                    report["pipeline"].append({"rank": rank, "peer": peer, "step": ordinal,
                        "microbatch": microbatch, "kind": prefix, "path": str(path),
                        "bytes": path.stat().st_size, "receive_and_peer_send_exact": True})
                    del tensor
            print("TARGET_DENSE_NATIVE_STEP_QUALIFIED", rank, ordinal,
                  len(report["reductions"]), len(report["pipeline"]), flush=True)
    if len(report["pipeline"]) != 4 * step_count * 4:
        raise ValueError("Target native pipeline publication has missing operands")
    report.update(execution_completed=True, passed=True, ranks=4, steps=step_count,
        total_rank_steps=4 * step_count, pipeline_operands=len(report["pipeline"]),
        input_only_reductions=len(report["reductions"]),
        source_sha256={str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
    print("TARGET_DENSE_NATIVE_INPUTS_QUALIFIED", report["input_only_reductions"], report["pipeline_operands"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
