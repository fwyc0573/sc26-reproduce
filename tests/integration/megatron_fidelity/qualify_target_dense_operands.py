"""Qualify completed target Dense native operands before singleton fake execution."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

from audit_old_dense_work import tensor_identity
from dense_reduction_replay import (
    REDUCTIONS, exact_scalar_reduction, peer_collective, scalar_sum_trees,
    tree_sum_reduction,
)
from compare_dense_work_audits import identity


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
    if len(inputs) not in (1, 2) and not exact_scalar_reduction(inputs[0], op):
        raise ValueError("Target qualification requires singleton/two-member arithmetic or an order-independent status scalar")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    from target_timing_cases import CASES, get_case
    parser.add_argument("--case", choices=[c.name for c in CASES.values() if c.family == "dense"], default="dense")
    parser.add_argument("--chunk-elements", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--memory-marker")
    parser.add_argument("--recording-marker")
    parser.add_argument("--submission-plan", type=Path, help="Sources refrozen by the submitting CP qualifier")
    options = parser.parse_args()
    if options.chunk_elements <= 0:
        parser.error("chunk-elements must be positive")
    sys.path.insert(0, str(options.target_source.resolve()))
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    business = json.loads((native / "business.json").read_text())
    case = get_case(options.case).operand_window(options.pilot_steps, memory_marker=options.memory_marker, recording_marker=options.recording_marker)
    if case.pilot_steps is not None:
        from target_timing_cases import check_operand_identity
        check_operand_identity(case, business)
    if case.cp > 1:
        from context_operands import binding
        binding(case, business, hashlib.sha256((native / 'business.json').read_bytes()).hexdigest(), 'all')
    if business.get('pilot_steps') != case.pilot_steps:
        raise ValueError('Native operand business belongs to a different pilot window')
    if not business.get("execution_completed") or not business.get("qualified_native_operands"):
        raise ValueError("Target native operand capture is incomplete")
    if case.configuration is not None and (business.get("case") != case.name or native != case.native_directory()):
        raise ValueError("Native operand business or directory belongs to another case")
    submitted = (json.loads(options.submission_plan.read_bytes())['source_sha256']
                 if options.submission_plan else [Path(__file__).resolve()])
    report = qualify_capture(case, native, business, options.chunk_elements, submitted)
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
    print("TARGET_DENSE_NATIVE_INPUTS_QUALIFIED", report["input_only_reductions"], report["pipeline_operands"], flush=True)
    return 0


def qualify_capture(case, native, business, chunk_elements, submitted, *, native_owner=None, native_verified=None):
    """Check the bound rank reports and their actual checkpoint, wire and reduction files."""
    from target_dataloader_flags import qualify_dataloader_flags
    from target_work_audit import state_identities
    if case.dense_te:
        from probe_target_model_constructors import checked_attention, check_recorded_attention, check_qualified_attention
        if business.get('case') != case.name:
            raise ValueError('Native operand business belongs to another case')
        checked_attention(case)
        check_recorded_attention(case, business, modules=False)
    audits = {}
    for row in business["ranks"]:
        path = Path(row["report"])
        path.resolve().relative_to(native)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["report_sha256"]:
            raise ValueError("Target native audit changed after publication")
        audit = json.loads(raw)
        if row["rank"] in audits or audit["logical_rank"] != row["rank"]:
            raise ValueError("Duplicate or misplaced native rank report")
        if case.dense_te:
            if audit.get('case') != case.name:
                raise ValueError('Native rank audit belongs to another case')
            check_recorded_attention(case, audit)
        audits[row["rank"]] = audit
    if sorted(audits) != list(range(case.world)):
        raise ValueError("Target Dense native publication must contain every registered rank")
    layouts = {}
    if case.configuration is not None and business.get("total_rank_steps") != case.world * case.steps:
        raise ValueError("Native publication has an incomplete rank-step window")
    if case.overlap_grad_reduce:
        for rank, audit in audits.items():
            layout = case.bucket_layout(rank, business)
            if audit.get("bucket_layout") != layout:
                raise ValueError("Native audit layout differs from the published rank layout")
            layouts[rank] = layout
    steps = {len(audit["steps"]) for audit in audits.values()}
    if len(steps) != 1 or next(iter(steps)) == 0:
        raise ValueError("Target native ranks have unequal or empty step windows")
    step_count = next(iter(steps))
    if case.configuration is not None and step_count != case.steps:
        raise ValueError("Native operands do not cover the registered training window")
    business_bytes = (native / 'business.json').read_bytes()
    if case.dense_te and 'attention_setting' not in business and json.loads(business_bytes) != business:
        raise ValueError('Historical native business differs from the supplied rank summaries')
    report = {**case.recording_identity, "case": case.name,
        "scope": "CPU native initialization/pipeline and input-only reduction qualification; not fake or timing acceptance.",
        "execution_completed": False, "native_directory": str(native), "python": sys.version,
        "torch": torch.__version__, "chunk_elements": chunk_elements,
        "native_business_sha256": hashlib.sha256(business_bytes).hexdigest(),
        "dataloader_flags_sent": qualify_dataloader_flags(audits),
        "initial_states": [], "reductions": [], "pipeline": []}
    if case.is_memory_pilot:
        from memory_pilot import header, require_header
        require_header(case, business)
        if business.get('native_directory') != str(native):
            raise ValueError('Foreign marked recorder directory')
        report.update(header(case))
    if case.requires_attention_readback or any('attention_setting' in a for a in audits.values()):
        report['attention_settings'] = [audits[rank].get('attention_setting') for rank in range(case.world)]
    if case.dense_te:
        check_qualified_attention(case, business, report, native_owner=native_owner, native_verified=native_verified, submitted=submitted)
    if case.cp > 1:
        from context_operands import qualify
        report['context_manifest'], drift = qualify(case, business, audits, native / 'samples/audit/context',
                                                    report['native_business_sha256'], submitted)
        if case.recording_marker is not None:
            from context_operands import send_inventory
            report['context_writer_inventory'] = [
                [send_inventory(r['endpoint'] for r in step['context_exchanges']) for step in audits[rank]['steps']]
                for rank in range(case.world)]
        report['harness_source_drift'] = {'context_native': drift}
        report['pilot_steps'] = case.pilot_steps
    if case.pilot_steps is not None:
        report['pilot_steps'] = case.pilot_steps
    scalar_candidates = {}
    observed_records, matched_records = set(), set()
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
        lane = list(range(rank % (case.world // case.pp), case.world, case.world // case.pp))
        for ordinal, step in enumerate(audit["steps"]):
            if [step[key] for key in ("forward_count", "backward_count", "finalization_count", "optimizer_count")] != [case.microbatches, case.microbatches, 1, 1]:
                raise ValueError("Target native step does not contain all required work")
            manifest = Path(step["native_reduction_inputs"])
            manifest.resolve().relative_to(native)
            raw = manifest.read_bytes()
            if case.is_memory_pilot:
                report.setdefault('reduction_manifest_sha256', {})[str(manifest)] = hashlib.sha256(raw).hexdigest()
            records = json.loads(raw)
            if not records["completed"] or (records["rank"], records["step"]) != (rank, ordinal):
                raise ValueError("Target native reduction manifest is incomplete or mismatched")
            if case.overlap_grad_reduce:
                expected = {json.dumps(row, sort_keys=True) for row in layouts[rank]}
                observed = []
                for record in records["records"]:
                    is_bucket = record.get("ddp_bucket") is True
                    metadata = record.get("ddp_bucket_metadata")
                    if is_bucket != (metadata is not None):
                        raise ValueError("Native overlap bucket flag/metadata disagree")
                    if is_bucket:
                        if metadata not in layouts[rank] or record["members"] != metadata["group_ranks"]:
                            raise ValueError("Native overlap bucket metadata/participants differ from layout")
                        observed.append(json.dumps(metadata, sort_keys=True))
                if len(observed) != len(set(observed)) or set(observed) != expected:
                    raise ValueError("Native overlap step omits, duplicates or changes a DDP bucket")
            for index, row in enumerate(records["records"]):
                if (row["rank"], row["step"], row["ordinal"]) != (rank, ordinal, index):
                    raise ValueError("Misplaced native reduction record")
                observed_records.add((rank, ordinal, index))
                members = row["members"]
                world_status = (case.pp > 2 and members == list(range(case.world))
                                and row["op"] == "SUM" and row["input_identity"]["shape"] == [1]
                                and row["input_identity"]["dtype"] == "torch.int32")
                if ((len(members) not in (1, 2, 4) and not world_status) or rank not in members
                        or len(set(members)) != len(members)):
                    raise ValueError("Target Dense native reduction has an unqualified group size")
                # Each group/ordinal is reconstructed once, then checked against every native output.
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
                    if case.overlap_grad_reduce and (
                            peer_record.get("ddp_bucket") != row.get("ddp_bucket")
                            or peer_record.get("ddp_bucket_metadata") != row.get("ddp_bucket_metadata")):
                        raise ValueError("Native peer DDP bucket identity/layout differs")
                    path = Path(peer_record["path"])
                    path.resolve().relative_to(native)
                    if path.stat().st_size != peer_record["bytes"]:
                        raise ValueError("Native collective input has a different size")
                    payload = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                    if payload["rank"] != peer or any(payload[key] != peer_record[key] for key in
                            ("step", "ordinal", "members", "op")):
                        raise ValueError("Native collective payload belongs to another boundary")
                    if input_identity(payload["input"], chunk_elements) != peer_record["input_identity"]:
                        raise ValueError("Native original collective input changed")
                    inputs.append(payload["input"])
                    peers.append(peer_record)
                    matched_records.add((peer, ordinal, peer_record["ordinal"]))
                # A four-stage TP1 model-parallel lane contributes one FP32 norm
                # operand per stage. Do not admit an unrelated group or a gradient buffer.
                pipeline_scalar = (case.dense_te and case.pp > 2 and members == lane
                                   and inputs[0].shape == (1,))
                scalar_sum = ((case.overlap_grad_reduce or pipeline_scalar)
                              and tree_sum_reduction(inputs[0], row["op"], members))
                if scalar_sum:
                    expected = identity(peers[0]["output_identity"])
                    if any(identity(peer["output_identity"]) != expected for peer in peers):
                        raise ValueError("Native scalar reduction peers report different completed outputs")
                    matching = [name for name, value in scalar_sum_trees(inputs)
                                if identity(tensor_identity(value)) == expected]
                    key = (tuple(members), tuple(inputs[0].shape))
                    group = scalar_candidates.setdefault(key, {
                        "members": list(members), "shape": list(inputs[0].shape),
                        "steps": [], "matching_trees": None,
                    })
                    group["matching_trees"] = (set(matching) if group["matching_trees"] is None
                        else group["matching_trees"] & set(matching))
                    if ordinal not in group["steps"]:
                        group["steps"].append(ordinal)
                    reconstructed = {"shape": list(inputs[0].shape), "dtype": str(inputs[0].dtype)}
                    completed_exact = bool(matching)
                else:
                    reconstructed = reduction_identity(inputs, row["op"], chunk_elements)
                    completed_exact = all(all(reconstructed[key] == peer["output_identity"][key]
                                              for key in reconstructed) for peer in peers)
                if not completed_exact:
                    raise ValueError("Input-only native reduction differs from a completed native output")
                reduction_result = {"step": ordinal, "ordinal": index, "members": members,
                    "op": row["op"], "peer_ordinals": [peer["ordinal"] for peer in peers],
                    "shape": list(inputs[0].shape), "dtype": str(inputs[0].dtype),
                    "original_inputs_exact": True, "completed_outputs_exact": True}
                if case.is_memory_pilot:
                    from memory_pilot import protected_tail
                    participants = reduction_result['participants'] = []
                    for peer, value in zip(peers, inputs, strict=True):
                        participant = dict(role=peer['role'], input_sha256=peer['input_identity']['sha256'],
                                           output_sha256=peer['output_identity']['sha256'])
                        tail = protected_tail(peer['role'])
                        if tail is not None:
                            participant.update(input_protected_sha256=tensor_identity(value[tail])['sha256'],
                                output_protected_sha256=reduction_identity([v[tail] for v in inputs], row['op'], chunk_elements)['sha256'])
                        if peer['role'] == 'loss':
                            if value.shape != (2,) or row['op'] != 'SUM':
                                raise ValueError('Wrong native loss reduction layout')
                            # These inputs have already reconstructed every peer's completed output exactly.
                            loss = inputs[0].clone()
                            for other in inputs[1:]:
                                loss.add_(other)
                            participant.update(input_values=value.tolist(), loss_values=loss.tolist())
                        participants.append(participant)
                if case.overlap_grad_reduce:
                    reduction_result.update(rank=rank,
                        ddp_bucket_metadata=row.get("ddp_bucket_metadata"))
                report["reductions"].append(reduction_result)
                del inputs, peers, payload
            if len(step["pipeline"]) != case.microbatches:
                raise ValueError(f"Rank {rank} step {ordinal}: incomplete pipeline microbatch inventory")
            previous, following = case.pipeline_neighbors(rank)
            for microbatch, boundary in enumerate(step["pipeline"]):
                if boundary["microbatch"] != microbatch:
                    raise ValueError(f"Rank {rank} step {ordinal}: misplaced pipeline microbatch")
                for prefix, field, peer_field, peer in (("activation", "input", "output", previous),
                                                       ("grad", "output_gradient", "input_gradient", following)):
                    value = boundary[field]
                    if (value is None) != (peer is None):
                        raise ValueError(f"Rank {rank} step {ordinal} mb {microbatch}: wrong {field} for peer {peer}")
                    if peer is None:
                        continue
                    peer_boundary = audits[peer]["steps"][ordinal]["pipeline"][microbatch]
                    path = native / "samples" / "audit" / "pipeline" / f"{prefix}_to_rank{rank}_iter{ordinal}_mb{microbatch}.pt"
                    tensor = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
                    # The memory protocol binds the entire recorded send to the receiver,
                    # including signed-zero bits. Keep the legacy numerical comparison intact.
                    normalize = (lambda x: x) if case.is_memory_pilot else identity
                    observed = normalize(tensor_identity(tensor))
                    if observed != normalize(value) or observed != normalize(peer_boundary[peer_field]):
                        raise ValueError(f"Rank {rank} step {ordinal} mb {microbatch}: native pipeline receive differs "
                                         f"from its {field} boundary or peer {peer} send")
                    report["pipeline"].append({"rank": rank, "peer": peer, "step": ordinal,
                        "microbatch": microbatch, "kind": prefix, "path": str(path),
                        "bytes": path.stat().st_size, "receive_and_peer_send_exact": True})
                    del tensor
            print("TARGET_DENSE_NATIVE_STEP_QUALIFIED", rank, ordinal,
                  len(report["reductions"]), len(report["pipeline"]), flush=True)
    if observed_records != matched_records:
        raise ValueError("Native reduction inventory contains unmatched peer calls")
    if len(report["pipeline"]) != step_count * sum(case.pipeline_receives_per_step(r) for r in audits):
        raise ValueError("Target native pipeline publication has missing operands")
    report.update(execution_completed=True, passed=True, ranks=case.world, steps=step_count,
        total_rank_steps=case.world * step_count, pipeline_operands=len(report["pipeline"]),
        input_only_reductions=len(report["reductions"]))
    if case.dense_te and case.pp > 2:
        for rank in case.stage_ranks(0):
            lane = tuple(range(rank, case.world, case.world // case.pp))
            calls = scalar_candidates.get((lane, (1,)), {})
            if set(calls.get("steps", ())) != set(range(step_count)):
                raise ValueError(f"Missing completed FP32 SUM evidence for pipeline lane {lane}")
    if case.overlap_grad_reduce or scalar_candidates:
        scalar_groups = []
        for group in scalar_candidates.values():
            trees = group.pop("matching_trees") or set()
            if not trees:
                raise ValueError("No single FP32 scalar tree matches every native Dense call")
            scalar_groups.append({"members": group["members"], "shape": group["shape"],
                "steps": sorted(group["steps"]), "tree": sorted(trees)[0]})
        reduction_directory = str(native / "samples/audit/reductions")
        report["scalar_schedule"] = {
            "passed": True, "execution_completed": True,
            "native_input_directory": reduction_directory, "groups": scalar_groups,
            "scope": "One fixed arithmetic tree per captured scalar group, exact for every occurrence; no NCCL protocol claim.",
        }
    if case.overlap_grad_reduce:
        report.update(case=case.name,
            state_comparison_policy="collective_inputs_and_reconstructed_outputs_authoritative_pre_dp_grads_observational",
            bucket_layouts={str(rank): layouts[rank] for rank in sorted(layouts)},
            source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                Path(__file__).resolve(), Path(__file__).with_name("dense_reduction_replay.py"),
                Path(__file__).with_name("target_work_audit.py"), Path(__file__).with_name("target_timing_cases.py"),
                Path(__file__).with_name("audit_old_dense_work.py"), Path(__file__).with_name("compare_dense_work_audits.py"))})
    else:
        report["source_sha256"] = {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if case.configuration is not None:
        report["case"] = case.name
    return report


if __name__ == "__main__":
    raise SystemExit(main())
