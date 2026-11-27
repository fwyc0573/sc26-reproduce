"""Audit or time target Dense fake training with qualified original native operands."""

from time import monotonic_ns

_ENTRY_NS = monotonic_ns()

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def comparison_fields(case):
    """Arithmetic and state comparisons required for this case in an exact replay receipt."""
    initial_fields = ("parameter_shapes", "optimizer_initial_state", "scheduler_initial_state",
                      "gradient_scaling_factors", "shared_weights", "initial_rng_state")
    step_fields = ("iteration", "forward_count", "backward_count", "finalization_count",
                   "optimizer_count", "batches", "pipeline", "rng_before_step",
                   "post_dp_grads", "grads_before_optimizer", "optimizer", "optimizer_state",
                   "model_weights_after_optimizer", "scheduler_before_step", "collective_count",
                   "rng_after_step")
    if case.context_operands:
        step_fields += ("returned_loss",)
    if not case.overlap_grad_reduce:
        step_fields = step_fields[:8] + ("pre_dp_grads",) + step_fields[8:]
    return initial_fields, step_fields


def compare_work(reference, candidate, case="dense"):
    """Compare all recorded arithmetic and state boundaries without copying results."""
    from compare_dense_work_audits import identity
    from target_timing_cases import get_case
    case = get_case(case)
    initial_fields, step_fields = comparison_fields(case)
    initial = {field: identity(reference[field]) == identity(candidate[field]) for field in initial_fields}
    steps = []
    for ordinal, (expected, actual) in enumerate(zip(reference["steps"], candidate["steps"], strict=True)):
        fields = {field: identity(expected[field]) == identity(actual[field]) for field in step_fields}
        steps.append({"ordinal": ordinal, "fields_equal": fields, "exact": all(fields.values())})
    result = {"initial_fields_equal": initial, "steps": steps,
              "exact": reference["execution_completed"] and candidate["execution_completed"]
                       and all(initial.values()) and bool(steps) and all(row["exact"] for row in steps)}
    if case.overlap_grad_reduce:
        result.update(state_comparison_policy=
            "pre_dp_grads_observational_native_capture_waits_for_bucket_reductions",
            excluded_state_fields=["pre_dp_grads"])
    return result


def replay_audit(entry, directory, reference, native_directory, case, native_business, qualification, costs=None):
    """Reuse native work observers and retain identities without duplicate tensor dumps."""
    import torch
    import target_work_audit as audit_module
    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity
    from dense_reduction_replay import DenseReductionReplay
    from target_dense_replay import restore_rng_state

    class OperandReplay:
        def __init__(self, directory, rank, step):
            bucket_layout = case.bucket_layout(rank, native_business) if case.overlap_grad_reduce else None
            schedules = {} if qualification is None else {
                "ring_schedule": qualification.get("ring_schedule"),
                "scalar_schedule": qualification.get("scalar_schedule")}
            self.replay = DenseReductionReplay(native_directory / "samples/audit/reductions", rank, step,
                bucket_layout=bucket_layout, **schedules)
            self.records = []
            self.ddp_bucket_by_tensor = None

        def all_reduce(self, tensor, op, members, original):
            if torch.distributed.get_backend() != "fake":
                raise ValueError("Strict fake operands require the native fake transport backend")
            ordinal = self.replay.ordinal
            self.replay.bucket_by_tensor = self.ddp_bucket_by_tensor or {}
            self.replay.all_reduce(tensor, op, members)
            # Native fake transport preserves work handles and coalescing metadata.
            result = original()
            self.records.append(dict(self.replay.records[ordinal], output_identity=tensor_identity(tensor)))
            return result

        def finish(self):
            self.replay.finish()
            if costs is not None:
                costs.reductions_finished(self.replay.step, self.replay.records)
            return self.replay._report_path(self.replay.rank)

    class WorkAudit(audit_module.NativeWorkAudit):
        cp_mode = "strict"

        def initialize(self, optimizer, scheduler):
            from target_dense_replay import restore_initial_state
            rng = restore_initial_state(self.model, optimizer, scheduler,
                                        reference["initial_state"]["path"], reference)
            restore_rng_state(rng)
            self.report.update(scope="Target Dense fake work/state with original native operands; not timing acceptance.",
                logical_rank=self.rank, physical_rank=0,
                parameter_shapes=self.weights(), optimizer_initial_state=audit_module.state_identities(optimizer.state_dict()),
                scheduler_initial_state=scheduler.state_dict(), shared_weights=audit_module.shared_weight_identities(self.model),
                initial_rng_state=audit_module.state_identities(self.rng_state()),
                gradient_scaling_factors=[bucket.gradient_scaling_factor for chunk in self.model
                    for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets])
            if identity(self.report["initial_rng_state"]) != identity(reference["initial_rng_state"]):
                raise ValueError("Restored fake initial RNG differs from native")

        def save_tensor(self, name, tensor):
            # The inherited observer retains the actual tensor identity. Original
            # native receives are already retained; a second tensor dump is unused.
            return

        @contextmanager
        def installed(self):
            with patch.object(audit_module, "DenseReductionCapture", OperandReplay), super().installed():
                yield self

    return WorkAudit(entry, directory, case=case if case.configuration is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    from target_timing_cases import CASES, get_case, training_arguments
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--case", choices=[c.name for c in CASES.values() if c.family == "dense"], default="dense")
    parser.add_argument("--timing-mode", choices=("off", "on", "nvtx", "on_nvtx"))
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--fit-memory", action="store_true")
    purpose = parser.add_mutually_exclusive_group()
    purpose.add_argument("--attention-budget-diagnostic", action="store_true")
    from attention_elapsed_plan import PURPOSES
    purpose.add_argument("--attention-replay", choices=PURPOSES, help="Predeclared report-only attention replay")
    parser.add_argument("--attention-plan", type=Path)
    parser.add_argument("--attention-slot")
    options = parser.parse_args()
    if not (bool(options.attention_replay) == bool(options.attention_plan) == bool(options.attention_slot)):
        parser.error('attention replay needs a predeclared plan and launch slot')
    case = get_case(options.case).operand_window(options.pilot_steps)
    if options.fit_memory:
        from fit_screen_memory import require_window, observe_step
        require_window(case)
        if options.timing_mode or options.attention_replay or options.attention_budget_diagnostic:
            parser.error('Fit replay requires the strict operand audit')
    if options.attention_replay or options.attention_budget_diagnostic or case.pilot_steps is not None:
        from context_budget_protocol import validate_replay_mode
        try:
            validate_replay_mode(case, options.timing_mode, options.warmup_steps, options.attention_budget_diagnostic, options.attention_replay)
        except ValueError as error:
            parser.error(str(error))
    if options.rank not in range(case.world):
        parser.error("Rank outside the registered case")
    if options.timing_mode and options.warmup_steps is None:
        from target_dense_timing_matrix import expected_counts
        options.warmup_steps = expected_counts(0, 'off')['warmup_steps']
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.output_directory.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng"))
    business_path = native / "business.json"
    if case.context_operands:
        from context_operands import need
        for path in (options.qualification_report, business_path):
            need(path.is_file(), options.rank, 'manifest binding', f'missing {path}')
    from replay_costs import ReplayCosts, CHILD, write_cost
    costs = (ReplayCosts(options.rank, options.timing_mode, options.warmup_steps, _ENTRY_NS)
             if case.context_operands and not (options.attention_replay or options.attention_budget_diagnostic) else None)
    read = costs.read if costs is not None else Path.read_bytes
    with costs.sources() if costs is not None else nullcontext():
        def bound_json(path):
            raw = read(path)
            return json.loads(raw), hashlib.sha256(raw).hexdigest()

        qualified, qualification_sha = bound_json(options.qualification_report)
        business, business_sha = bound_json(business_path)
        if case.context_operands:
            from context_operands import admit, require_release
            admit(case, business, qualified, business_sha, options.rank)
        if case.context_operands or case.pilot_steps is not None:
            from context_operands import require_release
            owner_file = case.evidence()['qualification_submission']
            owner = json.loads(read(owner_file)) if owner_file.is_file() else {}
            require_release(case, owner, qualification_sha, options.rank)
        if any(row.get('pilot_steps') != case.pilot_steps for row in (qualified, business)):
            raise ValueError('Operand qualification or business belongs to a different pilot window')
        if not (qualified["passed"] and qualified["execution_completed"]
                and business["qualified_native_operands"] and business["execution_completed"]
                and qualified["native_directory"] == str(native)
                and qualified["native_business_sha256"] == business_sha):
            raise ValueError("Complete source-bound native operand qualification is required")
        row = next(item for item in business["ranks"] if item["rank"] == options.rank)
        audit_path = Path(row["report"])
        audit_path.resolve().relative_to(native)
        reference, audit_sha = bound_json(audit_path)
        if audit_sha != row["report_sha256"]:
            if case.context_operands:
                need(False, options.rank, 'manifest binding', 'native rank audit changed after publication')
            raise ValueError("Native rank audit changed after publication")
        if case.configuration is not None:
            if (business.get("case") != case.name or qualified.get("case") != case.name
                    or native != case.native_directory()):
                raise ValueError("Native operands belong to another registered case")
            if (len(business.get("ranks", [])) != case.world
                    or any(len(item.get("steps", [])) != case.steps for item in business["ranks"])):
                raise ValueError("Native operand capture does not cover every rank and step")
        from target_dataloader_flags import replay_dataloader_flags
        setup_flags = replay_dataloader_flags(options.rank, reference, qualified)
        initial = next(item for item in qualified["initial_states"] if item["rank"] == options.rank)
        initial_path = Path(initial["path"])
        stat = initial_path.stat()
        if stat.st_size != initial["bytes"] or stat.st_mtime_ns != initial["mtime_ns"]:
            raise ValueError("Native initialization changed after CPU qualification")
    target = options.target_source.resolve()
    if case.configuration is not None:
        command = next(item["command"] for item in business["commands"] if item["case"] == case.name)
        training_args = training_arguments(case, business)
    else:
        command = business["command"]
        training_args = command[command.index("--audit-work") + 1:]
    if target != Path(command[command.index("--target-source") + 1]).resolve():
        raise ValueError("Fake target source differs from the native capture source")
    sys.path.insert(0, str(target))
    import torch
    import pretrain_gpt as entry
    from megatron.core.enums import ModelType
    from megatron.training.global_vars import initialize_runtime_services, set_run_config, unset_global_variables
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    from target_dense_replay import replay_pipeline_inputs, replay_dense_steps
    if not Path(entry.__file__).resolve().is_relative_to(target):
        raise ValueError("Fake training must use the pinned target entry")
    if torch.cuda.device_count() != 1:
        raise ValueError("Target Dense strict fake work requires one physical GPU")
    os.environ.update(RANK=str(options.rank), WORLD_SIZE=str(len(business["ranks"])), LOCAL_RANK="0")
    sys.argv = [str(target / "pretrain_gpt.py"), *training_args]
    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
    native_nan_check = args.check_for_nan_in_loss_and_grad
    unset_global_variables()
    sys.argv.append("--fake-process-group")
    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
    fake_nan_check = args.check_for_nan_in_loss_and_grad
    args.check_for_nan_in_loss_and_grad = native_nan_check
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_cfg = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_cfg)
    initialize_runtime_services(args, training=True)
    resolve_tokenizer_vocab_size(full_cfg, args.padded_vocab_size)
    full_cfg.validate()
    if args.train_iters != len(reference["steps"]):
        raise ValueError("Fake and native step windows differ")
    options.output_directory.mkdir(parents=True, exist_ok=False)
    audit = None
    capture = None
    if options.timing_mode is None:
        audit = replay_audit(entry, options.output_directory / "audit", reference, native,
                             case, business, qualified if case.overlap_grad_reduce or case.pp > 2 else None, costs)
    else:
        from capture_target_native import load_module
        root = Path(__file__).resolve().parents[3]
        cmd = load_module("target_dense_timing_cmd", root / "megatron/profiler/cmd.py").CMD
        capture_type = load_module("target_dense_timing_capture", root / "megatron/profiler/core020_capture.py").CoarseCapture
        if not 0 <= options.warmup_steps < len(reference["steps"]):
            raise ValueError("Timing warmup must leave at least one measured native step")
        capture = capture_type(cmd, options.warmup_steps, options.timing_mode)
        capture.cmd_args.fake_current_rank_id = options.rank
        capture.cmd_args.is_scaling_mode = True
        replay_range = lambda: cmd.replay_io_range(capture.cmd_args)
    observation = nullcontext()
    if case.context_operands:
        if costs is None or capture is None:  # Only ordinary timed replays publish a completion witness.
            from context_operand_runtime import ContextOperands as runtime
        else:
            from context_replay_completion import ReplayOperands as runtime
        from capture_target_native import load_module
        if capture is None:
            cmd = load_module("cp_untimed_cmd", Path(__file__).resolve().parents[3] / "megatron/profiler/cmd.py").CMD
            replay_range = lambda: cmd.replay_io_range(None)
        with costs.sources() if costs is not None else nullcontext():
            cp = runtime.replay(case, native / "samples/audit/context", business, qualified,
                business_sha, options.rank, reference, timed=capture is not None, diagnostic_capture=capture if options.attention_budget_diagnostic else None,
                attention_capture=capture if options.attention_replay else None, attention=options.attention_replay,
                io_range=replay_range, submitted=[Path(__file__).resolve()])
        observation = cp.installed(audit=audit, capture=capture)
    entry.train_valid_test_datasets_provider.is_distributed = True
    report = {"execution_completed": False, "rank": options.rank, "python": sys.version,
              "torch": torch.__version__, "native_nan_check": native_nan_check,
              "fake_admission_nan_check": fake_nan_check, "restored_nan_check": args.check_for_nan_in_loss_and_grad,
              "scope": "Native target fake-group training with strict original operands and recorded state boundaries; no timing acceptance."}
    if case.configuration is not None:
        report["case"] = case.name
        if case.pilot_steps is not None:
            report.update(pilot_steps=case.pilot_steps, qualification_sha256=qualification_sha)
        if case.context_operands:
            from probe_target_model_constructors import resolved_control
            config = model_cfg.transformer
            report.update(arguments=training_args, resolved_configuration=resolved_control(args, config),
                context_attention=dict(cp_comm_type=config.cp_comm_type, num_query_groups=config.num_query_groups,
                                       kv_channels=config.kv_channels),
                qualification_sha256=qualification_sha)
            report["pilot_steps"] = case.pilot_steps
            report["harness_source_drift"] = cp.harness_source_drift
    if options.attention_replay:
        from context_attention_landmarks import replay_identity, AttentionLandmarks
        report['attention_replay'] = replay_identity(case, options.rank, options.attention_replay,
            cp.manifest, report['qualification_sha256'], target, torch, options.attention_plan, options.attention_slot)
        import time
        report['launch_start_ns'] = time.monotonic_ns()
        if options.attention_replay and options.attention_replay != 'marker-free':
            landmarks = AttentionLandmarks(cp, capture, torch.cuda, report['attention_replay'])
            replay_range = landmarks.replay_io(replay_range)
            cp.io_range = replay_range
            observation = landmarks.installed(observation)
    if options.attention_budget_diagnostic:
        from uuid import uuid4
        from context_budget_diagnostic import installed, source_hashes, PROTOCOL
        from context_operands import seal
        run = uuid4().hex
        report['budget_diagnostic'] = dict(protocol=PROTOCOL, run=run, manifest=seal(cp.manifest),
            qualification_sha256=qualification_sha,
            CUDA_DEVICE_MAX_CONNECTIONS=os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS'),
            sources=source_hashes(case, target, Path(torch.__file__).resolve().parents[1]))

        @contextmanager
        def diagnostic(operand_observer):
            with operand_observer, installed(case, cp, capture, run):
                yield
        observation = diagnostic(observation)
    accounting = costs.installed(cp, audit) if costs is not None else nullcontext()
    try:
        if capture is None:
            with audit.installed(), replay_pipeline_inputs(native / "samples/audit/pipeline", reference) as received, setup_flags, observation, accounting, \
                    (observe_step(case, options.rank, args, model_cfg.transformer, report, options.output_directory)
                     if options.fit_memory else nullcontext()):
                entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                               entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
            candidate_path = options.output_directory / "audit" / f"rank{options.rank}.json"
            with costs.phase('strict.audit.compare') if costs is not None else nullcontext():
                candidate = json.loads(candidate_path.read_text())
                verdict = compare_work(reference, candidate, case)
                if costs is not None:
                    costs.bytes['strict.audit.compare']['file_extent'] += candidate_path.stat().st_size
            if case.context_operands:
                from context_operands import seal
                report['context_manifest_sha256'] = seal(cp.manifest)
            report.update(comparison=verdict, pipeline_receives=len(received),
                          recorded_state_steps=len(audit.report["steps"]))
            if not verdict["exact"]:
                raise ValueError("Target fake work or recorded state differs from native")
        else:
            report.update(timing_mode=options.timing_mode, warmup_steps=options.warmup_steps,
                scope="Target Dense coarse timing with strict native input replay; accuracy comparison is separate.")
            with capture.installed(entry), replay_dense_steps(native, reference, replay_range,
                    qualification=qualified if case.overlap_grad_reduce else None,
                    scalar_schedule=qualified["scalar_schedule"] if case.pp > 2 and not case.overlap_grad_reduce else None,
                    case=case, native_business=business, costs=costs) as reductions, \
                    replay_pipeline_inputs(native / "samples/audit/pipeline", reference, replay_range) as received, setup_flags, observation, accounting:
                entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                               entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
            for sample, expected in zip(capture.samples, reference["steps"], strict=True):
                if any(sample[name] != expected[name] for name in
                       ("iteration", "forward_count", "backward_count", "optimizer_count")):
                    raise ValueError("Fake timing work counts or iteration differ from the native audit")
            report.update(pipeline_receives=len(received), reductions=reductions,
                          recorded_steps=len(capture.samples))
        if options.attention_replay and options.attention_replay != 'marker-free':
            report['landmarks_sha256'] = landmarks.write(options.output_directory / 'attention-landmarks.json')
        if options.attention_replay:
            report['launch_stop_ns'] = time.monotonic_ns()
        if costs is not None and capture is not None:
            from context_operands import seal
            report.update(context_manifest_sha256=seal(cp.manifest), context_steps=cp.completed_steps)
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        with costs.phase('artifact.seal') if costs is not None else nullcontext():
            if capture is not None:
                report["samples"] = capture.samples
                trace = "\n".join(capture.traces.get(options.rank, [])) + "\n"
                with (options.output_directory / f"rank{options.rank}.txt").open("x") as output:
                    output.write(trace)
                if case.context_operands:
                    report['trace_sha256'] = hashlib.sha256(trace.encode()).hexdigest()
            if costs is not None and report.get('passed'):
                report['replay_cost_receipt'] = CHILD
            paths = (Path(__file__), audit_path, options.qualification_report)
            report["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
            with (options.output_directory / "business.json").open("x") as output:
                json.dump(report, output, indent=2)
            if costs is not None:
                costs.bytes['artifact.seal']['hashed_file_extent'] += sum(path.stat().st_size for path in paths)
                costs.bytes['artifact.seal']['written'] += (options.output_directory / 'business.json').stat().st_size
                if capture is not None:
                    costs.bytes['artifact.seal']['written'] += len(trace.encode())
        if costs is not None and report.get('passed'):
            costs.inventory(reference)
            write_cost(options.output_directory / CHILD, costs.receipt(capture.samples if capture else ()))
    if capture is None:
        print("TARGET_DENSE_STRICT_FAKE_PASS", options.rank, len(audit.report["steps"]), flush=True)
    else:
        print("TARGET_DENSE_TIMING_CAPTURED", options.rank, options.timing_mode, len(capture.samples), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
