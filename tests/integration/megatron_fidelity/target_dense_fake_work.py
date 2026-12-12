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
    if case.requires_attention_readback:
        initial_fields += ('attention_setting',)
    step_fields = ("iteration", "forward_count", "backward_count", "finalization_count",
                   "optimizer_count", "batches", "pipeline", "rng_before_step",
                   "post_dp_grads", "grads_before_optimizer", "optimizer", "optimizer_state",
                   "model_weights_after_optimizer", "scheduler_before_step", "collective_count",
                   "rng_after_step")
    if case.context_operands or case.is_memory_pilot:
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
    if case.requires_attention_readback or 'attention_setting' in reference:
        from probe_target_model_constructors import check_attention_pair
        check_attention_pair(case, reference, candidate)
    elif 'attention_setting' in candidate:
        # Released default-kernel recordings can predate readback. Still verify the live stage.
        from probe_target_model_constructors import check_recorded_attention
        check_recorded_attention(case, candidate)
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


def replay_audit(entry, directory, reference, native_directory, case, native_business, qualification, costs=None, memory_pilot=None):
    """Reuse native work observers and retain identities without duplicate tensor dumps."""
    import torch
    import target_work_audit as audit_module
    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity
    from dense_reduction_replay import DenseReductionReplay, MemoryReductionReplay
    from target_dense_replay import restore_rng_state

    class OperandReplay:
        def __init__(self, directory, rank, step):
            bucket_layout = case.bucket_layout(rank, native_business) if case.overlap_grad_reduce else None
            schedules = {} if qualification is None else {
                "ring_schedule": qualification.get("ring_schedule"),
                "scalar_schedule": qualification.get("scalar_schedule")}
            replay_class = DenseReductionReplay
            if memory_pilot is not None:
                replay_class = MemoryReductionReplay
                schedules['pilot'] = memory_pilot
                schedules['manifest_hashes'] = qualification['reduction_manifest_sha256']
            self.replay = replay_class(native_directory / "samples/audit/reductions", rank, step,
                bucket_layout=bucket_layout, **schedules)
            self.records = []
            self.ddp_bucket_by_tensor = None

        def all_reduce(self, tensor, op, members, original):
            if torch.distributed.get_backend() != "fake":
                raise ValueError("Strict fake operands require the native fake transport backend")
            ordinal = self.replay.ordinal
            self.replay.bucket_by_tensor = self.ddp_bucket_by_tensor or {}
            if memory_pilot is not None:
                from memory_pilot import reduction_role, reduction_lanes
                role = reduction_role(
                    audit.current, tensor, op, members, case, self.replay.rank, audit.report['resolved_configuration'])
                if role != self.replay.records[ordinal]['role']:
                    raise ValueError('Reduction at a different work boundary')
                self.replay.observed_lanes = reduction_lanes(role, memory_pilot.changed_weights)
            self.replay.all_reduce(tensor, op, members)
            # Native fake transport preserves work handles and coalescing metadata.
            result = original()
            self.records.append(dict(self.replay.records[ordinal], output_identity=tensor_identity(tensor)))
            return result

        def finish(self):
            results = self.replay.finish()
            if memory_pilot is not None:
                # Coalesced calls acquire their final identity when the real context exits.
                for row, completed in zip(results, self.records, strict=True):
                    if row.get('output_sha256') != completed['output_identity']['sha256']:
                        row['live_result_matches'] = False
                audit.current['memory_reductions'] = results
                memory_pilot.note_update(reference['steps'][self.replay.step], audit.current)
            if costs is not None:
                costs.observe(lambda: costs.reductions_finished(self.replay.step, self.replay.records))
            return self.replay._report_path(self.replay.rank)

    class WorkAudit(audit_module.NativeWorkAudit):
        cp_mode = "strict"
        if memory_pilot is not None:
            read_evidence = staticmethod(memory_pilot.diagnose)

        def initialize(self, optimizer, scheduler):
            from target_dense_replay import restore_initial_state
            rng = restore_initial_state(self.model, optimizer, scheduler,
                                        reference["initial_state"]["path"], reference)
            restore_rng_state(rng)
            self.report.update(scope="Target Dense fake work/state with original native operands; not timing acceptance.",
                logical_rank=self.rank, physical_rank=0,
                parameter_shapes=self.weights(), optimizer_initial_state=audit_module.state_identities(optimizer.state_dict(), self.inspect_parameter_cpu),
                scheduler_initial_state=scheduler.state_dict(), shared_weights=audit_module.shared_weight_identities(self.model),
                initial_rng_state=audit_module.state_identities(self.rng_state()),
                gradient_scaling_factors=[bucket.gradient_scaling_factor for chunk in self.model
                    for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets])
            if identity(self.report["initial_rng_state"]) != identity(reference["initial_rng_state"]):
                raise ValueError("Restored fake initial RNG differs from native")

        @contextmanager
        def observe_optimizer(self, optimizer):
            if memory_pilot is None:
                yield
                return
            from memory_pilot_work import optimizer_dispatch
            from contextlib import ExitStack
            completed = self.current.setdefault('updated_parameters', [])
            with ExitStack() as stack:
                memory_pilot.diagnose(lambda: stack.enter_context(optimizer_dispatch(optimizer, self.parameters(),
                                                                                     completed, memory_pilot.diagnose)))
                yield

        def send_identity(self, field, mb, tensor):
            if memory_pilot is None:
                return super().send_identity(field, mb, tensor)
            peer = case.pipeline_neighbors(self.rank)[int(field == 'output')]
            if peer is None:
                return super().send_identity(field, mb, tensor)
            expected = reference['steps'][self.ordinal]['pipeline'][mb][field]
            def inspect(cpu, actual):
                memory_pilot.diagnose(lambda: memory_pilot.pipeline_snapshot(native_directory / 'samples/audit/pipeline',
                    peer, self.ordinal, mb, field, expected, cpu, actual))
            return tensor_identity(tensor, inspect_cpu=inspect)

        def save_tensor(self, name, tensor):
            # The inherited observer retains the actual tensor identity. Original
            # native receives are already retained; a second tensor dump is unused.
            return

        @contextmanager
        def installed(self):
            with patch.object(audit_module, "DenseReductionCapture", OperandReplay), super().installed(), \
                    (memory_pilot.audit_observers(self, case) if memory_pilot is not None else nullcontext()):
                yield self

    audit = WorkAudit(entry, directory, case=case if case.configuration is not None else None)
    return audit


def publish_replay_report(report, directory, paths, reference, case, *, costs, capture, memory_pilot):
    """Seal required artifacts; a marked verdict is published only after optional accounting."""
    from replay_costs import CHILD, write_cost
    rank = report['rank']
    marked_costs = costs is not None and memory_pilot is not None
    business_path = directory / 'business.json'
    if memory_pilot:
        memory_pilot.bind_errors(report.setdefault('fit_memory', {}))
    with costs.bracket(costs.phase, 'artifact.seal') if costs is not None else nullcontext():
        if capture is not None:
            report["samples"] = capture.samples
            trace = "\n".join(capture.traces.get(rank, [])) + "\n"
            with (directory / f"rank{rank}.txt").open("x") as output:
                output.write(trace)
            if case.context_operands:
                report['trace_sha256'] = hashlib.sha256(trace.encode()).hexdigest()
        if costs is not None and report.get('passed'):
            report['replay_cost_receipt'] = CHILD
        report["source_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        if not marked_costs:
            with business_path.open('x') as output:
                json.dump(report, output, indent=2)
        if costs is not None:
            def count_artifacts():
                written = len(json.dumps(report, indent=2).encode()) if marked_costs else business_path.stat().st_size
                costs.bytes['artifact.seal'].update(hashed_file_extent=sum(p.stat().st_size for p in paths),
                                                   written=written + (len(trace.encode()) if capture else 0))
            costs.observe(count_artifacts)
    if costs is not None and report.get('passed'):
        def publish_cost():
            costs.inventory(reference)
            cost_report = costs.receipt(capture.samples if capture else ())
            if report.get('operand_pilot'):
                cost_report['attention_setting'] = report['attention_setting']
            if memory_pilot:
                from memory_pilot import MODE, header
                cost_report.update(schema='strict-replay-memory-cost-v1', mode=MODE, **header(case))
            write_cost(directory / CHILD, cost_report)
        costs.observe(publish_cost)
    if marked_costs:
        # Publish once, after even the final optional stats and cost write have returned.
        if memory_pilot.observer['errors']:
            report.update(passed=False, memory_comparison=None)
            report.pop('replay_cost_receipt', None)
        with business_path.open('x') as output:
            json.dump(report, output, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    from target_timing_cases import CASES, get_case
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--case", choices=[c.name for c in CASES.values() if c.family == "dense"], default="dense")
    parser.add_argument("--timing-mode", choices=("off", "on", "nvtx", "on_nvtx"))
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--recording-marker")
    purpose = parser.add_mutually_exclusive_group()
    purpose.add_argument("--operand-pilot", action="store_true", help="Report-only deterministic operand cost probe")
    purpose.add_argument("--fit-memory", action="store_true")
    purpose.add_argument("--memory-pilot", metavar="MARKER", help="Default-kernel memory evidence only")
    purpose.add_argument("--attention-budget-diagnostic", action="store_true")
    from attention_elapsed_plan import PURPOSES
    purpose.add_argument("--attention-replay", choices=PURPOSES, help="Predeclared report-only attention replay")
    purpose.add_argument("--regime-screen-plan",type=Path)
    parser.add_argument("--attention-plan", type=Path)
    parser.add_argument("--attention-slot")
    options = parser.parse_args()
    if not (bool(options.attention_replay) == bool(options.attention_plan) == bool(options.attention_slot)):
        parser.error('attention replay needs a predeclared plan and launch slot')
    if (options.recording_marker is not None) != options.operand_pilot:
        parser.error('--operand-pilot requires its own --recording-marker')
    case = get_case(options.case).operand_window(options.pilot_steps, memory_marker=options.memory_pilot,
                                                 recording_marker=options.recording_marker)
    memory_pilot = None
    if case.is_memory_pilot:
        from memory_pilot import MemoryPilot, header
        memory_pilot = MemoryPilot()
    measure_memory = options.fit_memory or memory_pilot is not None
    if measure_memory:
        from fit_screen_memory import require_window
        require_window(case)
        if options.timing_mode or options.attention_replay or options.attention_budget_diagnostic:
            parser.error('Fit replay requires the strict operand audit')
    if options.regime_screen_plan or options.operand_pilot or options.attention_replay or options.attention_budget_diagnostic or case.pilot_steps is not None:
        from context_budget_protocol import validate_replay_mode
        try:
            validate_replay_mode(case, options.timing_mode, options.warmup_steps, options.attention_budget_diagnostic, options.attention_replay,
                                 operand_pilot=options.operand_pilot, screen_plan=options.regime_screen_plan)
        except ValueError as error:
            parser.error(str(error))
    if options.rank not in range(case.world):
        parser.error("Rank outside the registered case")
    if options.timing_mode and options.warmup_steps is None:
        from target_dense_timing_matrix import expected_counts
        options.warmup_steps = expected_counts(0, 'off')['warmup_steps']
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    options.output_directory.resolve().relative_to(Path(os.environ["TMPDIR"]) if options.regime_screen_plan else Path("/mnt/codesign-exp/ycfeng"))
    if not memory_pilot:
        return run_replay(options, case, native, memory_pilot)

    # Setup (including required reads) can fail before the training publisher exists.
    options.output_directory.mkdir(parents=True, exist_ok=False)
    try:
        return run_replay(options, case, native, memory_pilot)
    except Exception as error:
        if not (options.output_directory / 'business.json').exists():
            failed = dict(**header(case), case=case.name, pilot_steps=case.steps, rank=options.rank,
                          passed=False, execution_completed=False, error_type=type(error).__name__, error=str(error))
            publish_replay_report(failed, options.output_directory, (), None, case,
                                  costs=None, capture=None, memory_pilot=memory_pilot)
        raise


def run_replay(options, case, native, memory_pilot):
    from target_timing_cases import training_arguments
    measure_memory = options.fit_memory or memory_pilot is not None
    if measure_memory:
        from fit_screen_memory import observe_step
    screen_path = getattr(options, 'regime_screen_plan', None)
    business_path = native / "business.json"
    if case.context_operands:
        from context_operands import need
        for path in (options.qualification_report, business_path):
            need(path.is_file(), options.rank, 'manifest binding', f'missing {path}')
    from replay_costs import ReplayCosts
    costs = (ReplayCosts(options.rank, options.timing_mode, options.warmup_steps, _ENTRY_NS, case=case,
                         diagnose=memory_pilot.diagnose if memory_pilot else None)
             if case.context_operands and not (options.attention_replay or options.attention_budget_diagnostic or screen_path) else None)
    if getattr(options, 'operand_pilot', False):
        from operand_pilot_costs import PilotCosts
        costs = PilotCosts(options.rank, options.timing_mode, options.warmup_steps, _ENTRY_NS, case=case)
    read = costs.read if costs is not None else Path.read_bytes
    with costs.bracket(costs.sources) if costs is not None else nullcontext():
        def bound_json(path):
            raw = read(path)
            return json.loads(raw), hashlib.sha256(raw).hexdigest()

        if getattr(options, 'operand_pilot', False):
            bound_json = costs.bound_json
        qualified, qualification_sha = bound_json(options.qualification_report)
        business, business_sha = bound_json(business_path)
        if screen_path:
            from regime_acquisition import declaration, ref, recorded_case, load
            screen_plan = declaration(ref(screen_path),case)
            case = recorded_case(case,business)
        if case.dense_te:
            from probe_target_model_constructors import checked_attention, check_qualified_attention, check_recorded_attention
            checked_attention(case)
            if qualified.get('case') != case.name or business.get('case') != case.name:
                raise ValueError('Native operands belong to another registered case')
        if case.pilot_steps is not None:
            from target_timing_cases import check_operand_identity
            check_operand_identity(case, qualified, business)
        if case.context_operands:
            from context_operands import admit
            admit(case, business, qualified, business_sha, options.rank)
        if case.context_operands or case.pilot_steps is not None:
            from context_operands import require_owner_release, require_release
            owner_file = case.evidence()['qualification_submission']
            owner = (load(screen_plan['qualification_release']) if screen_path else
                     json.loads(read(owner_file)) if owner_file.is_file() else {})
            if case.context_operands:
                require_owner_release(case, owner, options.rank, native_business_sha=business_sha)
            else:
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
        if (business.get("case") != case.name or qualified.get("case") != case.name
                or native != case.native_directory()):
            raise ValueError("Native operands belong to another registered case")
        if (len(business.get("ranks", [])) != case.world
                or any(len(item.get("steps", [])) != case.steps for item in business["ranks"])):
            raise ValueError("Native operand capture does not cover every rank and step")
        if case.dense_te:
            check_qualified_attention(case, business, qualified, read=read)
            check_recorded_attention(case, reference)
            if reference.get('case') != case.name or ('attention_settings' in qualified and
                    qualified['attention_settings'][options.rank] != reference.get('attention_setting')):
                raise ValueError('Foreign native rank attention readback')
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
    else:
        command = business["command"]
    training_args = training_arguments(case, business)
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
    if not memory_pilot:
        options.output_directory.mkdir(parents=True, exist_ok=False)
    audit = None
    capture = None
    if options.timing_mode is None:
        audit = replay_audit(entry, options.output_directory / "audit", reference, native,
                             case, business, qualified if case.overlap_grad_reduce or case.pp > 2 else None, costs, memory_pilot)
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
    cp = None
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
        with costs.bracket(costs.sources) if costs is not None else nullcontext():
            cp = runtime.replay(case, native / "samples/audit/context", business, qualified,
                business_sha, options.rank, reference, timed=capture is not None, diagnostic_capture=capture if options.attention_budget_diagnostic else None,
                attention_capture=capture if options.attention_replay else None, attention=options.attention_replay,
                operand_capture=capture if getattr(options, 'operand_pilot', False) else None,
                screen_plan=screen_path, screen_capture=capture if screen_path else None,
                io_range=replay_range, submitted=[Path(__file__).resolve()])
        cp.memory_pilot = memory_pilot
        observation = cp.installed(audit=audit, capture=capture)
    entry.train_valid_test_datasets_provider.is_distributed = True
    report = {"execution_completed": False, "case": case.name, "rank": options.rank, "python": sys.version,
              "torch": torch.__version__, "native_nan_check": native_nan_check,
              "fake_admission_nan_check": fake_nan_check, "restored_nan_check": args.check_for_nan_in_loss_and_grad,
              "scope": "Native target fake-group training with strict original operands and recorded state boundaries; no timing acceptance."}
    if case.configuration is not None:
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
    if getattr(options, 'operand_pilot', False):
        report.update(operand_pilot=True, formal_eligible=False, **case.recording_identity)
    if memory_pilot:
        from memory_pilot import header
        report.update(**header(case), scope="Default-kernel strict replay memory only; no matched-work or timing claim.")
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
        if case.name != 'dense_te_cp2':
            layouts = {(r['layout']['backend'], r['layout']['format']) for s in reference['steps'] for r in s['context_exchanges']}
            if len(layouts) != 1:
                raise ValueError('Mixed diagnostic backend/layout')
            backend, fmt = layouts.pop()
            report['budget_diagnostic']['layout'] = dict(backend=backend, format=fmt)

        @contextmanager
        def diagnostic(operand_observer):
            with operand_observer, installed(case, cp, capture, run):
                yield
        observation = diagnostic(observation)
    accounting = costs.bracket(costs.installed, cp, audit) if costs is not None else nullcontext()
    try:
        if capture is None:
            from probe_target_model_constructors import observe_model_attention
            stage = observe_model_attention(case, report) if measure_memory and case.attention_deterministic else nullcontext()
            with audit.installed(), stage, replay_pipeline_inputs(native / "samples/audit/pipeline", reference, memory_pilot=memory_pilot, case=case) as received, setup_flags, observation, accounting, \
                    (observe_step(case, options.rank, args, model_cfg.transformer, report, options.output_directory,
                                  errors=memory_pilot.observer['errors'] if memory_pilot else None)
                     if measure_memory else nullcontext()):
                entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                               entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
            candidate_path = options.output_directory / "audit" / f"rank{options.rank}.json"
            with costs.bracket(costs.phase, 'strict.audit.compare') if costs is not None else nullcontext():
                candidate = json.loads(candidate_path.read_text())
                if memory_pilot:
                    verdict = memory_pilot.finish(reference, candidate, case, report['fit_memory'])
                else:
                    verdict = compare_work(reference, candidate, case)
                    if case.attention_deterministic:
                        report['attention_setting'] = candidate['attention_setting']
                if costs is not None:
                    costs.observe(lambda: costs.bytes['strict.audit.compare'].update(file_extent=candidate_path.stat().st_size))
            if case.context_operands:
                from context_operands import seal
                report['context_manifest_sha256'] = seal(cp.manifest)
                if case.pilot_steps is not None and not memory_pilot:
                    report['context_local_sends_sha256'] = [seal(s['context_local_sends']) for s in candidate['steps']]
            report["memory_comparison" if memory_pilot else "comparison"] = verdict
            report.update(pipeline_receives=len(received),
                          recorded_state_steps=len(audit.report["steps"]))
            if not memory_pilot and not verdict["exact"]:
                raise ValueError("Target fake work or recorded state differs from native")
        else:
            report.update(timing_mode=options.timing_mode, warmup_steps=options.warmup_steps,
                scope="Target Dense coarse timing with strict native input replay; accuracy comparison is separate.")
            from probe_target_model_constructors import observe_model_attention
            stage = observe_model_attention(case, report if case.attention_deterministic else {}) if case.dense_te else nullcontext()
            clean = nullcontext()
            if getattr(options,'regime_screen_plan',None):
                from regime_acquisition import installed
                clean = installed(options.regime_screen_plan,case,options.rank,capture,torch,report,
                                  replay=(qualification_sha,business_sha,audit_sha))
            pipeline_range = reduction_range = replay_range
            if screen_path:
                from regime_acquisition import general_ranges
                pipeline_range = general_ranges(capture, options.rank, 'pipeline', torch.cuda.nvtx)
                reduction_range = general_ranges(capture, options.rank, 'reduction', torch.cuda.nvtx)
            with stage, capture.installed(entry), replay_dense_steps(native, reference, reduction_range,
                    qualification=qualified if case.overlap_grad_reduce else None,
                    scalar_schedule=qualified["scalar_schedule"] if case.pp > 2 and not case.overlap_grad_reduce else None,
                    case=case, native_business=business, costs=costs) as reductions, \
                    replay_pipeline_inputs(native / "samples/audit/pipeline", reference, pipeline_range) as received, setup_flags, observation, accounting, clean:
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
        if cp is not None and costs is not None and capture is not None:
            from context_operands import seal
            report.update(context_manifest_sha256=seal(cp.manifest), context_steps=cp.completed_steps)
        report.update(execution_completed=True, passed=not (memory_pilot and report["fit_memory"]["errors"]))
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        publish_replay_report(report, options.output_directory, (Path(__file__), audit_path, options.qualification_report),
                              reference, case, costs=costs, capture=capture, memory_pilot=memory_pilot)
    if memory_pilot:
        print("TARGET_MEMORY_PILOT_COMPLETED", options.rank, flush=True)
    elif capture is None:
        print("TARGET_DENSE_STRICT_FAKE_PASS", options.rank, len(audit.report["steps"]), flush=True)
    else:
        print("TARGET_DENSE_TIMING_CAPTURED", options.rank, options.timing_mode, len(capture.samples), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
