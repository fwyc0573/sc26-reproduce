"""Run the pinned native GPT entry with the existing coarse trace representation."""

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank_sources(root, target, case):
    integration = root / 'tests/integration/megatron_fidelity'
    paths = [integration / 'capture_target_native.py', root / 'megatron/profiler/cmd.py',
             root / 'megatron/profiler/core020_capture.py', root / 'megatron/profiler/cp_primitives.py',
             root / 'megatron/profiler/core020_process_groups.py',
             target / 'pretrain_gpt.py', target / 'megatron/training/training.py',
             target / 'megatron/core/pipeline_parallel/schedules.py']
    if case is not None and case.dense_te and case.cp > 1:
        paths.extend((integration / case.configuration.parent.name / case.configuration.name,
                      integration / 'target_timing_cases.py', integration / 'probe_target_model_constructors.py'))
    return paths


def add_timing_options(parser, *, required):
    parser.add_argument("--warmup-steps", type=int, required=required)
    parser.add_argument("--timing-mode", choices=("off", "on", "nvtx", "on_nvtx"), required=required)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepare-cache-directory", type=Path)
    parser.add_argument("--device-capability", type=int, nargs=2)


def main(*, fit_window=None, timing_case=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    add_timing_options(parser, required=True)
    parser.add_argument("--audit-work", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--memory-marker")
    parser.add_argument("--recording-marker")
    parser.add_argument("--record-overlap-events", action="store_true")
    parser.add_argument("--late-peer-plan", type=Path)
    parser.add_argument('--regime-screen-plan', type=Path)
    options, training_args = parser.parse_known_args()
    if options.regime_screen_plan and (options.timing_mode!='nvtx' or not options.case or options.late_peer_plan
            or options.prepare_only or options.audit_work or options.record_overlap_events or fit_window or timing_case
            or options.recording_marker is not None or options.memory_marker is not None):
        parser.error('Clean screen requires its own named native NVTX capture')
    peer_plan = None
    if options.late_peer_plan is not None:
        from late_peer_plan import CALIBRATION_PURPOSE, verify_design
        peer_plan = json.loads(options.late_peer_plan.read_bytes())
        peer_case = verify_design(peer_plan, allow_calibration=peer_plan.get('purpose') == CALIBRATION_PURPOSE)
        if (options.case != peer_case.name or options.warmup_steps != peer_plan['warmup_steps']
                or options.timing_mode != "nvtx" or options.audit_work or options.prepare_only
                or options.record_overlap_events or training_args != peer_plan['arguments']):
            parser.error("Late peer plan needs its registered case, arguments and separate native NVTX window")
    if options.pilot_steps is not None and not (options.case and (options.audit_work or options.regime_screen_plan)):
        parser.error("Pilot window requires a named operand audit or a predeclared clean screen")
    if options.record_overlap_events and not any(
            argument == "--overlap-grad-reduce" for argument in training_args):
        parser.error("Overlap event observation requires --overlap-grad-reduce")
    if options.case and not (options.prepare_only or options.audit_work or options.timing_mode == "on" or peer_plan or options.regime_screen_plan):
        parser.error("A timing case is only valid for CPU preparation, operand audit or a structural trace")
    if options.audit_work and (options.prepare_only or options.timing_mode != "off"):
        parser.error("Work audit requires timing-mode off and actual native execution")
    if options.prepare_cache_directory and not options.prepare_only:
        parser.error("A scratch dataset cache is only valid for CPU preparation")
    if options.device_capability and not options.prepare_only:
        parser.error("Device capability fixtures are restricted to prepare-only qualification")
    target = options.target_source.resolve()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(target))
    case = None
    if options.case:
        from target_timing_cases import get_case, training_arguments
        case = get_case(options.case).operand_window(options.pilot_steps, memory_marker=options.memory_marker, recording_marker=options.recording_marker)
        if options.regime_screen_plan:
            from regime_acquisition import declaration, ref
            plan = declaration(ref(options.regime_screen_plan), case)
            if options.warmup_steps != plan['warmup_steps']:
                parser.error('Native warmup differs from clean acquisition plan')
        if not (options.prepare_only or options.audit_work or case.dense_te and case.cp > 1):
            parser.error("A named structural trace requires a dense context-parallel TE case")
        if case.configuration is None or (not peer_plan and training_args != training_arguments(case, None)):
            parser.error("Native operand training arguments differ from the registered case")
    if fit_window is not None:
        from fit_screen_memory import require_window, observe_step
        from target_timing_cases import training_arguments
        require_window(fit_window)
        if (case is not None or options.prepare_only or options.audit_work or peer_plan or options.record_overlap_events
                or options.timing_mode not in ('off', 'nvtx') or options.warmup_steps != fit_window.steps - 1
                or training_args != training_arguments(fit_window, None)):
            parser.error('Native fit child requires the registered ordinary pilot command')
        case = fit_window
    if timing_case is not None:
        from target_timing_cases import training_arguments
        if case is not None or not timing_case.dense_te or training_args != training_arguments(timing_case, None):
            parser.error('Native timing arguments differ from registered attention case')
        case = timing_case
    if case is not None and case.dense_te:
        from probe_target_model_constructors import checked_attention, observe_model_attention
        checked_attention(case)
    sys.argv = [str(target / "pretrain_gpt.py"), *training_args]
    import torch
    import pretrain_gpt as entry
    from megatron.core import parallel_state
    from megatron.core.enums import ModelType
    from megatron.training.global_vars import initialize_runtime_services, set_run_config, unset_global_variables
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    if not Path(entry.__file__).resolve().is_relative_to(target):
        raise ValueError("Training entry must come from the supplied pinned target source")
    with ExitStack() as stack:
        if options.device_capability:
            if torch.cuda.device_count() != 0:
                raise ValueError("Device capability fixtures require a CPU-only host")
            major, minor = options.device_capability

            def device_properties(device=None):
                return SimpleNamespace(major=major, minor=minor)

            stack.enter_context(patch.object(torch.cuda, "get_device_properties", device_properties))
            stack.enter_context(patch.object(
                torch.cuda, "get_device_capability", lambda device=None: (major, minor)))
        args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
        model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
        full_cfg = pretrain_cfg_container_from_args(args, model_cfg)
        set_run_config(full_cfg)
        initialize_runtime_services(args, training=True)
        resolve_tokenizer_vocab_size(full_cfg, args.padded_vocab_size)
        full_cfg.validate()
    options.output_directory.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Native coarse training capture; communication attribution and fake/real accuracy remain unqualified.",
        "python": sys.version, "torch": torch.__version__, "target_source": str(target),
        "arguments": training_args, "rank": args.rank, "timing_mode": options.timing_mode,
        "warmup_steps": options.warmup_steps, "execution_completed": False}
    identity_paths = rank_sources(root, target, case)
    if timing_case is not None and timing_case.attention_deterministic:
        report['case'] = timing_case.name
    if case is not None and case.pilot_steps is not None:
        report.update(case=case.name, pilot_steps=case.pilot_steps, **case.recording_identity)
    if case is not None and case.dense_te and fit_window is None and timing_case is None:
        from probe_target_model_constructors import resolved_control
        report["case"] = case.name
        report["resolved_configuration"] = resolved_control(args, model_cfg.transformer)
        if case.cp > 1:
            config = model_cfg.transformer
            report["context_attention"] = {"cp_comm_type": config.cp_comm_type,
                "num_query_groups": config.num_query_groups, "kv_channels": config.kv_channels}
    if options.prepare_only:
        import numpy as np
        from megatron.core.datasets import helpers_cpp
        from megatron.core.models.backends import LocalSpecProvider
        from megatron.core.num_microbatches_calculator import get_num_microbatches
        groups = load_module("target_logical_groups", root / "megatron/profiler/core020_process_groups.py")
        report["scope"] = "CPU arguments/config/runtime services, native dataset helper calls and prepared mock dataset contents. GPU training is unqualified."
        sizes = np.array([10, 10], dtype=np.int32)
        docs = np.array([0, 1], dtype=np.int32)
        expected = np.array([[0, 0], [0, 4], [0, 8], [1, 2], [1, 6]], dtype=np.int32)
        for suffix in ("int32", "int64"):
            actual = getattr(helpers_cpp, "build_sample_idx_" + suffix)(sizes, docs, 4, 1, 20, True, 1)
            assert np.array_equal(actual, expected), actual
        report["helper_calls_exact"] = 2
        if case is None or not case.dense_te:
            report["layer_norm"] = LocalSpecProvider().layer_norm().__name__
        report["microbatches"] = get_num_microbatches()
        if args.overlap_grad_reduce:
            report["overlap_configuration"] = {
                "world_size": args.world_size, "tp": args.tensor_model_parallel_size,
                "pp": args.pipeline_model_parallel_size, "ep": args.expert_model_parallel_size,
                "global_batch_size": args.global_batch_size,
                "overlap_grad_reduce": args.overlap_grad_reduce, "ddp_bucket_size": args.ddp_bucket_size}
        import torch.distributed as distributed
        with tempfile.TemporaryDirectory(prefix="target-dataset-", dir=os.environ["TMPDIR"]) as scratch:
            distributed.init_process_group("gloo", init_method=Path(scratch, "rendezvous").as_uri(), rank=0, world_size=1)
            try:
                with groups.logical_model_parallel(args.rank, args.world_size, args.tensor_model_parallel_size,
                        args.pipeline_model_parallel_size, args.expert_model_parallel_size,
                        get_embedding_ranks=entry.get_embedding_ranks, context_parallel_size=args.context_parallel_size), redirect_stdout(io.StringIO()), ExitStack() as dataset:
                    if options.prepare_cache_directory:
                        # The worker cache remains frozen in argv; CPU admission writes only scratch.
                        dataset.enter_context(patch.object(args, "data_cache_path", str(options.prepare_cache_directory)))
                        report["dataset_cache_override"] = str(options.prepare_cache_directory)
                    counts = [args.global_batch_size * args.train_iters, args.global_batch_size * args.eval_iters,
                              args.global_batch_size * args.eval_iters]
                    datasets = entry.train_valid_test_datasets_provider(counts)
                    report["datasets"] = []
                    interior = case and case.dense_te and all(
                        peer is not None for peer in case.pipeline_neighbors(args.rank))
                    if interior and entry.is_dataset_built_on_rank():
                        raise ValueError("Interior Dense stage unexpectedly owns a dataset")
                    for split, dataset, count in zip(("train", "valid", "test"), datasets, counts, strict=True):
                        if interior:
                            if dataset is not None:
                                raise ValueError(f"Unexpected {split} dataset on interior Dense stage")
                            report["datasets"].append({"split": split, "samples_checked": 0, "available_samples": 0})
                            continue
                        assert len(dataset) >= count
                        for index in range(count):
                            sample = dataset[index]
                            for key in ("tokens", "labels", "loss_mask", "position_ids"):
                                assert tuple(sample[key].shape) == (args.seq_length,), (split, index, key)
                            assert sample["tokens"].min() >= 0 and sample["tokens"].max() < args.padded_vocab_size
                            assert torch.isfinite(sample["loss_mask"]).all()
                        report["datasets"].append({"split": split, "samples_checked": count, "available_samples": len(dataset)})
            finally:
                distributed.destroy_process_group()
        identity_paths.append(Path(helpers_cpp.__file__))
        report["execution_completed"] = True
        unset_global_variables()
        destination = options.output_directory / "prepared.json"
        with destination.open("x") as stream:
            json.dump(report | {"source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in identity_paths}}, stream, indent=2)
        print("TARGET_NATIVE_CPU_READY", destination, flush=True)
        return 0
    output_root = Path(os.environ['TMPDIR']) if options.regime_screen_plan or peer_plan and peer_plan.get('rule') else Path('/mnt/codesign-exp/ycfeng')
    options.output_directory.resolve().relative_to(output_root.resolve())
    cmd_module = load_module("target_coarse_cmd", root / "megatron/profiler/cmd.py")
    capture_module = load_module("target_coarse_capture", root / "megatron/profiler/core020_capture.py")
    if options.audit_work:
        from target_qwen_work_audit import NATIVE_WORK_AUDITS
        if args.num_experts not in NATIVE_WORK_AUDITS:
            raise ValueError("Native work audit has no qualified model configuration for this expert count")
        audit_options = {"case": case} if case is not None else {}
        capture = NATIVE_WORK_AUDITS[args.num_experts](entry, options.output_directory / "audit", **audit_options)
        report["scope"] = "Native work/state and operand audit; not timing acceptance."
        identity_paths.extend(root / "tests/integration/megatron_fidelity" / name for name in
            ("target_work_audit.py", "target_qwen_work_audit.py", "target_moe_work_audit.py",
             "target_reduction_capture.py", "dense_reduction_replay.py", "audit_old_dense_work.py"))
        if case is not None:
            identity_paths.extend((Path(__file__).with_name("target_timing_cases.py"), case.configuration))
    else:
        capture = capture_module.CoarseCapture(cmd_module.CMD, options.warmup_steps, options.timing_mode)
        capture.record_overlap_events = options.record_overlap_events
    entry.train_valid_test_datasets_provider.is_distributed = True
    try:
        observation = capture.installed() if options.audit_work else capture.installed(entry)
        with ExitStack() as stack:
            stack.enter_context(observation)
            if case is not None and case.dense_te and not options.audit_work:
                evidence = {} if timing_case is not None and not case.attention_deterministic else report
                stack.enter_context(observe_model_attention(case, evidence))
            if options.audit_work and args.num_experts is None:
                from target_dataloader_flags import capture_dataloader_flags
                identity_paths.append(Path(__file__).with_name('target_dataloader_flags.py'))
                stack.enter_context(capture_dataloader_flags(args.rank, capture.report))
            if options.audit_work and case is not None and case.cp > 1:
                from context_operand_runtime import ContextOperands
                from context_operands import source_paths
                identity_paths.extend(source_paths(case, target, Path(torch.__file__).resolve().parents[1]))
                cp = ContextOperands(case, capture.directory / "context", "native")
                stack.enter_context(cp.installed(audit=capture))
            if options.audit_work and case and case.recording_marker is not None:
                from operand_pilot_costs import native_writes
                stack.enter_context(native_writes(capture.directory, capture.report.setdefault('operand_writes', {})))
            if options.regime_screen_plan:
                import regime_acquisition
                # Bind the files actually imported by this native process to the released target inventory.
                for name, expected in zip(regime_acquisition.TARGET_MODULES, regime_acquisition.target_files(target)):
                    if Path(importlib.import_module(name).__file__).resolve() != expected:
                        raise ValueError('Clean capture imported a foreign target module: ' + name)
                    identity_paths.append(expected)
                identity_paths.append(Path(regime_acquisition.__file__))
                stack.enter_context(regime_acquisition.installed(options.regime_screen_plan,case,args.rank,capture,torch,report))
            if peer_plan is not None:
                import late_peer_native
                report['late_peer'] = {}
                stack.enter_context(late_peer_native.installed(peer_plan, args.rank, capture, torch,
                                                              report['late_peer'], model_report=report))
            if fit_window is not None:
                stack.enter_context(observe_step(case, args.rank, args, model_cfg.transformer, report, options.output_directory))
            entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
        report["execution_completed"] = True
    finally:
        if options.audit_work:
            report["audit"] = str(options.output_directory / "audit" / f"rank{args.rank}.json")
        else:
            report["samples"] = capture.samples
        report["source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in identity_paths}
        if not options.audit_work:
            raw = ("\n".join(capture.traces.get(args.rank, [])) + "\n").encode()
            with (options.output_directory / f"rank{args.rank}.txt").open("xb") as stream:
                stream.write(raw)
            if case is not None and case.cp > 1 and timing_case is None:
                report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        with (options.output_directory / f"rank{args.rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        print("TARGET_NATIVE_CAPTURE", options.output_directory, args.rank, flush=True)
        shut_down_distributed()
    return 0


def shut_down_distributed():
    """Release the target's process groups while the interpreter is still running.

    Megatron's pretrain leaves its NCCL groups to the caller. Letting the
    interpreter exit with them alive makes ProcessGroupNCCL abort them during
    finalization, which hung the overlap operand capture after every report was
    written: the abort future timed out after 600 s and the watchdog aborted the
    process. destroy_model_parallel runs first because it releases the NCCL
    expert-parallel context that must go before the communicators.
    """
    import torch
    import torch.distributed as distributed
    from megatron.core import parallel_state

    if not distributed.is_initialized():
        return
    torch.cuda.synchronize()
    parallel_state.destroy_model_parallel()
    distributed.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
