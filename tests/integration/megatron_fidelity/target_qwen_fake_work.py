"""Audit or time target Qwen fake work with qualified original native operands."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from target_timing_cases import CASES, get_case


class OperandReplay:
    """Check the original local send before reconstructing its native reduction."""

    def __init__(self, directory, rank, step, *, case, native, qualification, business):
        from dense_reduction_replay import DenseReductionReplay
        bucket_layout = case.bucket_layout(rank, business) if case.overlap_grad_reduce else None
        self.replay = DenseReductionReplay(native / "samples/audit/reductions", rank, step,
            ring_schedule=qualification.get("ring_schedule"), scalar_schedule=qualification["scalar_schedule"],
            bucket_layout=bucket_layout)
        self.records = []
        self.ddp_bucket_by_tensor = None

    def all_reduce(self, tensor, op, members, original):
        import torch
        from audit_old_dense_work import tensor_identity

        if torch.distributed.get_backend() != "fake":
            raise ValueError("Target Qwen strict fake requires the native fake transport backend")
        bucket = (self.ddp_bucket_by_tensor or {}).get(id(tensor))
        local = tensor.detach().clone()
        ordinal = self.replay.ordinal
        # Parallel replay also observes native TP reductions. Delegate with
        # the original send intact before independently checking this record.
        result = original()
        self.replay.all_reduce(local, op, members, bucket_metadata=bucket)
        with torch.no_grad():
            tensor.copy_(local)
        self.records.append(dict(self.replay.records[ordinal], output_identity=tensor_identity(tensor)))
        return result

    def finish(self):
        self.replay.finish()
        return self.replay._report_path(self.replay.rank)


def replay_audit(entry, directory, reference, native, qualification, case, business):
    """Reuse target work hooks and compare actual MoE gradients without tensor dumps."""
    import torch
    import target_work_audit as audit_module
    from megatron.core.utils import unwrap_model
    from audit_old_dense_work import tensor_identity
    from compare_dense_work_audits import identity
    from target_dense_replay import restore_initial_state, restore_rng_state
    from target_moe_work_audit import observe_target_moe_work
    from target_qwen_work_audit import NativeQwenWorkAudit

    class WorkAudit(NativeQwenWorkAudit):
        def __init__(self, entry, directory):
            super().__init__(entry, directory, overlap_case=case if case.overlap_grad_reduce else None)
            self.moe_checks = []

        def initialize(self, optimizer, scheduler):
            rng = restore_initial_state(self.model, optimizer, scheduler, reference["initial_state"]["path"], reference)
            restore_rng_state(rng)
            shared = [{"pre_process": chunk.pre_process, "post_process": chunk.post_process,
                       **tensor_identity(chunk.shared_embedding_or_output_weight())}
                      for chunk in unwrap_model(self.model) if chunk.share_embeddings_and_output_weights]
            self.report.update(scope="Target Qwen strict fake work/state with original peer sends; no timing acceptance.",
                logical_rank=self.rank, physical_rank=0, parameter_shapes=self.weights(),
                optimizer_initial_state=audit_module.state_identities(optimizer.state_dict()),
                scheduler_initial_state=scheduler.state_dict(), shared_weights=shared,
                initial_rng_state=audit_module.state_identities(self.rng_state()),
                gradient_scaling_factors=[bucket.gradient_scaling_factor for chunk in self.model
                    for buffer in chunk.buffers + chunk.expert_parallel_buffers for bucket in buffer.buckets])
            if identity(self.report["initial_rng_state"]) != identity(reference["initial_rng_state"]):
                raise ValueError("Restored fake Qwen initial RNG differs from native")

        def save_tensor(self, name, tensor):
            return

        @contextmanager
        def observe_work(self):
            snapshots = []
            with observe_target_moe_work(unwrap_model(self.model), lambda: self.current, snapshots):
                yield
            path = Path(reference["steps"][self.ordinal]["native_moe_snapshot"]["path"])
            expected = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
            if len(snapshots) != len(expected["records"]):
                raise ValueError("Fake Qwen MoE boundary count differs from native")
            checks = []
            for actual, native_record in zip(snapshots, expected["records"], strict=True):
                if (actual["layer"], actual["microbatch"]) != (native_record["layer"], native_record["microbatch"]):
                    raise ValueError("Fake Qwen MoE layer/microbatch order differs from native")
                fields = ("input", "routing_scores", "routing_indices", "tokens_per_expert", "dispatched_input",
                          "expert_output", "output", "input_gradient", "dispatched_input_gradient",
                          "expert_output_gradient", "output_gradient", "routing_scores_gradient")
                equal = {field: (field in actual) == (field in native_record) and
                    (field not in actual or identity(tensor_identity(actual[field])) == identity(tensor_identity(native_record[field])))
                    for field in fields}
                checks.append({"layer": actual["layer"], "microbatch": actual["microbatch"], "fields_equal": equal})
            self.moe_checks.append({"step": self.ordinal, "records": checks,
                "exact": bool(checks) and all(all(item["fields_equal"].values()) for item in checks)})
            if not self.moe_checks[-1]["exact"]:
                raise ValueError("Fake Qwen actual MoE input, routing, expert output or gradient differs from native")

        @contextmanager
        def installed(self):
            with patch.object(audit_module, "DenseReductionCapture", partial(OperandReplay,
                    case=case, native=native, qualification=qualification, business=business)), super().installed():
                yield self

    return WorkAudit(entry, directory)


@contextmanager
def load_local_mock_batches(entry):
    """Build and read the TP source's deterministic batch on each isolated rank."""
    original_predicate = entry.is_dataset_built_on_rank
    original_batch = entry.get_batch

    @wraps(original_predicate)
    def is_dataset_built_on_rank(*args, **kwargs):
        with patch.object(entry.mpu, "get_tensor_model_parallel_rank", return_value=0):
            return original_predicate(*args, **kwargs)

    @wraps(original_batch)
    def get_batch(*args, **kwargs):
        with patch.object(entry.mpu, "get_tensor_model_parallel_rank", return_value=0):
            return original_batch(*args, **kwargs)

    with patch.object(entry, "is_dataset_built_on_rank", is_dataset_built_on_rank), \
            patch.object(entry, "get_batch", get_batch):
        yield


@contextmanager
def capture_qwen_reduce_scatter(capture):
    """Record torch.distributed.reduce_scatter without modifying frozen profiler sources."""
    if capture is None or not (capture.cmd_args.do_trace or capture.cmd_args.trace_kernel_ground_truth_phase):
        yield
        return
    import torch
    from torch.distributed import distributed_c10d
    from megatron.core import parallel_state

    original = torch.distributed.reduce_scatter

    def transport(input_, group_kind, group_ranks, async_op, reduce_op, source_rank,
                  input_split_sizes, output_split_sizes, execute):
        return execute()

    transport.__name__ = "reduce_scatter"
    recorded = capture.cmd_type.get_trace_decorator(
        attrs={"input_": ["shape", "dtype"]},
        comm_func="reducescatter",
        dynamic_attrs={
            "group": "group_kind",
            "group_ranks": "group_ranks",
            "async_op": "async_op",
            "reduce_op": "reduce_op",
            "source_rank": "source_rank",
            "input_split_sizes": "input_split_sizes",
            "output_split_sizes": "output_split_sizes",
        },
    )(transport)
    cached_group_ranks = {}

    @wraps(original)
    def communicate(output, input_list, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        current = capture.cmd_type.get_current_cmd()
        if current is None or current.name_cmd not in ("get_batch", "forward_step", "backward_step", "loss_func"):
            return original(output, input_list, op=op, group=group, async_op=async_op)
        if not cached_group_ranks:
            for candidate, kind in (
                (parallel_state.get_tensor_model_parallel_group(), "tp"),
                (parallel_state.get_expert_model_parallel_group(), "exp"),
                (parallel_state.get_expert_tensor_parallel_group(), "tp"),
                (parallel_state.get_expert_tensor_and_model_parallel_group(), "exp"),
            ):
                if candidate is not None and id(candidate) not in cached_group_ranks:
                    cached_group_ranks[id(candidate)] = (kind, torch.distributed.get_process_group_ranks(candidate))
        info = cached_group_ranks.get(id(group))
        if info is None:
            return original(output, input_list, op=op, group=group, async_op=async_op)
        group_kind, group_ranks = info
        total_shape = [sum(tensor.size(0) for tensor in input_list), *input_list[0].shape[1:]]
        summary_input = SimpleNamespace(shape=total_shape, dtype=input_list[0].dtype)
        return recorded(
            summary_input,
            group_kind,
            group_ranks,
            async_op,
            op,
            None,
            [tensor.size(0) for tensor in input_list],
            None,
            lambda: original(output, input_list, op=op, group=group, async_op=async_op),
        )

    with ExitStack() as patches:
        patches.enter_context(patch.object(torch.distributed, "reduce_scatter", communicate))
        patches.enter_context(patch.object(distributed_c10d, "reduce_scatter", communicate))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--qualification-report", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--case", choices=tuple(name for name, case in CASES.items() if case.family == "qwen"), required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--timing-mode", choices=("off", "on", "nvtx", "on_nvtx"))
    parser.add_argument("--warmup-steps", type=int, default=5)
    options = parser.parse_args()
    case = get_case(options.case)
    if options.rank not in range(case.world):
        parser.error("Rank outside registered Qwen case")
    native = options.native_directory.resolve()
    native.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    if case.overlap_grad_reduce and native != case.native_directory():
        raise ValueError("Qwen overlap replay requires the registered native directory")
    output = options.output_directory.resolve()
    output.relative_to(Path("/mnt/codesign-exp/ycfeng"))
    qualified = json.loads(options.qualification_report.read_text())
    business_path = native / "business.json"
    business = json.loads(business_path.read_text())
    if not (qualified["passed"] and qualified["execution_completed"] and qualified["case"] == options.case
            and qualified["native_directory"] == str(native) and business["execution_completed"]
            and qualified["native_business_sha256"] == hashlib.sha256(business_path.read_bytes()).hexdigest()):
        raise ValueError("Complete source-bound target Qwen operand qualification is required")
    for name, expected in qualified["source_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("Qualified target Qwen reconstruction source changed: " + name)
    row = next(row for row in business["commands"] if row["case"] == options.case)
    case_directory = case.native_directory() if case.overlap_grad_reduce else Path(row["directory"])
    if case.overlap_grad_reduce and Path(row["directory"]).resolve() != case_directory:
        raise ValueError("Native Qwen command directory differs from the registered overlap directory")
    native_audit = next(row for row in row["ranks"] if row["rank"] == options.rank)
    audit_path = Path(native_audit["report"])
    if hashlib.sha256(audit_path.read_bytes()).hexdigest() != native_audit["report_sha256"]:
        raise ValueError("Native Qwen rank audit changed after publication")
    reference = json.loads(audit_path.read_text())
    initial = next(row for row in qualified["initial_states"] if row["rank"] == options.rank)
    stat = Path(initial["path"]).stat()
    if (stat.st_size, stat.st_mtime_ns) != (initial["bytes"], initial["mtime_ns"]):
        raise ValueError("Native Qwen initialization changed after CPU qualification")
    config_path = Path(business["configuration_report"])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != business["configuration_report_sha256"]:
        raise ValueError("Native Qwen configuration changed after publication")
    configuration = json.loads(config_path.read_text())
    arguments = next(row["arguments"] for row in configuration["cases"] if row["case"] == options.case)
    target = options.target_source.resolve()
    if target != Path(row["command"][row["command"].index("--target-source") + 1]).resolve():
        raise ValueError("Fake Qwen target source differs from the native capture source")
    sys.path.insert(0, str(target))
    import torch
    import pretrain_gpt as entry
    from megatron.core.enums import ModelType
    from megatron.training.global_vars import initialize_runtime_services, set_run_config, unset_global_variables
    from megatron.training.argument_utils import gpt_config_from_args, pretrain_cfg_container_from_args, resolve_tokenizer_vocab_size
    from target_dense_fake_work import compare_work
    from target_dense_replay import replay_pipeline_inputs
    from target_qwen_parallel_replay import replay_qwen_timed_steps, replay_target_parallel_inputs
    from compare_dense_work_audits import identity
    if not Path(entry.__file__).resolve().is_relative_to(target) or torch.cuda.device_count() != 1:
        raise ValueError("Strict Qwen fake requires the pinned entry and one visible physical GPU")
    os.environ.update(RANK=str(options.rank), WORLD_SIZE=str(row["world_size"]), LOCAL_RANK="0")
    sys.argv = [str(target / "pretrain_gpt.py"), *arguments]
    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
    native_nan_check = args.check_for_nan_in_loss_and_grad
    unset_global_variables()
    # Only train steps have native operands for strict replay.
    sys.argv.extend(("--fake-process-group", "--eval-iters", "0"))
    args = entry.parse_and_validate_args(args_defaults={"tokenizer_type": "NullTokenizer"})
    if not args.mock_data or args.sft or args.use_varlen_dataset or args.fim_data or args.context_parallel_size != 1:
        raise ValueError("Strict Qwen replay requires the prepared unpacked mock GPT dataset")
    fake_nan_check = args.check_for_nan_in_loss_and_grad
    args.check_for_nan_in_loss_and_grad = native_nan_check
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_cfg = pretrain_cfg_container_from_args(args, model_cfg)
    set_run_config(full_cfg)
    initialize_runtime_services(args, training=True)
    resolve_tokenizer_vocab_size(full_cfg, args.padded_vocab_size)
    full_cfg.validate()
    if args.train_iters != len(reference["steps"]):
        raise ValueError("Fake Qwen and native step windows differ")
    output.mkdir(parents=True, exist_ok=False)
    ready = output / "parallel_ready.json"
    ready.write_text(json.dumps(qualified["parallel"], indent=2))
    audit = None
    capture = None
    if options.timing_mode is None:
        audit = replay_audit(entry, output / "audit", reference, case_directory, qualified, case, business)
    else:
        from capture_target_native import load_module
        root = Path(__file__).resolve().parents[3]
        cmd = load_module("target_qwen_timing_cmd", root / "megatron/profiler/cmd.py").CMD
        capture_type = load_module("target_qwen_timing_capture", root / "megatron/profiler/core020_capture.py").CoarseCapture
        if not 0 <= options.warmup_steps < len(reference["steps"]):
            raise ValueError("Timing warmup must leave at least one measured native step")
        capture = capture_type(cmd, options.warmup_steps, options.timing_mode)
        capture.cmd_args.fake_current_rank_id = options.rank
        capture.cmd_args.is_scaling_mode = True
        replay_range = lambda: cmd.replay_io_range(capture.cmd_args)
    entry.train_valid_test_datasets_provider.is_distributed = True
    report = {"execution_completed": False, "passed": False, "case": options.case, "rank": options.rank,
        "python": sys.version, "torch": torch.__version__, "native_nan_check": native_nan_check,
        "eval_iters": args.eval_iters, "fake_admission_nan_check": fake_nan_check, "restored_nan_check": args.check_for_nan_in_loss_and_grad,
        "scope": "Native fake transport with strict original inputs, MoE gradients and state; no timing acceptance."}
    try:
        if capture is None:
            with load_local_mock_batches(entry), \
                    replay_target_parallel_inputs(case_directory / "parallel", ready, business["deterministic_backward"]) as parallel, \
                    audit.installed(), replay_pipeline_inputs(case_directory / "samples/audit/pipeline", reference) as pipeline:
                entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                    entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
            candidate_path = output / "audit" / f"rank{options.rank}.json"
            candidate = json.loads(candidate_path.read_text())
            verdict = compare_work(reference, candidate, case)
            moe = [identity(expected["moe"]) == identity(actual["moe"])
                   for expected, actual in zip(reference["steps"], candidate["steps"], strict=True)]
            report.update(comparison=verdict, moe_forward_fields_equal=moe, moe_operand_checks=audit.moe_checks,
                    pipeline_receives=len(pipeline), parallel_replay=parallel, recorded_state_steps=len(audit.report["steps"]))
            if not verdict["exact"] or not all(moe) or len(audit.moe_checks) != len(reference["steps"]):
                raise ValueError("Target fake Qwen work or recorded state differs from native")
        else:
            report.update(timing_mode=options.timing_mode, warmup_steps=options.warmup_steps,
                scope="Target Qwen coarse timing with strict original input replay; formal accuracy is separate.")
            # Install capture outer to timed replay so pre-loading and verification
            # stay outside wall_ms/NVTX scopes while capture still wraps collectives.
            with load_local_mock_batches(entry), \
                    capture.installed(entry), \
                    replay_target_parallel_inputs(case_directory / "parallel", ready,
                        business["deterministic_backward"], replay_range) as parallel, \
                    capture_qwen_reduce_scatter(capture), \
                    replay_qwen_timed_steps(case_directory, reference, replay_range, qualified,
                        case=case, native_business=business) as reductions, \
                    replay_pipeline_inputs(case_directory / "samples/audit/pipeline", reference, replay_range) as pipeline:
                entry.pretrain(full_cfg, entry.train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
                    entry.forward_step, get_embedding_ranks=entry.get_embedding_ranks)
            for sample, expected in zip(capture.samples, reference["steps"], strict=True):
                if any(sample[name] != expected[name] for name in
                       ("iteration", "forward_count", "backward_count", "optimizer_count")):
                    raise ValueError("Fake Qwen timing work counts or iteration differ from native")
            report.update(pipeline_receives=len(pipeline), parallel_replay=parallel,
                          reductions=reductions, recorded_steps=len(capture.samples),
                          timing_deterministic_backward=business["deterministic_backward"], training_arguments=arguments,
                          routing_steps=[{"ordinal": ordinal, "native_rank_audit": str(audit_path),
                              "native_moe_snapshot": reference["steps"][ordinal]["native_moe_snapshot"],
                              "parallel_checks": parallel[ordinal]["checks"]}
                              for ordinal in range(options.warmup_steps, len(capture.samples))])
        report.update(execution_completed=True, passed=True)
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        if audit is not None:
            report["moe_operand_checks"] = audit.moe_checks
        raise
    finally:
        if capture is not None:
            report["samples"] = capture.samples
            with (output / f"rank{options.rank}.txt").open("x") as stream:
                stream.write("\n".join(capture.traces.get(options.rank, [])) + "\n")
        report["source_sha256"] = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), audit_path, options.qualification_report, ready)}
        with (output / "business.json").open("x") as stream:
            json.dump(report, stream, indent=2)
    if capture is None:
        print("TARGET_QWEN_STRICT_FAKE_PASS", options.case, options.rank, len(audit.report["steps"]), flush=True)
    else:
        print("TARGET_QWEN_TIMING_CAPTURED", options.case, options.rank, options.timing_mode, len(capture.samples), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
