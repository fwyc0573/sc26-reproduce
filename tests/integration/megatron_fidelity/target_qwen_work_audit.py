"""Retain target Qwen native work and MoE operands through validated module hooks."""

from contextlib import contextmanager

from megatron.core.utils import unwrap_model

from audit_old_dense_work import save_moe_snapshot
from target_moe_work_audit import observe_target_moe_work
from target_work_audit import NativeWorkAudit


QWEN_AUDIT_CONFIGS = {
    32: {
        "parallelism": ((1, 2), (2, 2)),
        "fields": {"moe_router_topk": 4, "bf16": True,
            "pipeline_model_parallel_size": 2, "context_parallel_size": 1,
            "use_distributed_optimizer": False},
    },
}

class NativeQwenWorkAudit(NativeWorkAudit):
    """Audit the two selected BF16 Qwen topologies without widening Dense admission."""

    def __init__(self, entry, directory, overlap_case=None):
        super().__init__(entry, directory, overlap_case=overlap_case)
        self.report["scope"] = "Native target Qwen work/state and original MoE operands; not timing acceptance."

    def validate_configuration(self, resolved):
        configuration = QWEN_AUDIT_CONFIGS.get(resolved.num_experts)
        if (configuration is None
                or (resolved.tensor_model_parallel_size, resolved.expert_model_parallel_size) not in configuration["parallelism"]
                or any(getattr(resolved, name) != value for name, value in configuration["fields"].items())
                or resolved.overlap_grad_reduce != self.allow_overlap
                or (resolved.overlap_grad_reduce and (resolved.ddp_bucket_size is None
                    or resolved.ddp_bucket_size <= 0))):
            raise ValueError("Native Qwen operand audit configuration differs from its qualified cases")
        if self.overlap_case is not None:
            case = self.overlap_case
            expected = (case.world, case.tp, case.pp, case.ep, case.global_batch,
                case.overlap_grad_reduce, case.bucket_size)
            actual = (resolved.world_size, resolved.tensor_model_parallel_size,
                resolved.pipeline_model_parallel_size, resolved.expert_model_parallel_size,
                resolved.global_batch_size, resolved.overlap_grad_reduce, resolved.ddp_bucket_size)
            if actual != expected:
                raise ValueError("Native Qwen audit arguments differ from the registered case")
        if self.allow_overlap:
            self.report.update(case=self.overlap_case.name, overlap_grad_reduce=True,
                ddp_bucket_size=resolved.ddp_bucket_size)

    @contextmanager
    def observe_work(self):
        snapshots = []
        with observe_target_moe_work(unwrap_model(self.model), lambda: self.current, snapshots):
            yield
        if not snapshots:
            raise ValueError("Native Qwen step contains no MoE operand snapshots")
        destination = self.directory / "moe" / f"rank{self.rank}" / f"step{self.ordinal}.pt"
        receipt = save_moe_snapshot(snapshots, destination, self.rank, self.ordinal)
        self.current["native_moe_snapshot"] = receipt
        if receipt["backward_record_count"] != receipt["record_count"]:
            raise ValueError("Native Qwen MoE snapshots have incomplete backward operands")


NATIVE_WORK_AUDITS = {None: NativeWorkAudit, **{experts: NativeQwenWorkAudit for experts in QWEN_AUDIT_CONFIGS}}
