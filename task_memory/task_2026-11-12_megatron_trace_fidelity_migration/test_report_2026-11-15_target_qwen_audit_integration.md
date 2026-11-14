# Target Qwen Native Audit Integration Prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Final registry owns both case fields and audit selection; refreshed Qwen CPU check passes, unchanged Dense evidence reused and toy files cleaned. |
| 2026-11-15 | Integrated explicit Qwen admission and existing MoE snapshot format; CPU native orchestration/snapshot and Dense regression pass. |

## Result and purpose

PASS for the CPU integration prerequisite. `NativeWorkAudit` retains its original Dense TP1/EP1 guard through `validate_configuration` and an empty per-step observer context. `NativeQwenWorkAudit` validates the two selected BF16/32experts/topk4/TP1or2/EP2/PP2/CP1/nonoverlap/nondistributed-optimizer cases through one configuration table, observes unchanged native layer/router/experts modules and publishes the existing `native_moe_snapshot` format. The existing native capture entry selects Dense or Qwen through the audit registry; unsupported expert counts refuse. The observer context closes after all step backwards, preserving delayed gradient records.

## Commands and environment

```bash
bash /data/ycfeng/tmp/megatron-target-qwen-audit-runtime-1115hy.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_work_audit_cpu_1115hy.json
bash /data/ycfeng/tmp/megatron-target-dense-audit-regression-runtime-1115hy.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-target-dense-audit-regression-1115hy
```

CPU host, Python3.12.13/Torch2.11.0+cu130/target core_v0.20.0/685fb8b. Owners96261/54838 both exit0 and are consumed. Raw logs: `/data/ycfeng/tmp/megatron-target-qwen-audit-cpu-1115hy.log`, `/data/ycfeng/tmp/megatron-target-dense-audit-regression-1115hy.log`. Their CPU runtime wrappers use the already qualified locally mounted environment.

Expected: unchanged Dense F/B/initialization/native root optimizer/Gloo completion/restoration, explicit separate Dense/Qwen admission, exact MoE boundary snapshots and gradients, existing snapshot publication and native error propagation/hook removal.

Actual: four integrated snapshots over two layers/two microbatches preserve input/score/map/dispatch/expert/output values and all five gradient fields, publication rank/step/layer/microbatch identities and complete backward counts. Both selected TP/EP pairs pass; Dense rejects Qwen, changed topk refuses, native expert exception propagates with hooks removed. Dense Gloo2 at two pipeline-stage fixtures passes8steps/8original reduction sends and32pipeline operands, initialized model/nativeChainedOptimizer/scaler/scheduler/RNG/restoration. Independent source/report checks: `target_qwen_audit_integration_verified_1115hy.json`; all2025 live original Dense/CPU qualifier hashes remain unchanged. No GPU job was submitted for these checks.

## Limits

MoE forward/route/top-k are native; CPU parameter arithmetic, dispatcher phases and singleton metadata are declared fixtures. Dense training orchestration/optimizer facade/CUDA RNG substitution are also CPU fixtures, while native F/B/ChainedOptimizer/Gloo execute. These checks do not establish actual CUDA dispatcher/TEGroupedMLP/auxiliary-loss training/remote operands, complete target Qwen state or formal timing. Numerical compute/simulated-step errors are unavailable. Complete CPU input qualifier and actual target Dense fake remain pending; target Qwen eight-GPU audit remains to run under the total8H800 ceiling. No guard is bypassed, no model parameter or coarse operation changes.


## Final registry and cleanup

The final `QWEN_AUDIT_CONFIGS` entry owns selected topology/field checks and derives the native audit selection. A later supported case adds one configuration entry after qualification; call sites need no new classification. Final Qwen CPU run uses the same1115hy runtime wrapper with output `target_qwen_work_audit_cpu_1115ib.json`; owner20709 exits0 and is consumed. Four exact snapshots/admission/error-lifetime checks pass. NativeWorkAudit source is unchanged since the eight-step Dense native/Gloo regression, so that evidence is reused. Final source/report verification is `target_qwen_audit_integration_verified_1115ib.json`; original green source is retained in `/data/ycfeng/tmp/megatron-target-qwen-work-audit-first-green-1115hy.py` and its probe counterpart. No newly qualified model family or dimensions.

Completed CPU toy artifacts are removed after retaining four byte-identical actual reports in the task directory:58files/592938bytes, `target_qwen_audit_cleanup_1115ia.json`. Remaining2025 source hashes stay exact. Success logs and required original inputs/runtime/source are retained. The existing strictfake preflight is refreshed only after the affected audit regression passes; its preceding version is retained.
