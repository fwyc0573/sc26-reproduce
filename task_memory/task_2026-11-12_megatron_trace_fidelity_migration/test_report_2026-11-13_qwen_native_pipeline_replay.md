# Native Qwen Pipeline Replay Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified all1920 actual received pipeline tensors on H800 across16case/ranks. |
| 2026-11-13 | Verified CPU tensor staging, immutable-input checks and16actual fake replay commands. |

## Validated Inputs

CPU-only `exp-1113-175244-157518` completed onnode0174 with Python3.9.18/Torch2.1.2, worker18:01:16–18:02:22HKT/exit0/restart0; platform/replicaSucceeded, creator `i-fengyicheng`, current-localNFS/image and two frozen source hashes verified. Its owner ended normally. Exact command and terminal evidence: `qwen_pipeline_stage_submission_1113b.json`.

`prepare_qwen_pipeline_replay.py` loaded every actual retained native activation/output-gradient onCPU, checked tensor identity against its actual native audit, and copied only the selected per-case/per-rank `.pt` files to `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_pipeline_replay_prepared_1113b/`. All16case/ranks cover15steps x8microbatches =1920tensors. Expected tensor payload754974720bytes; actualserializedfiles757589760bytes, including2615040bytes of `.pt` containers. **PASS**,no MoE snapshots copied. CPU manifest and native-audit/file hashes: `qwen_pipeline_replay_ready_1113b.json`; cloud completion manifest `READY.json` is byte-identical.

At18:09:17HKT, bounded read-only personal SSH checked all1920files' names, sizes andmtimes against READY and all16case/rank/window identities. **PASS**. Exact command: `timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 55s python3 -' < /data/ycfeng/tmp/megatron-qwen-native-pipeline-stat-preflight-1113c.py > /data/ycfeng/tmp/megatron-qwen-native-pipeline-stat-preflight-1113c.json`. It uses the existing equivalent personal mount `/mnt/ws-jfs/ycfeng`; selected evidence `qwen_native_pipeline_preflight_1113c.json`. READY SHA256 `7a20ec515a4b899fdac94393e78a5b13d9c74c9435ef8cba0d9f4a8f40182679`. No full content scan is repeated inside aGPUallocation.

## Replay Integration and CPU Verification

Gain: replace the already observed fake pipeline operand differences with actual native received tensors, using the existing auditor `--native-replay-directory`, `.pt` naming and core loader. `run_old_qwen_fit.py` now accepts the validated READY manifest; `qwen_pipeline_replay.replay_directory` selects only its case/rank files and checks complete-step keys and change-since-validation metadata. `run_old_qwen_fake_work.py` passes that same manifest to each existing fit child. No production communication, simulator input format or timing coefficient changes.

Exact actual-command dry-run:

```bash
TMPDIR=/data/ycfeng/tmp python3 tests/integration/megatron_fidelity/run_old_qwen_fit.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_pipeline_work_1113c/rank0 --local-report /data/ycfeng/tmp/megatron-qwen-native-pipeline-fit-dry-1113c.json --ranks 0 1 2 3 4 5 6 7 --cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --audit-work --native-pipeline-ready task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_pipeline_replay_ready_1113b.json --dry-run > /data/ycfeng/tmp/megatron-qwen-native-pipeline-fit-dry-1113c.json
```

**PASS**,16case/rank commands each select exactly `<case>/rankN/` and8microbatches. Direct metadata resolution passes16/16; requested14stepwindow correctly raises `Native pipeline replay does not cover the selected complete-step window`. Python3.9AST and `git diff --check`: **PASS**. No source used by the completed audit was changed before its owner verified frozen hashes and ended.

GPU work replay qualification remains pending. Expected: native received pipeline input/output-gradient identity at every step/microbatch; computed outgoing tensors and remote TP/EP work/state differences remain explicit. This audit will not provide5%compute/10%step acceptance.

## Native Exit Diagnostic Prerequisite

The CPU image has no installedgdb. Its node0174 `core_pattern` routes to apport; this is thatCPUworker's observation and does not establish the futureGPU node's core policy. Native failed component remainsUNKNOWN. A debugger is being prepared separately on theCPUhost; no native exit is suppressed and no formal reference is relabelled.

## GPU Submission

Prepared exact launcher `/data/ycfeng/tmp/megatron-qwen-native-pipeline-launch-1113c.py`; actualSDK dry-run passes eightH800/64CPU/512GB/currentlocalNFS,16frozen source/helper/input hashes and explicitCPU READY. Existing audit/staging exactSucceeded containers were checkedterminated/exit0 before submission. Submitted `exp-1113-181146-417877` at18:11:46HKT on2026-11-13, source07b0f3e, launcher session20391/PID4006584 alive. Personal API on resumption confirms Running on node0080, with actual eight H800 devices in the work manifest. All16 source hashes remain unchanged; completed case/rank collection is still pending. Receipt `old_qwen_native_pipeline_submission_1113c.json`; raw futureaudits under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_pipeline_work_1113c/`. Preserveall16frozenfiles andkeepthisoneGPUjob; Btotalremains8.


## Actual H800 Replay Qualification

The existing `exp-1113-181146-417877` is **Succeeded**, replica/container exit0/restart0 on node0080. Worker ran18:39:10–18:50:39HKT on2026-11-13, Python3.9.18/Torch2.1.2 and eight H800s. Creator, company image, current-local NFS and all16 frozen source/input hashes were verified. The owner ended normally and released this audit's source freeze. Exact command, device list and terminal evidence: `old_qwen_native_pipeline_submission_1113c.json` and `old_qwen_native_pipeline_work_1113c.json`.

Bounded read of the16 completed audits uses `/data/ycfeng/tmp/megatron-qwen-pipeline-audits-read-1113d.py` through personal SSH. The existing native audit copies are reused locally. Actual comparison command:

```bash
timeout 60s python3 /data/ycfeng/tmp/megatron-qwen-pipeline-full-compare-1113d.py task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_native_pipeline_comparison_1113d.json
```

Host Python3.10.6, peak RSS412064KiB. Expected/actual for each of16case/ranks:15steps,8microbatches,120 input slots and120 output-gradient slots. Every received slot is exact, including explicit None slots. Across both cases, **1920 actual tensors are exact:960 activations and960 output gradients**. The source and fake audit paths/hashes, received counts and residual checks are retained in `qwen_native_pipeline_comparison_1113d.json`. **PASS** for received pipeline operands.

Initial parameters888/888, every15-step module layout,11520 routing/count records and every actually used batch field also pass. Computed outgoing outputs remain unmatched on all16 ranks; all11520 MoE dispatch/expert/output values and every recorded pre/post-DP gradient boundary retain differences. Remote TP and EP contributions remain unqualified. Therefore the comparator's combined pipeline check remains false even though received tensors now pass; no comparator rule was changed.

For expert-replicas, each rank's first MoE input, routing indices/scores and local expert counts match before the first dispatch. A CPU query now reconstructs this native dispatch by expert and sender order and compares actual fake dispatch with the corresponding self-only assembly. Its hypothesis is recorded before execution in progress.md. This query isolates the missing peer contribution without another native GPU capture. Tensor-parallel ranks1/3 still have the separately proven missing remote embedding input.

These audits contain tensor observation/copies and do not satisfy compute or step timing acceptance. P3/P4 must still qualify remaining remote operands/state and successfully completed native references before three5/10 timing repetitions. No numerical5% or simulated-step10% pass is claimed.
