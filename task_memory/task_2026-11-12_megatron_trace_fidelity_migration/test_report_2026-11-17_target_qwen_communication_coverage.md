# Target Qwen Communication Coverage

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded the expert-TP failure, complete-group repair, native CPU mapping fixture and pending company integration. |

## Result and Limits

P5b is not accepted. Strict rank0 job `exp-1117-215922-802246` passed the previously failing all-to-all split gate, then failed at the native expert-TP unequal all-gather:537 versus492 rows. The original recorder/replayer selected ordinary TP and EP process-group objects; it omitted both the joint TP×EP counts group and the distinct expert-TP group. The old complete manifest checks therefore validate the recorded subset, not every native communication boundary.

The current repair uses the existing full operand mechanism for four native group objects. It records list reduce-scatter sizes and fills native receive tensors from qualified original sends. For active qualified boundaries it returns a completed Torch Work without calling FakeProcessGroup's equal-size local copy. All current local sends must exactly match their captured counterparts; no native outputs are copied and no per-call arithmetic is selected. Outside active qualified boundaries the original call remains in effect. This is diagnostic input replay, not timing acceptance.

The temporary routing-only runtime integration is superseded by this complete capture path. Its original-input CPU evidence and diagnostic scripts remain retained. Missing expert-TP gradient inputs in the old native capture require a new native capture; they cannot be inferred from saved routing counts. Native model source, dimensions, topology, dataset and runtime remain fixed.

## Communication Inventory

| Boundary | Native path or source | Original evidence | Current action |
| --- | --- | --- | --- |
| Ordinary TP2 | tensor_parallel/mappings.py and TP layers | Captured | Retain original-input replay |
| EP2 dispatch/combine | MoEAlltoAllTokenDispatcher + all_to_all_single | Captured | Retain forward/inverse split checks |
| Joint TP×EP4 counts | MoEAlltoAllTokenDispatcher.preprocess -> gather_from_sequence_parallel_region | Omitted; counts reconstructed from routing maps in20261117k | Capture the actual group and original sends |
| Expert TP2 | dispatch_postprocess/combination, distinct group object | Omitted despite equal members to ordinaryTP | Capture original variable all-gather and list reduce-scatter, including autograd |
| DP/status/norm | param_and_grad_buffer.py and optimizer reductions | Existing all-reduce recorder | Retain fixed group reduction qualification |
| Pipeline2 | schedules.py point-to-point | Existing pipeline operand audit | Retain sender/receiver identity qualification |

The selected configurations use the all-to-all dispatcher and no distributed optimizer or communication overlap. Native grad synchronization therefore uses the inspected all-reduce branch. The joint group is used for counts gather in this selected dispatcher; broader dispatcher/optimizer configurations are outside this specific inventory.

## Environment and Commands

Host CPU runtime: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, Torch2.11.0+cu130. Pinned Megatron source `/data/ycfeng/tmp/megatron-target-685fb8b`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. GPU company image identity is retained in the submission receipts. StepMind launcher runtime is Python3.10.6/brainpp2.8.6; personal creator `i-fengyicheng`, charged group codesign.

Run from `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`:

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u \
 tests/integration/megatron_fidelity/probe_target_qwen_expert_parallel.py \
 --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
 --output-directory /data/ycfeng/tmp/sc26-expert-parallel-20261117t \
 --report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_parallel_cpu_20261117t.json
```

Actual: PASS,64 communication boundaries across4 logical ranks×2 steps,32 actual native autograd mapping boundaries, four distinct process-group objects, unequal[2,3] splits, async Work.wait/get_future, changed-local-input refusal and normal/exception restoration. Every unpatched FakeProcessGroup rank reproduces a dimension mismatch. Peer operands are explicitly synthetic and GPU allocation is zero. Log `/data/ycfeng/tmp/sc26-expert-parallel-20261117t.log`.

Initial fixture iterations:20261117r failed because the synthetic async capture returned None rather than a Work;20261117s exposed size1 broadcasting in the chosen fixture. The corrected fixture uses[2,3], representing unequal dimensions larger than1. These were fixture errors, not GPU runs or native state evidence.

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q \
 tests/unit_tests/profiler/test_target_qwen_operands.py \
 tests/unit_tests/profiler/test_dense_reduction_replay.py \
 tests/unit_tests/profiler/test_target_qwen_operand_submission.py \
 tests/unit_tests/profiler/test_parallel_collective_capture.py \
 tests/unit_tests/profiler/test_qwen_parallel_replay.py \
 --basetemp=/data/ycfeng/tmp/sc26-coverage-regression-20261117r
```

Actual initial host result:61PASS/2FAIL. Both failures occur at Gloo socket initialization, Operation not permitted, before communication assertions. They are not passing checks. One additional list reduce-scatter hook regression was added afterward. The entire resulting suite is submitted unchanged to a0GPU company worker together with the actual Gloo/native replay probe. Exact worker commands, pinned source hashes and resource specifications are in `target_qwen_parallel_cpu_submission_20261117u.json`; worker entry `/data/ycfeng/tmp/sc26-parallel-cpu-worker-20261117u.py`, owner `/data/ycfeng/tmp/sc26-submit-parallel-cpu-20261117u.py`. Canonical output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_parallel_cpu_20261117u`.

## Expert Fixed Ring Qualification

Source-derived channel-local layout reproduces both complete retained Ring/SIMPLE16-channel probe outputs, whereas the historical global layout differs at8,992,203 and23,019,849 values. Testing all six fixed directed cycles anchored at0 identifies one cycle[0,1,3,2] matching both complete original step0 buffers. This establishes exact output arithmetic for those buffers, not the original NCCL algorithm/environment identity; original debug logs are absent.

Evidence: `target_qwen_ring_cycles_20261117o.json`, its submission receipt, and fixed hypothesis `target_qwen_expert_ring_20261117v.json`. CPU job `exp-1117-222412-499172` tests that same fixed schedule across all original15 steps. It also qualifies the observed two-component FP32 SUM with one whole-vector tree per group across all calls. Full qualification remains pending until its business result completes; no GPU state claim follows from this test.

## Platform Failure and Release Evidence

Selected application error and cloud log hash: `target_qwen_tp_strict_fake_failure_20261117p.json`. RCA summary: `target_qwen_tp_strict_fake_rca_20261117w.json`; raw personal API/events/DeepScan evidence `/data/ycfeng/tmp/sc26-rca-exp-1117-215922-802246`. Two audit reads timed out, so audited actor is UNKNOWN. Container exit1, restart0, launcher exit1. The application exception precedes the platform terminal update.

`target_qwen_reader_release_20261117q.json` independently verifies m/o/p personal identities, source mounts, saved terminated containers, consumed launcher exits and all frozen source hashes before release. Current CPU readers retain their source freezes until successful/failed terminal evidence and owner exits are consumed.

## Company CPU Failure and Targeted Correction

Original0GPU integration `exp-1117-222412-915392` completed its suite:62PASS/2FAIL. Both original Gloo tests passed. Two receipt tests fail before their assertions because Git rejects the NFS worktree owner in the root worker container. Full original output/hash is retained in `target_qwen_parallel_cpu_failure_20261117y.json`, retrieved by0GPU reader20261117y. RCA summary `target_qwen_parallel_cpu_rca_20261117aa.json`; audit reads time out, audited actor UNKNOWN.

Set only the test process environment:

```text
GIT_CONFIG_COUNT=1
GIT_CONFIG_KEY_0=safe.directory
GIT_CONFIG_VALUE_0=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions
```

Successor20261117z runs `python -m pytest -q tests/unit_tests/profiler/test_target_qwen_operand_submission.py::test_relative_receipt_survives_platform_callback` plus the previously unexecuted actual native Gloo replay probe. No code/communication behavior changed for this correction; the unchanged62 passing checks remain evidence. Exact commands and source freeze are in `target_qwen_parallel_cpu_submission_20261117z.json`.

Native command-only preparation20261117x PASS: two cases, each8ranks×15steps×8microbatches, both select the current repaired capture path. File `/data/ycfeng/tmp/sc26-native-coverage-commands-20261117x.json`. No GPU submitted by this dry run.

## Current CPU Prerequisite Verdict

PASS for the next native capture mechanisms. Actual company Gloo job `exp-1117-223605-903627` Succeeded/container0/launcher0:28 actual original Gloo collectives and28 strict input-only reconstructions exact,8 native mapping boundaries,8 compiled CPU gradients,8 recorded backward determinism checks, async handles and normal/exception restoration. Current source identities match the host64 expert-mapping fixture and the company report. Aggregate source-bound readiness is `target_qwen_parallel_readiness_20261117ad.json`; independent platform/mount/hash release is `target_qwen_reader_release_20261117ad.json`.

Targeted worker20261117z also failed only Git ownership. No further Git compatibility fix is attempted: receipt tests validate the actual host launcher and already passed there. Reuse that host evidence and company62PASS; do not count either failed company suite as an all-green run. This unnecessary worker test extension was D1 tooling drift; the self-check records the correction. The final required worker probe runs only actual native Gloo validation.

SDK dryrun PASS:8H800,64CPU,256000Mi,one replica; log `/data/ycfeng/tmp/sc26-native-coverage-sdk-20261117x.log`. Use `--prerequisite-records /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration` and `--parallel-readiness <current-task>/target_qwen_parallel_readiness_20261117ad.json`. The earlier core020 prerequisite path fails safely before submission because its historical Dense receipt is stored in the native-mp-analysis worktree. Runtime/configuration identity checks pass with the authoritative directory.

## Original Expert All-Step Qualification and Active Native Capture

PASS:0GPU `exp-1117-222412-499172`, Python3.12.13/Torch2.11.0+cu130,16 CPU threads,1048576-element chunks. Worker started14:28:08 UTC and ended14:53:50 UTC; container0/restart0, consumed launcher59432 exit0. Exact command and immutable sources are in `target_qwen_expert_operand_submission_20261117v.json`.

All8 ranks×15steps=120 rank-steps,8 initial states,960 pipeline operands,120 MoE snapshots,34560 retained all-to-all boundaries and1776 unique reductions PASS. Reduction group counts:1440 singleton,244 size2,77 size4,15 size8. Both complete FP32 expert buffers (81999360 and82000384 elements) use the same fixed16-channel SIMPLE/channel-local cycle [0,1,3,2] across all15steps. Scalar/2-component SUM use one fixed whole-vector tree per group/shape over every captured call. No per-call tree selection or copied completed output is used.

Selected result and full-report hash: `target_qwen_expert_operands_verified_20261117af.json`; full10.19MB report stays outsideGit. Canonical path `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_operands_20261117v/qualification.json`; independent canonical hash read is pending. Personal current API, saved container, local NFS and1680 frozen source identities rechecked after owner exit; release `target_qwen_reader_release_20261117af.json`.

Communication coverage repair committed `d02c66a`. New complete native capture `exp-1117-224215-604616` Succeeded/container0/restart0/owner90758 exit0:8H800/64CPU/256GB, pinned company image, current-machine NFS and personal creator verified. Both cases complete8ranks×15steps=240 combined rank-steps,11520 MoE records,1920 pipeline inputs and10592 reduction records. Expert has40320 parallel boundaries andTP106200,146520 combined,46080 more than the old subset. Every optimizer update is successful/finite. All1669 frozen source identities independently verified after terminal/owner completion; release20261117ah. Cloud `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_native_work_20261117x`.

Read-only0GPU `exp-1117-231641-007602` Succeeded/container0/owner58811 exit0. Originalexpert canonical qualification SHA256 `224c5d4dc5e5da7a148a58bfcd803615bc492f44fe7a864a9dec66eb095ff7af` exactly matches local10190559bytes. Selected `target_qwen_native_coverage_verified_20261117aj.json`; full55MB log analysis remains outsideGit. Sixteen newnative NCCL log files are retained in cloud. Initialization/graph lines report16 collective channels and0 NVLS channels for multi-rank communicators; they do not establish per-call selected algorithm/protocol or validate the reduction arithmetic cycle. Two reader source identities and personal terminal/mount independently verified/released20261117aj.

New complete CPU input qualifications run in parallel:TP `exp-1117-231857-733015`/owner79823 andexpert `exp-1117-231858-967143`/owner30874, each0GPU/16CPU/64GB. Exact commands and freezes: `target_qwen_tp_operand_submission_20261117ai.json` and `target_qwen_expert_operand_submission_20261117ai.json`. New expert fixed hypothesis `target_qwen_expert_ring_20261117ai.json` preserves the previously qualified arithmetic unchanged and tests every new call; previous READY hash is removed because it belongs to old inputs. No newinput PASS or strict-state/timing PASS yet.

## Remaining Acceptance

1. Consume both complete CPU20261117ai qualifications, verify canonical publication identities, current terminal state, owner exits and frozen hashes.
2. Qualify every newly captured original input on CPU, including all four group objects and variable list splits. Bind fixed reduction arithmetic to these exact inputs and observed NCCL metadata.
3. Run strict rank0 and remaining rank state trajectories from qualified complete inputs.
4. Complete agreed coarse total/F/B/optimizer compute, step-time, repetitions, overlap and full-size fake B matrix. A-stage full-size accuracy, final skill and branch consolidation remain pending.

## Migration Skill Evidence Update

Updated the existing repository draft at skills/megatron-capture-migration/SKILL.md and its existing references/verified-findings.md. Three verified cases cover complete process-group objects, unequal FakeProcessGroup gather/scatter and channel-local/fixed-window reduction arithmetic. The draft still states that target migration and formal timing acceptance are unfinished. Scope is the observed pinned target/runtime, with CPU replay, GPU native execution, retained input qualification and strict fake/timing kept distinct.

Validation commands: `python3 /data/ycfeng/codex-home/skills/.system/skill-creator/scripts/quick_validate.py skills/megatron-capture-migration` => Skill is valid; direct Python path resolution of all Markdown local links in both files =>34/34PASS. Both files are outside activeCPU source manifests. No runtime source changed. Supporting raw55MB NCCL analysis is retained at /data/ycfeng/tmp/sc26-native-coverage-read-20261117ag.json with the same SHA256; the selected small evidence stays in task records. Task-owned large-output relocation is covered by the existing cleanup authorization in requirements.md.
