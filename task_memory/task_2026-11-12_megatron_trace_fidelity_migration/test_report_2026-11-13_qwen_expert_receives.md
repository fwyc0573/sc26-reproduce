# Qwen Expert Receive Diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded CPU preflight, strict local-send behavior and the queued first-step GPU experiment. |

## Behavior and Expected Result

The diagnostic restores only the remote block of each measured TP1/EP2 expert exchange. It first checks the fake local send values, dtype, input splits and output splits against the sender-derived native operand. It then calls the existing profiled self exchange and copies the peer sender's corresponding block inside `CMD.replay_io_range`. A local mismatch is retained and rejected; a native received output is never substituted for local computation.

Expected GPU success is eight complete fake logical ranks, each with eight forward and eight backward operations, one finalization and one finite successful optimizer update. Each rank should consume four exchanges per native MoE boundary. In this measured step0 there are48 boundaries per rank,192 exchanges per rank and1536 total. Local and assembled receive checks must be exact. A rejection is useful diagnosis but fails complete-step qualification. DP gradients/state and timing remain separate comparisons.

Partial audits retain the first rejection and completed exchanges; they are not passed to the complete native/fake comparator. The probe runs only native step0 while preserving the original15-step scheduler horizon. It does not satisfy the formal5warmup/10measured/3repetition protocol, TP2, or5%/10% acceptance.

## CPU Preflight and Commands

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-exchange-autograd-1113f.py
```

Python3.10.6/PyTorch2.1.0+cu121, CPU float64. Independent multi-expert autograd validates sender ordering and full input gradients: PASS. Executing the actual self-mapping and receive-wrapper function bodies yields exact outputs for all four exchange kinds: PASS. Changed local values and changed splits are both rejected before the exchange ordinal advances: PASS. GPU decorators and whole-model kernels are not validated by this CPU execution.

```bash
python3 tests/integration/megatron_fidelity/run_qwen_expert_receive_probe.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --native-pipeline-ready task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_pipeline_replay_ready_1113b.json --native-expert-ready task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_expert_exchanges_1113f.json --native-expert-audit-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a/expert_replicas/audit --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_receive_probe_1113f --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_expert_receive_probe_1113f.json --dry-run
```

Eight actual rank commands, existing pipeline replay, one captured complete step and unchanged scheduler horizon: PASS. Selected output `/data/ycfeng/tmp/megatron-qwen-expert-receive-dry-run-1113g.json`. Python3.9 grammar of the scripts passes. CPU expert READY independently qualifies384 native boundaries/1152 exact sender-assembly checks; see the existing expert assembly report.

The reused pipeline file-stat preflight at19:39:34HKT verifies all1920 tensors/16case-ranks, filename sets, sizes and mtimes unchanged since CPU validation: PASS. Ready SHA256 `7a20ec515a4b899fdac94393e78a5b13d9c74c9435ef8cba0d9f4a8f40182679`; selected read `/data/ycfeng/tmp/megatron-qwen-native-pipeline-stat-preflight-1113g.json`. This is a cheap change check, not a repeated full tensor scan.

## GPU Submission and Current State

Launcher:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-expert-receive-launch-1113f.py
```

Exact worker command:

```text
/opt/conda/envs/megatron_env/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/tests/integration/megatron_fidelity/run_qwen_expert_receive_probe.py --native-command-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --native-pipeline-ready /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_pipeline_replay_ready_1113b.json --native-expert-ready /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_expert_exchanges_1113f.json --native-expert-audit-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a/expert_replicas/audit --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_receive_probe_1113f --local-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_expert_receive_probe_1113f.json
```

RJob `exp-1113-193724-980744`, owner75036,8H800/64CPU/256GB,codesign. Parent native off/Nsight and CPU expert assembly are verified Succeeded with ended containers before submission. Receipt preserves image, current-machine NFS and26 frozen source/input identities. The queued worker has not yet produced GPU results; no business success or numeric accuracy is claimed.

Personal Python inspection records Starting/pending1, PodScheduled=False/Unschedulable and no assigned node/container. Live scheduling Events report insufficient GPU/CPU/memory on matching nodes. This is an observed resource wait, not a workload failure or preemption. Selected exact-object evidence `/data/ycfeng/tmp/megatron-qwen-receive-queue-evidence-1113g.json`. Keep this existing job and launcher; no duplicate or additional GPU commitment.

Cloud output directory:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_receive_probe_1113f/
```

## Recorded Backward Hypothesis

Before the GPU worker starts, source inspection finds that native `schedules.forward_step` sets `MoEAuxLossAutoScaler` to optimizer loss scale divided by actual microbatch count. In this BF16 case that is1/8. The fake `sim_forward_step` has no setter, leaving the class default1. CPU execution of the actual class/native scale block reproduces identical forward values with an8x auxiliary gradient ratio. Command `/data/ycfeng/tmp/megatron-qwen-aux-scale-cpu-1113g.py` with the same CPU interpreter passes the mechanism check; whole-model causality remains a hypothesis.

Prediction: initial forward sends can match, then an upstream backward local operand may differ after auxiliary router gradients enter. A candidate using the existing native normalization inside the forward compute phase is prepared only as `/data/ycfeng/tmp/megatron-qwen-aux-scale-candidate-1113g.patch`; active source hashes remain unchanged. The actual GPU result must be consumed before applying the patch and rerunning affected checks. An8x auxiliary gradient difference is not evidence of an8x compute-time difference.
