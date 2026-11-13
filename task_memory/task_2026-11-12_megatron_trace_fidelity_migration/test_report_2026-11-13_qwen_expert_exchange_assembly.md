# Qwen Native Expert Send Assembly

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Rechecked the actual self exchange and receive wrapper on CPU, including changed local operand rejection. |
| 2026-11-13 | Verified actual first-step forward and backward sends before GPU receive replay. |

## Purpose and Expected Result

Existing peer diagnosis proved4064/8192 first-dispatch rows lacked remote payload in the fake TP1/EP2 case. This experiment reconstructs native expert collective sends from existing MoE snapshots. It preserves actual sender order, expert permutation, routing scores and gradient multiplication. Forward dispatch/combine and backward combine/dispatch are scoped to the measured two-member expert groups; no generic collective format or simulator interface is added.

Expected: for all384 step0 MoE layer/microbatch/rank boundaries, actual sender assemblies reproduce native dispatched inputs, final MoE output and expert-output gradients. A discrepancy refuses GPU readiness; do not replace local computations or copy native received results.

## Exact Commands and Environment

Local independent differentiable multi-expert graph:

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-exchange-autograd-1113f.py
```

Host Python3.10.6, PyTorch2.1.0+cu121, CPU float64 graph, two senders/four experts/topk2. Expected independent autograd gradients and all observable exchange boundaries match exactly: PASS, including full dispatch input gradients. The same command now also executes the inspected `_profiled_all_to_all_single` and receive-wrapper function bodies against all four CPU flows: all four exact outputs PASS. Changed local values and changed splits both raise the expected refusal before the exchange ordinal advances: PASS. This verifies the implemented tensor-copy path on CPU; decorators, GPU kernels and whole-model execution remain separate. This small graph validates the derivative/order reasoning; actual bf16 inputs are verified separately below.

CPU worker entry:

```text
/opt/conda/envs/megatron_env/bin/python -u tests/integration/megatron_fidelity/inspect_qwen_expert_exchanges.py --native-source /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing --native-audit-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a/expert_replicas/audit --step 0 --output /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_exchanges_1113f.json
```

Exact absolute command and copying wrapper: `qwen_expert_exchanges_submission_1113f.json`; launcher `/data/ycfeng/tmp/megatron-qwen-expert-exchanges-launch-1113f.py`. Python3.9.18/PyTorch2.1.2,0GPU/8CPU/16GB,codesign, pinned company image. Source files: `qwen_expert_replay.py`, `inspect_qwen_expert_exchanges.py`, existing peer query, work audit, dense comparator and native `parallel_state.py`; six SHA256 identities in receipt. Actual native snapshots are read in expert pairs; no snapshots are duplicated locally or overwritten.

## Actual Results

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Actual EP groups | Native RankGenerator order |[0,1],[2,3],[4,5],[6,7] | PASS |
| Step0 boundaries |384 |384 | PASS |
| Dispatch sender assembly |Exact native dispatched input |384/384 exact | PASS |
| Combine sender assembly |Exact native MoE output |384/384 exact | PASS |
| Backward combine sender assembly |Exact native expert-output gradient |384/384 exact | PASS |
| Native snapshot identities |Rank/step/size, every retained forward boundary fingerprint |All pass | PASS |
| CPU source freeze |6 unchanged files |6 unchanged files | PASS |
| Platform/owner |Succeeded/exit0/restart0, local personal NFS |All pass, owner48366 exit0 | PASS |

RJob `exp-1113-190931-194197`, node `gpu-h800-0513.host.platform.shaipower.com`, worker19:13:32–19:13:50HKT on2026-11-13. Creator `i-fengyicheng`, NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`, pinned image manifest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Complete1152 actual checks and exact receipt are retained locally; raw report stays at the command's personal cloud path.

## Limits and Next Execution

Backward dispatch sends are derived from actual dispatched-input gradients; the native snapshot does not separately retain the received collective result. The independent autograd graph checks the entire corresponding input gradient, but whole-model GPU gradients remain unqualified.

The prepared GPU diagnostic uses `replay_qwen_expert_receives.py` through the existing work audit. It first requires exact local send values and splits, calls the existing profiled self exchange, then copies only the remote sender's selected block inside the existing experiment replay I/O range. It does not overwrite a local result. Existing communication metadata/launch wrapper remains in place. Eight fake logical ranks execute one complete native step0 with the original model/LR scheduler horizon, and CPU READY is required. This diagnostic is not the formal5warmup/10measured/3repetition protocol; it cannot establish compute or step accuracy. Native Nsight capture must terminate first to keep total B allocation≤8H800.

Matched TP2 computation, DP/expert-replica reductions, optimizer state, timing acceptance, migration, overlap, full fake and A-stage remain outstanding. No prediction error is measured by this CPU tensor experiment.
