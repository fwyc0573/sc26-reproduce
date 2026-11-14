# Qwen Fixed Scalar Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded actual CPU failure, common fixed-tree selection, and local regression evidence. |

Actual native8rank/two-step capture remains valid. The CPU recovery corrected only the eight audit paths and preserved every saved rank summary. Parallel15,952collectives and pipeline preparation passed. Optimizer inspection validates64payloads and every individual reduction reconstructs exactly, but the qualifier's first selected scalar tree fails group `[0,1,4,5]`, step1ordinal3. Step0 has multiple indistinguishable matching trees, so choosing the first before checking all captured observations imposed an unsupported restriction.

The qualifier now selects one existing addition tree that matches every captured scalar in each group. Runtime uses that single fixed tree and retains strict local-input, output and state equality. No native reduced tensor is copied into replay. No per-step or per-element tree switch is introduced. Group `[0,1,4,5]` selects `(((1+2)+0)+3)`; `[2,3,6,7]` retains `(((0+1)+2)+3)`. Selection uses both captured steps. This is qualification of those captured operands; it does not validate unseen data or identify the physical NCCL protocol. Separate formal captures must still satisfy the original criteria.

## Actual Failure Evidence

Personal CPU job `exp-1114-153027-713363`, owner66847, replica `exp-1114-153027-713363-cfcd2084`, node0040endedFailed/exit1/restart0. Business `RuntimeError: Native TP2 input qualification failed: optimizer` and `ExitCode=1` are at2026-11-14T07:39:37Z, before PodFailed at07:39:39Z and replica finish at07:39:40Z. Rank0owner7141endedexit1beforeGPUsubmission. All18CPU and286rank0 source hashes were unchanged; freezes are released.

Eight RCA query categories completed successfully: RJob/replica live and historical Events, incident logs, existing DeepScan, RJob/replica all-operation audits. Initiating manual stop actor/reason/request time remain UNKNOWN. Subsequent critical-task cleanup is not the initiating business error. Full raw evidence: `/data/ycfeng/tmp/megatron-qwen-tp2-failure-rca-1114q`. Selected incident evidence and source hashes: `qwen_tp2_optimizer_qualification_failure_rca_1114q.json`. Original failed optimizer report is retained exactly as `qwen_tp2_optimizer_inspection_1114q.json`; the actual cloud source remains `.../qwen_tp2_inputs_1114n/optimizer_ready.json` under the task-owned cloud directory.

## Local Verification

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`. Python `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`,3.12.13.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_optimizer_replay.py -k 'selects_one_tree or no_common_tree'
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_qwen_complete_replay.py
```

Expected: reject the original premature candidate selection, select a common fixed tree when it exists, refuse disjoint candidate sets, preserve singleton/DP/ring replay and full-entry strict refusal. Actual: original2regressions FAIL2.31s; after correction44checks PASS5.18s. Log `/data/ycfeng/tmp/megatron-qwen-fixed-scalar-tests-1114q.log`. Reapplying corrected `scalar_schedule` to the retained actual CPU inspection returnsPASSfor both groups/all8scalar observations. This local report calculation is not yet company-runtime publication or GPUstate evidence.

## Remaining Verification

Reuse successful native, parallel and pipeline evidence. Complete cheap structure/source/change checks on CPU, republish scalar qualification on the company image, generate the actual rank0 command, then run the unique1H800/two-complete-step strict state diagnostic. Native8GPU recapture is unnecessary. Other ranks, independent formal windows, default/overlap, migration and B/A acceptance remain pending.
