# Target Dense Reduction Replay Correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Retained Gloo sends reproduce fourteen refusals; corrected replay consumes all twenty-two exact boundaries across four ranks. |

## Result and cause

PASS for CPU strict replay of retained native Gloo4 operands and affected regression. Original replay selected a peer by the caller's global ordinal despite native singleton loss calls on last pipeline stages, rejected singleton MAX and MIN, and treated observed four-member int32 scalar SUM as a floating scalar requiring a schedule. Actual target step0 GPU metadata had already demonstrated these reachable cases. No new native/GPU capture was required to diagnose replay.

The shared `peer_collective` matches call order within the same members and retains each original rank-local ordinal. Qualification and replay now use that same selection and SUM/MAX/MIN table. Replay still checks the actual local send before reduction, performs local-plus-peer arithmetic on the tensor's device, and compares the result identity with the native publication. Four-member FP32 ring/scalar paths and their existing qualification requirements are preserved. No arbitrary floating tree, native-output substitution or simulator/timing schema change.

Changes are isolated in `trace-fidelity-core020-port`, fast-forwarded from979490c. Original worktree files remain frozen for the two running GPU jobs; all2185 unique frozen source hashes remain exact.

## Commands and environment

CPU host, `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13/Torch2.11.0+cu130. `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp` for each command below.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-target-dense-replay-retained-1115hn.py target_dense_replay_red_1115hn.json
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/unit_tests/profiler/test_dense_reduction_replay.py
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -o addopts= -p no:cacheprovider tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_qwen_tp_embedding_replay.py
/data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-target-dense-replay-retained-1115hp.py target_dense_replay_green_1115hp.json
```

Expected exact local/peer inputs and native output identity for every retained boundary, complete consumption at every rank; affected regression includes floating schedules, wrong-local-input refusal and actual embedding dispatch.

| Check | Before | After | Verdict |
| --- | --- | --- | --- |
| Retained actual Gloo sends |8 exact /14 refusals, exit1 |22 exact /0 errors, all4 ranks consumed4/4/7/7 calls, exit0 |PASS after correction |
| Dense regression |21 PASS /4 FAIL |25 PASS |PASS |
| Dense + Qwen optimizer/embedding regressions | Original failures recorded above |49 PASS, exit0,2.69s |PASS |
| Running original sources |2185 hashes frozen |2185 exact |PASS |

Red, green and independent checks: `target_dense_replay_red_1115hn.json`, `target_dense_replay_green_1115hp.json`, `target_dense_replay_verified_1115hp.json`. Input tensors remain at the retained Gloo report's exact paths; no tensors/checkpoints were duplicated locally.

## Limits

CPU Gloo replay qualification does not establish full target fake CUDA arithmetic/state, NCCL completion or timing. Complete native Dense publication and CPU input qualification remain required before the full fake entry runs. Relative compute/simulated-step errors are unavailable at this boundary. Original Dense forward7.121255760% and default simulation15.589188276% failures remain acceptance evidence.
