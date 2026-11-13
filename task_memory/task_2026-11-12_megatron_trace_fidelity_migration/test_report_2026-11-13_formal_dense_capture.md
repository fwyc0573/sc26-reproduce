# Formal Dense capture progress

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Qualified the first complete 5-warmup/10-measured trace-off capture and preserved all 15 strict replay checks. |

## Run and inputs

Job `exp-1113-093713-924416`, creator i-fengyicheng, one H800/codesign, source mounted from the current local worktree. The approved company image and Python3.9.18/Torch2.1.2+cu121 runtime are unchanged. The local launcher63909 remains alive. Its complete command is recorded under `repetition0_rank0_off` in `old_dense_formal_fake_1113a.json` and in the submission receipt `old_dense_fidelity_continuation_1113c.json`.

At10:14HKT that subprocess completed with exit0. The parent job remains Running and has proceeded to the next capture. One of48captures is complete; zero of24Nsight exports are complete. This is not the full experiment's terminal result.

Exact raw evidence reads:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_off/samples.json' > /data/ycfeng/tmp/megatron-formal-rank0-off-samples-1113.json
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'timeout 30s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_rank0_off/reduction_replay.json' > /data/ycfeng/tmp/megatron-formal-rank0-off-reductions-1113.json
```

The local check used `/usr/bin/python3`3.10.6 to compare every sample with rank0 in the already qualified `old_dense_matched_inputs_1113a.json`. Selected per-step results, source hashes and exact cloud paths are retained in `old_dense_formal_rank0_off_1113a.json`.

## Results

| Check | Required | Actual | Result |
| --- | --- | --- | --- |
| Complete window | 5warmup +10measured | 15samples with exact ordinal and measurement flags | PASS |
| Schedule work | 4F/4B/1finalization/1optimizer per step | All15steps match | PASS |
| Optimizer outcome | Every update successful and finite | All15updates match | PASS |
| Native operand replay | 4collectives/step, exact local inputs and reduced outputs | All60collectives exact | PASS |
| Native optimizer norm | Exact corresponding step | All15equal; maximum absolute and relative differences0 | PASS |
| Instrumentation off | No recorded CMDs or trace lines | Both empty in all15samples | PASS |

Measured fake wall time including replay: median121172.958780ms, minimum106283.590443ms, maximum258764.171715ms. The sample wrapper encloses native replay file reads, transfers and equality/hash checks as well as model execution. These wall times cannot serve as compute measurements, and their difference from native step time cannot be attributed to the original timer. No breakdown of these long wall intervals has yet been measured.

**Still pending:** remaining47captures/24exports, qualified independent fake GPU activity, paired trace-on/off analysis, per-rank total/F/B/optimizer5%comparison, simulator10%comparison and causal optimization. Current results establish this capture's workload qualification only.
