# Dense fake replay: residual attribution on the four existing profiled captures

| Date | Modification History |
| --- | --- |
| 2026-12-08 | Recorded the second prospective rank-zero profile. |
| 2026-12-08 | Reopened the command-off rank-zero profile against the frozen selectors. |
| 2026-12-08 | Tested the historical policy and the unchanged selectors against 40 measured rank/steps. |

Four released `on_nvtx` `.nsys-rep` files from `20261208host1fitb` were reopened on the personal volume, size/SHA checked and exported locally with Nsight Systems 2025.5.2.266. No new GPU work. The exact cloud path, bytes, digest, source UID, derived SQLite digest, step ordinal and matched activity/correlation IDs are in `dense_fake_residual_20261208host1fitb_observations.json`.

| Rank | Steps | Without a policy, unexplained per step | With unchanged selectors and current source pins |
| --- | ---: | --- | --- |
| 0, 1 | 10 each | 5 kernels and 11 copies | 20/20 exact |
| 2, 3 | 10 each | 8 kernels and 11 copies | 20/20 exact |

The historical file failed its source check on all four captures; the first refusal names `core020_capture.py`. Examination of the six source bindings found that four native target files were byte-identical; both the effective capture observer and fake runner differ. The candidate changes only the evidence description and six effective source bindings. Its nine group selectors, phase positions and counts by rank are exactly the historical rules. All 40 measured steps matched every group with no remaining activities. This supports the predicates for these four profiles only. It does not register or prove a formal source policy, phase timing, or matched-native accuracy. The command-off `nvtx` control was declared before opening its raw result.

CPU: `kun-workspace-vgen2`; `/data/ycfeng/envs/megatron-core020-cu130/bin/python` 3.12.13. Execution directory `/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-current-residual`; frozen analysis `phase-m-dense-fit-release` at `66fd064`. For each rank `r=0,1,2,3`:

```bash
export PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-fit-release/tests/integration/megatron_fidelity
cd /data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-current-residual
# read.py streams and validates the original, calls nsys export and analyze();
# the exact historical policy raises its source refusal. Use fresh scratch for a repeat.
timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B read.py "$r"
# Reopen the same read-only SQLite (no export or new GPU run).
timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B decode.py "$r"
timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B candidate.py "$r"
```

Original refusal retained in `rank0.log` through `rank3.log`; the second pass records the refusal as evidence. Historical control: expected refusal on a changed source, observed 4/4. Positive: pre-existing groups checked on the 5 warmup/10 measured profile, only ordinals 5–14 assessed; 40/40. Held-out mode: pending.

`holdout.py` in the execution directory reopened the original 25,109,724-byte `nvtx` profile (SHA `b7a22656ab82ee9649f5aed66ff6a52732fb740e1e0d2d291ab0cc08f134feef`), exported SQLite and tested unchanged rules. Rank 0 ordinals 5–14: **10/10 matched**. No missing or unexplained measured sample. This is a prospectively specified, command-off diagnostic from this rank alone. The full allocation and other ranks/repetitions require independent evidence.

The fresh `on_nvtx` original also matched all ten ordinals (5–14) under the unchanged candidate. Both held-out rank-zero results are retained in `dense_fake_residual_20261208host1modes0_rank0_{nvtx,on_nvtx}.json`. The four-mode owner was independently released; the other ranks have no fresh command-off controls yet.
