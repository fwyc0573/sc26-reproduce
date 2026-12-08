# Dense fake replay: residual attribution on the four existing profiled captures

| Date | Modification History |
| --- | --- |
| 2026-12-08 | Verified all four rep0 owners, measured controls and capture-bound policy intake. |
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

## Four independent ranks, repetition 0

The four owners completed on separate H800 allocations with exit 0, no restarts and the same replica/owner UIDs as their starts. All four modes per rank retained 5 warmup and 10 measured steps. Each verifier reopened 14 original files. The two scored profiles per rank are separate originals; every ordinal 5–14 is present, and every predeclared selector matched. The 40 original fitting observations are excluded from these 80 prospective controls.

| Rank | Marker | Container seconds | Final directory bytes | `nvtx` matched | `on_nvtx` matched |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 20261208host1modes0 | 3504 | 51,511,259 | 10/10 | 10/10 |
| 1 | 20261208pctrl1 | 3231 | 50,928,892 | 10/10 | 10/10 |
| 2 | 20261208pctrl2 | 3796 | 53,543,285 | 10/10 | 10/10 |
| 3 | 20261208pctrl3 | 3320 | 53,511,462 | 10/10 | 10/10 |

`dense_fake_residual_20261208_four_rank_controls.json` links each plan, start, business report, terminal verifier, profile, selector result and source comparison by digest. For rank 2, the maximum sampled directory size was 27,260,093 bytes; its final read after profile flush returned 53,543,285 bytes. The latter is used above. Across strict and timed units, 8/16 have an observed duration. Repetitions 1 and 2 have no observation on any rank. None of these times or spending caps establishes a conservative formal bound. The earlier event-on comparison (392.875 ms predicted, 399.312 ms measured, approximately 6.437 ms or 1.612% absolute error) is one diagnostic repetition; the 80 selector checks do not add a simulated repetition.

**Policy decision.** All six frozen rule sources matched the actual checked-out files named by each profiled command. Comparing with the integration working tree at the time of inspection, the four target training sources matched, but `core020_capture.py` and `target_dense_fake_work.py` differed. The previous `source_files` accepted the historical Dense matrix in its inventory even though only 4/6 policy source bytes matched the executed command. This was reproduced at the inventory stage only. Retain the rule for the measured captures; do not install it in the global case registry. Revision `d746098` now checks the executed checkout and target sources in the launch planner and analysis CLI. Built-in Dense native, absent policy, preview and admission still follow their own paths. Prediction uses the already loaded policy object.

**Verification.** `kun-workspace-vgen2`; original decoding and scoring used Nsight Systems 2025.5.2.266. Local checks used `/data/ycfeng/envs/megatron-core020-cu130/bin/python` 3.12.13. Set `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT`, `A=$S/dense-all-rank-controls`, `R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration` and `PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python`. Original peer owner/verifier/score sequence (`$S/dense-peer-modes/{sequence.py,score.py}`) returned zero for each verifier and selector. No second scorer, owner or profile export was run by the join. Read-only join: `"$PY" -B "$A/check-join.py"` and `"$PY" -B "$A/complete.py"`. Four inconsistent joins were refused; one deliberately unmatched ordinal remained in a 9/10 result with its unexplained activity. PASS.

From the integration checkout, with `PYTHONPATH="$PWD:$PWD/tests/integration/megatron_fidelity"` and `PYTHONDONTWRITEBYTECODE=1`:

```bash
"$PY" -B "$A/real-policy.py" "$R"
"$PY" -m pytest -q --disable-warnings --noconftest --basetemp="$A/integrated-pipeline-tests" tests/unit_tests/profiler/test_target_dense_q6_launcher.py tests/unit_tests/performance/test_target_dense_q6{,_pipeline}.py
"$PY" -B "$A/ready-source.py"
```

The four measured Dense manifests passed; the old Dense capture was refused. Both Qwen historical native policies matched their own manifests and correctly refused a different observer. The direct CLI (`analyze_target_dense_q6.py --kind native --case "$case" --native-marker 20261120qwennativedet --native-residual-policy "$A/$case-foreign-observer.json" --matrix "$R/target_qwen_${case}_timing_plan_20261120qwenformal3.json" --output-directory "$A/refuse-$case"`, run in `phase-m-qwen-operand-intake` with absolute paths) rejected both before writing output. All 70 launcher, comparison and pipeline tests passed in each checkout. The Qwen readiness check on the archive inputs produced identical results before and after integration; both actual CPU owners pin their original `phase-m-qwen-operand-provenance` source. This does not claim a terminal qualification or a completed formal matrix. Original logs: `$A/{integrated-tests.log,integrated-archives.log,ready-before.log,ready-after.log,*-cli.log}`.

**Milestone review.** AGY `gemini-4-carbon-medium` reviewed the four-rank evidence and its registration boundary under a 420-second timeout. Exit 124; stdout 0 bytes, stderr `error: interrupted`. No independent verdict or findings; no resubmission. Exact scope and process output: `$A/review.{prompt,md,err,exit}`. The policy decision above is the executor's conclusion.
