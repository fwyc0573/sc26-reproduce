# Ticket 09: Dense rank 0 strict allocation proposal

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Prepared the first missing Dense unit, verified the live input metadata and serialized both mounts without creating a job. |

**Local/SDK preparation passed; spending authorization is absent.** The previous four `20261208host1fitb` allocations each ran `on` and `on_nvtx`. This one executes the untimed strict work audit, including restoration and comparison of original rank 0 operands, and records the elapsed time of the cold allocation. Its own time cap is not a measured bound. The formal `allocation-v1` Dense contract still lacks `strict`, `rep0`, `rep1` and `rep2` for each of the four ranks (0/16). No formal step, matched native time, absolute error or relative error is available from this preparation.

| Check | Passing condition | Observed |
| --- | --- | --- |
| Actual preparation | `prepare_plan` and `check_plan` reconstruct the plan against the published qualification and exact sources | PASS: 1,773 pins, including 1,726 readiness sources. Qualification `ce087c66bb6b0a9e871c128f2b923602b1dd03cb560b006adb331001f30c86e8`; canonical plan `6fb726d0a9e87f0f8e4615a817ef6358a73ddcaee723c6eff4e28fad0ef5a40a`; file SHA `688e61fe3e48f0af343da653fab6d9c6e91b3216a4e85bd61dd39122b902a8cc`. |
| Work and destinations | Rank 0 only; strict command, 5 warmup + 10 measured protocol steps; three required child originals and five unused host paths | PASS: log, rank business and audit under unique cloud marker `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict`. No trace, Nsight run or formal repetition. Both plan flags for formal status are false. |
| Original personal cloud inputs | Native business and selected rank audit content match owner; original initialization size/mtime and prepared rank 0 receive sizes match | PASS: business `95452154…`, rank audit `09e556f6…` (8,246,936 B), rank 0 initialization 20,641,258,927 B with expected mtime_ns, 60/60 receive files across ordinals 0–14 size-matched. Initialization and receive payloads were not rehashed; full operand qualification is the previous released CPU result. New cloud destination absent at inspection. No cloud write. |
| Native SDK dry run | One fixed-image H800, eight CPUs, `128000Mi` in both requests and limits; no admission blocker or spawn | PASS: task accounting 0 active + 1 requested / limit 8. This is a point-in-time task admission check, not cluster capacity or reserved quota. |
| Real local mount path | Resolve the NFS at the point where `spawn_tasks` adds it and serialize the final task without posting it | PASS: `100.96.128.195:/data/ycfeng:/data/ycfeng`, personal cloud volume, `codesign`, non-preemptible, no code pull, correct image and command. The plain dry run does **not** serialize the NFS; a second local check intercepted the controller before client construction/submission. No placement or worker device observation exists for this candidate. |
| Independent budget gate | No live authorization or submission receipt for this exact plan | PASS (expected refusal): `No unique registered staged budget approves this prepared allocation`. No entry, reservation, submission or execution result was created. |

**Proposed expenditure:** one attempt on one H800; 105 minutes from first observed Running, 105 GPU-minutes, 840 CPU-core minutes, 16 GiB logical bytes for **the whole new cloud marker**, including root-level NCCL output. These are sampled stop thresholds with possible polling/shutdown overshoot, not billing guarantees. The existing 20.6 GB initial input is read from its earlier marker and is not a new output. Stop the exact monitored owner through `rjob_stop.sh` on threshold or loss of tracking. No retry, other rank/rep or Qwen allocation. Read back all three originals and the source-bound report, validation summary, journal, and terminal container window before considering an elapsed bound. Never sum the aggregate `worker_report_complete` event with its subintervals. The formal release still needs support for a conservative bound per unit and matched native acceptance.

**Artifacts:** `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_{plan_proposed,proposal,preflight}.json`. These names are distinct from the executor's exclusive `*_plan.json` / `*_submission.json`. The spending decision refers to the canonical plan hash above. The other prepared rank 1 strict proposal has its own inputs and budget identity.

Commands on `kun-workspace-vgen2`, the frozen Dense source `F=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-fit-release` at `66fd064ca92f3cc57fe8b8640b21b31105cd4801`; the proposal was written to the delivery task `T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`. `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0`, `L=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/fit-executor/launch.bash`. Local Python 3.10.6, StepMind venv `/data/ycfeng/tmp/stepmind-env/bin/python` 3.10.6. No new GPU interpreter run. Preparation writes its review copy exclusively; use native `check_plan` to verify the archived copy without recreating it.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F/tests/integration/megatron_fidelity" python3 -B "$S/prepare.py"
bash "$L" "$S/sdk.py"
bash "$L" "$S/mount.py"
```

The two read-only `ssh -o BatchMode=yes -o ConnectTimeout=8 shai-ycfeng` commands passed `python3 - <JSON manifest argument>` and streamed `$S/check-cloud.py` / `$S/check-rank-inputs.py` on stdin. The manifests came from the native business, qualification, and exact review copy. The worker-path, timestamp, original digest, file size, SDK and gate results are retained in `*_preflight.json`; reproduction does not require listing the cloud tree. The native missing-budget test called `target_timing_admission.require_staged_budget(plan, 'operand_diagnostic', 'rank0/strict', 0, T)`. All these checks returned their expected result. The optional StepMind dependency emitted a TripleDES deprecation warning; it did not affect serialization.

**Decision:** `requirements.md` under “Dense fit budget authorization” and “Dense fit replacement authorization” excludes this separate strict workload from those four attempts. The successful CPU work has removed local preparation as the blocker. A single fresh spending decision is needed. A later explicit authorization would still require a fresh vacancy, identity and active-budget check before submission.
