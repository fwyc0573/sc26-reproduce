# Test report 2026-11-26: native late-peer diagnostic of `dense_te_cp2`

| Date | Change |
| --- | --- |
| 2026-11-26 | First version: the GPU run passed every platform and artefact check, and the reader refused all 48 invocation rows. |
| 2026-11-26 | Second version after the ownership correction: the first diagnosis of the refusal was itself wrong; the corrected reader recovers all 48 rows and refuses for a different, verified reason — the export carries no recording of the drain event. |

## Purpose

Review `bf6c98bb` ruled that the two new forward peer dependencies of the context-parallel attention
graph cannot be chosen from the existing replay or pilot evidence. This run is the separate native
experiment meant to decide which part of the receiver's forward attention a late peer holds up: the
local partial start held from the peer's post, or the host issue held until the first drain returns,
or neither.

## What was run

Frozen specification `tests/integration/megatron_fidelity/frozen_cases/late_peer_trials.json`,
unchanged: case `dense_te_cp2`, conditions `undisturbed`, `late-peer`, `sham`, microbatch 0,
invocations 1, 5, 9 and 13, `delay_ns` 10,000,000, `signal_timeout_ns` 30,000,000,000,
`clock_error_ns` 1,000, `control_tolerance_ns` 750,000, device H800, Transformer Engine 2.20.2,
`CUDA_DEVICE_MAX_CONNECTIONS=1`, no excluded run.

Submission through `submit_late_peer.py` only (StepMind Python `RJobBackend`, `i-fengyicheng`
personal authentication, `STEPMIND_BACKEND=rjob`), marker `20261126latepeer01`, executed by the
`ds4-exec` executor under label `cp2-latepeer-1126`. Reader environment: interpreter
`/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=`,
worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, capture at commit
`2715f0f` and reanalysis at the ownership correction.

## Results

### The run itself: PASS on every declared check

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Checkout bound | `2715f0f`, no modified tracked file | as expected, four untracked `execution.json` files only | PASS |
| Dry run | exit 0, GPU 4, H800, no blocker, 1,827 sources, aggregate at most 8 | exit 0, `gpu=4`, `positiveTags[0]=H800`, `blockers=[]`, 1,827 digests, aggregate 4 of 8, 32 CPU and 256 GB, no excluded node | PASS |
| Job phase | `Succeeded` | `exp-1126-130800-906245`, created 05:08:00Z, started 05:09:01Z, finished 05:10:43Z, node `gpu-h800-0083`, queued about one minute | PASS |
| Receipt | `owner_exit_code 0`, `freeze_released true`, `source_hashes_unchanged true`, one replica exit 0 restart 0 | all as expected, `source_count=1827` | PASS |
| Profile inventory | ranks 0 to 3, digest matching the receipt | ranks 0,1,2,3; `plan_sha256` equals the receipt's `matrix_sha256` | PASS |
| Artefacts | four `.nsys-rep`, four SQLite, one NCCL log per rank | 14,681,614 / 14,490,480 / 15,045,477 / 14,700,700 bytes of `.nsys-rep`; 44,761,088 / 43,196,416 / 45,674,496 / 43,970,560 bytes of SQLite; four NCCL logs of 1,590 to 1,692 lines, `NCCL version 2.28.9+cuda13.0`, `Connected all rings` five times each | PASS |
| Worker progress | all four ranks capture, training steps through the plan | `native.log` shows `TARGET_NATIVE_CAPTURE ... 0/1/2/3` and iteration 8 reached | PASS |
| Platform events | no cleanup, preemption or eviction | six events: `Start replica`, `Scheduled`, `Pulled`, `Created`, `Started`, and one `QueueWaiting` warning; `preemptible=no`, queue `codesign-default`, creator `i-fengyicheng` | PASS |

The run consumed 1 minute 44 seconds of GPU time, far under the 5 to 20 minute estimate and well
clear of the platform's idle-utilization thresholds.

### Verdict, after the ownership correction

| rank | selection | reason | matched triples | sham | ranks agree |
| --- | --- | --- | --- | --- | --- |
| 0 | none | `ambiguous completion: no unique grouped Work event` | 2 | not evaluated | false |
| 1 | none | same | 2 | not evaluated | false |
| 2 | none | same | 2 | not evaluated | false |
| 3 | none | same | 2 | not evaluated | false |

`serial_policy_qualified` is `false` on every rank, as this instrument's design requires of every
result. No role price, gap price, link estimate, slowdown, residual or step-time target was produced
or read, so the rule that native timing values stay unread until the simulator's prices are frozen is
intact.

Lead verification, independent of the implementer's report, with the preserved profiles as the only
input: the corrected reader exited 0, its recomputation from the witness alone was byte identical
(verdict output SHA-256 `8cfca0a29611a3d05284d28fd562a29e399a171cf10ba14c9507f25ee77f57f9`, witness
seal `83a02c75de5bef4a919ed1c8cf0d66b54fff2b9720c3f205700e343a4d015a48`), the sealed first-generation
witness still replays to its original output byte for byte, 98 CPU tests passed, and `git diff --check`
was clean with exactly the four declared files modified.

### Two successive diagnoses of the refusal, the first of them wrong

**First diagnosis, refuted.** The initial reading was that each sample contained one kernel whose
`cmd_uid` belonged to a different `cmd_trace`, so the reader's ownership triple
(`launch_tid`, `cmd_uid`, `op`) rejected it. That was wrong in all 48 cases. The disputed kernel's
analyzer `cmd_uid` was **NULL**, not another command's identifier: the shared analyzer gives
`nccl:coalesced` an inferred communication phase with `op=forward_step` and no identifier, and then
uses that phase as the activity's identity. In the raw NVTX ranges the enclosing entered command and
its explicit compute and communication phases all carry the invocation's own identifier.

Joining each kernel to its CUDA API call by process and correlation shows the same mechanism on every
rank: one `ncclDevKernel_SendRecv`, one successful `cuLaunchKernelEx` on the invocation's own issuing
thread, and a host API call wholly inside `invocation → lane → post → group_end` and also enclosed by
`ncclGroupEnd`. It was the only device launch attributed to that group end in each sample, and no
disputed kernel was launched by a neighbouring lane or command. The earlier placement counts had
compared **device execution** against **host** scopes, which is why they looked scattered.

| rank | issuing thread | NCCL stream | group end inside post | post or lane, outside group end | lane only | invocation only | crosses invocation exit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 240 | 35 | 3 | 0 | 5 | 2 | 2 |
| 1 | 226 | 35 | 9 | 0 | 1 | 0 | 2 |
| 2 | 230 | 39 | 4 | 0 | 1 | 4 | 3 |
| 3 | 234 | 39 | 8 | 1 | 0 | 1 | 2 |

**Second diagnosis, verified.** With ownership corrected, all 48 rows resolve and all four roles are
recovered, and the refusal moves to the completion evidence. Each group end contains a successful
`cudaEventRecordWithFlags_v11010` that has **no correlated `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row**.
Ordinary event records are present but name a different event. On rank 0, slot 0, record correlation
`900955` names event `2990` on NCCL stream `35` and the internal wait `900956` consumes it; the
flagged record `900961` has no event row at all, while the actual drain wait `901083` consumes event
`6104` on stream `23`. Searching each entire export by process, device, context and event identifier
finds no recording for that drain event, and the same search fails for **all 48 drain waits and all
48 join waits**.

Observation: the export does not carry the identities needed to tie a drain wait to its recording.
Inference, explicitly not established: nothing here shows that the native runtime failed to record
the event. This is missing profiler evidence.

## Consequences

- No peer hold is established. The simulator has been able to represent both holds since `e7aa5a2`,
  and `delayed_release_policy` will keep refusing to select one until this diagnostic yields a
  verdict. The native ordering remains undecided.
- The raw evidence is intact: the four `.nsys-rep` files and their SQLite exports are preserved on the
  cloud volume and locally at `/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` (227 MB, read-only
  copy).
- **Before any further four-GPU run**, the cheap check is whether a different export of these
  preserved `.nsys-rep` files recovers the flagged record's correlation, event identifier and source
  stream and links it to the drain and join waits on their consuming streams. Whether an exporter can
  do so without another capture is unverified. Neither the peer's post nor the return of the host wait
  can substitute for the missing evidence.
- The reader now carries a versioned source manifest: it accepts the exact first-generation
  reader and extractor digest pair or the current pair, rejects mixed or unknown manifests, and seals
  the actual reader digests separately from the capture-time digests. Sealed first-generation
  witnesses therefore still replay with their original verdicts, which the lead confirmed.

## Verification limits and deviations

- The reader's documented invocation reads `plan.cloud_directory`, which is not mounted on the
  executing host; both the executor's and the lead's results come from the offline `--profiles` path
  that `LATE_PEER.md` records. Plan, receipt and inventory bindings were unchanged by that
  substitution.
- Eleven late-peer source files and the frozen specification were left at mode `0600` by the first
  implementation's umask, so `target_dense_timing_matrix.verify_readable` refused the job until the
  executor ran `chmod a+r` (contents unchanged, `git status` and HEAD unchanged). Two dry-run
  invocations failed at that check before any platform call, so the dry run ran three times rather
  than the one authorized; both failures were environmental and preceded every platform interaction.
  `umask 022` is now recorded as a precondition for worker-side source files.
- One run of one condition set. Nothing here establishes repeatability. The sham condition was never
  evaluated, because the completion ambiguity rejects its rows first.
- An intermediate combined test run showed 96 passes and one source-manifest failure because the
  extractor changed after a fixture had frozen its sources; the fixture digest matched the earlier
  extractor exactly and no other source differed. The final run used fixed sources and passed 98.
