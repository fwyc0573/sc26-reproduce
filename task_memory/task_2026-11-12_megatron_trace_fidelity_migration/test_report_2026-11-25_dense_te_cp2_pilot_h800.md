# Test report: `dense_te_cp2` two-step pilot on H800 — strict replay on the faster hashing code and the first real diagnostic profile

| Date | Change |
| --- | --- |
| 2026-11-25 | First version: strict replay old versus new hashing code (ranks 0 and 3), survey of the first real diagnostic profile. |

## Scope

Ticket 03. The pilot (two native steps, four H800, marker `20261125cp2inputs_pilot2`) is never
promoted to formal evidence. This report records (a) that the tensor-hashing change `0434e9d`
(merged as `701b0ee`) leaves the strict replay exact and how much time it saves on a real worker,
and (b) what the first diagnostic profile of the real case shows. No ticket criterion is ticked.

## Environment

- Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`; replay job at
  `701b0ee`, analysis at `701b0ee` plus the survey wrapper named below.
- Worker: one H800, 8 CPU (cgroup quota 8), 128 GB, image `megatron-h800@sha256:b7072775…`,
  Python 3.12.13, Torch 2.11.0+cu130, `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- Jobs (submitted through Pi `cp2-order-pilot-1125`, StepMind `RJobBackend`, creator
  `i-fengyicheng`): old-code replay `exp-1125-235613-933044`, diagnostic `exp-1126-005937-947964`,
  new-code replay `exp-1126-012439-007796`. Logs and launchers: `/data/ycfeng/tmp/cp2-pilot-20261125/`.

## 1. Strict replay, old versus new hashing code

Command per rank (worker): `python -u tests/integration/megatron_fidelity/target_dense_fake_work.py
--target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory <pilot recording>
--qualification-report <pilot qualification> --output-directory <new cloud directory>/rank$N
--rank $N --case dense_te_cp2 --pilot-steps 2`. Passing condition: `passed true`,
`comparison.exact true` for both steps against the audits recorded by the **old** code, and
`TARGET_DENSE_STRICT_FAKE_PASS <rank> 2`.

| Rank | Code | Step 1 (s) | Step 2 (s) | Exact | Verdict |
| --- | --- | --- | --- | --- | --- |
| 3 | old (`8c77a9e`) | 715.6 | 552.8 | yes | PASS |
| 3 | new (`701b0ee`) | 258.9 | 212.4 | yes | PASS |
| 0 | old | 729.6 | 549.9 | yes | PASS |
| 0 | new | 289.0 | 243.5 | yes | PASS |

Step times are the worker's `elapsed time per iteration`. Loss (11.66216, 11.64531) and gradient
norm (37.687, 39.364) equal the native values in both runs. `_identity_workers()` returned 8 on the
worker. GPU utilization during the new-code replay: average 2.6%, maximum 7% (the replay is still
bound by reading and hashing on the CPU). Cloud output:
`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_pilot2_strict_replay_20261125b`.

Lead's CPU reruns of the change before the merge: identity regression
`tests/unit_tests/profiler/test_work_audit_tensor_identity.py` 15 passed (pinned target on the
path); budget probe exit 0; structural anchor 411.97 ms; 40 focused tests passed.

Inference: a fifteen-step strict replay of one rank takes about 62 to 66 minutes (the forecast
before the GPU run was 37 to 42 minutes; reading the recorded reductions from the cloud volume is
the larger remaining part). This is below the two-hour idle limit; the margin is not large.

## 2. First real diagnostic profile (ranks 0 and 3, step 1 measured after one warm-up step)

Inputs (local copies, checksums equal to the cloud files):
`/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{0,3}/diagnostic.sqlite` and `…/samples/business.json`.

### 2.1 The committed analysis refuses both profiles (FAIL, cause identified)

Command: `CUDA_VISIBLE_DEVICES= python -B tests/integration/megatron_fidelity/context_budget.py
--case dense_te_cp2 --report-only --profile <business.json> <diagnostic.sqlite> --output <fresh>`.

| Refusal | Cause on real data |
| --- | --- |
| `Conflicting launch owners` | The capture labels each native `all_reduce` / `broadcast` with a command it never enters; inside `dp_allreduce` that communication marker is nested in another command's range. |
| `missing launch provenance` | 16 (rank 0) and 19 (rank 3) launches of 1 to 4 µs issued by the training loop on the step thread between commands. |

Both rules came from review finding F002 and were only exercised on synthetic fixtures. The
correction is under review (`codex/review_request_cp2_budget_basis_1125.md`).

### 2.2 Survey with the two refusals counted instead of raised (observation, not acceptance)

Wrapper `/data/ycfeng/tmp/cp2-budgets-accept-1125/real_survey.py` with the candidate
`owner_rule_candidate.patch`; outputs `survey-rank0.json`, `survey-rank3.json` in that directory.

| Quantity | Rank 0 | Rank 3 |
| --- | --- | --- |
| Forward invocations in which the two lanes overlap on the device | 0 of 64 | 0 of 64 |
| Lane-1 work issued while earlier lane-0 work was outstanding | never | never |
| GPU-active time of one forward attention invocation | about 0.032 ms | about 0.032 ms |
| Host wall time of that invocation under `nsys` (median) | 1.77 ms | 1.77 ms |
| GPU-active time of one forward parent | 3.68 ms | about 3.7 ms |
| GPU-active time of one backward parent | 18.5 ms | similar |
| Native timed `forward_step` (ticket 02 capture, four H800) | 51.0 to 53.8 ms | 51.9 to 57.7 ms |
| Native timed `backward_step` | 41.7 to 48.0 ms | 41.3 to 47.4 ms |

Observation: the GPU is busy for about 7% of the native forward command. Inference: prices taken
from GPU-active time, as the budget path does now, cannot reproduce the native command durations
of this case; the two forward lanes run one after the other. Both points are with the reviewer.

> **Correction, 2026-11-26 (review `d682dd8d` finding F006, re-flagged by `b84469c3` finding F007).**
> The 7% figure is **withdrawn** and is not an observation. Its numerator is a one-GPU diagnostic
> replay's forward parent compute union and its denominator is a *separate* four-rank native
> structural capture's forward command span — two clocks, two executions and two scopes — so it is
> not a native duty cycle, and no native host fraction is identified by this table. The 3.68 ms
> forward parent also spans 16 invocations including non-attention work, and the backward parent is
> about five times the forward, so no single forward-derived fraction applies across phases.
> The surviving rows above are the per-invocation device and host medians, which are **separate
> medians over the same 64 invocations**, not a matched pair from one invocation.
> The second sentence's inference about the two lanes is also narrower than written: zero overlap was
> observed in singleton replay against qualified restored data, which does not measure native
> all-rank overlap, so whether the two lanes compose serially natively remains open. The rows are
> preserved as the historical record of what this pilot measured.

## Limits

- Two steps, two ranks, one profile per rank; `nsys` and the diagnostic hooks slow the host
  (forward command 77 ms against 51 to 57 ms native).
- The survey bypasses two refusals and is not an accepted analysis result.
