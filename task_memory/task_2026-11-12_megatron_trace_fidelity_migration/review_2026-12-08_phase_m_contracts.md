# Phase M source and release contract review — 2026-12-08

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Recorded the independent rank 0 strict spending-decision review attempt and its limits. |
| 2026-12-08 | Disposed the completed AGY review of the four captures and ten CPU simulations. |
| 2026-12-08 | Recorded rank-0 milestone review timeout, partial response, independent evidence and release disposition. |
| 2026-12-08 | Recorded the separate replacement-batch decision review outcome and executor verification. |
| 2026-12-08 | Recorded the separate Dense fit budget review timeout and the executor’s rank-0-only recommendation. |
| 2026-12-08 | Reconciled lead review, independent audit, the AGY timeout and verified corrections before selective publication. |

## Scope and requirements

Starting code revision15178550efedf7c43a87f48d77ceef9b6eb0fba0; b1cefdc subsequently published documentation/evidence only. Review covers the current Phase M source-closure and allocation worker/host boundary, Qwen native/qualification/fake lifecycle, their fixtures, and the touched full-profile release. Requirements, authoritative plan and Tickets09–12 are the acceptance context. The21candidate code/test paths are recorded by the resulting commits; CP owner/callers and mutable approval registries are excluded from those commits.

Phase M remains CP-disabled on core_v0.20.0/685fb8bd970185e9ac3283fe32a5d6667bf4b268. CPU contract PASS never satisfies all-rank5/10/3, compute5% or simulated-step10% acceptance. Original failed receipts are preserved. No CC invocation is allowed or performed.

## Reviewers and findings

- **Lead independent inspection:** inspected the staged source/worker/release diffs and affected real producer schemas. The final source gate refuses empty/missing target manifests, stale immutable bytes, newly reachable omitted dependencies and incomplete harness refreezes. A full current path-to-digest map is required for a changed harness; approval registries remain admission records outside execution pins. Historical missing CP evidence remains a failure.
- **Hilbert independent audit:** confirmed and fixed empty Qwen execution manifests, duplicate/missing/out-of-range rank identities, and test module leakage. Native world size must be a positive integer and rank IDs exactly0..world_size-1. Changes are submit_target_qwen_native_work.py and test_qwen_release_lifecycle.py; lifecycle followed by operand submission18PASS.
- **P1, full-profile release, lead and Hilbert:** the touched release code emitted source_mount_verified/image_verified without reading live spec. Fixed by checking live image, expected_nfs and cloud mount before worker business validation and success evidence. Focused fault injection and manifest checks5PASS; removing each required spec field leaves the receipt unreleased and writes the real release error.
- **Allocation fixture diagnosis:** first complete current run57PASS/5FAIL. The Dense non-overlap fixture incorrectly replaced its real qualifier's one-file source manifest with a full closure. Restore its actual producer shape; keep complete recursive pins for cases that invoke the closure contract. Negative tests now match the actual earliest refusal while preserving no-plan/no-rewrite assertions. Affected7PASS; the final complete suite passed62/62 in197.49s, as recorded in the test report. Production validation was not relaxed.
- **Worker/host boundary:** the worker validates actual cloud artifacts and publishes digest/size/semantic facts tied to plan, report and observation journal. Host release consumes that shared summary rather than opening worker-only raw paths. Negative checks retain freeze_released=false on invalid content or failed terminal evidence. This is a software contract; old successful GPU children have not been rerun to repair host readback.

## AGY execution and limits

Requested reviewer: /home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print <prompt>, invoked from the delivery worktree with an explicit read-only scope, task context, staged/unstaged/untracked Phase M paths and Chinese findings contract. The original command had a CLI syntax failure (flag needs an argument:-print); the corrected invocation then raised subprocess.TimeoutExpired after900seconds. Its last output says it inspected the target paths/diff and was waiting for task-108 short CPU/import checks. No final findings report or approval returned. The invocation was not automatically retried and the model was not changed.

The exact prompt remains /data/ycfeng/tmp/phase-m-contract-review-20261208/prompt.md. Selected original stdout is validation_2026-12-08_phase_m/agy_incomplete.log. These observations do not establish AGY agreement, completed AGY tests, or unanimous approval. The previously accepted two-phase plan is unchanged.

## Verification and disposition

See test_report_2026-12-08_phase_m_contracts.md for exact commands and observations, including known historical/CP fixture failures. Source/worker/lifecycle software changes may be selectively published after their affected checks pass. No formal timing/numerical result, allocation bound, MG source freeze or CP acquisition is admitted by this review. CP owner-binding draft remains a separate CPU-contract change.


Published code: ee6271d (source/worker boundary),758f7a5 (Qwen lifecycle),df7ce91 (full-profile release). Exact remote readback matches df7ce91629109126c2e156b13f65d69f3e810b99. This publication closes the software findings above; no whole-ticket or formal fidelity completion is asserted.

## Independent Dense spending decision review

The single independent AGY spending review (`/home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print`, 420-second limit, working directory `phase-m-dense-fit-release`) ended with exit 124; the full output was `error: interrupted`. No verdict or findings were returned, and the request was not resubmitted. Its scope was the sequencing decision only; no runtime error was referred to AGY. The completed independent CPU readiness review at `$SCRATCH/agy-final-delta.log` covers the earlier input milestone only.

The executor recommends **requesting rank 0 only**. This is a spending proposal, not approval: one `codesign` H800, 8 CPUs, 128000 MiB RAM, one attempt, up to 105 minutes from first observed Running (105 GPU-minutes, 840 CPU-minutes) and 16 GiB of observed cloud output. Both modes must run 5 warmup and 10 measured steps; require `Succeeded`, exit 0, zero restarts, an independently reopened host receipt and all seven original artifact digests. Count the entire marker including root-level NCCL logs. Request a stop via `rjob_stop.sh` at either observed cap or if tracking fails; polling or stop latency can overshoot. Report actual elapsed time, bytes and failed evidence and do not retry. **Stop after rank 0 even if it succeeds.** Further ranks need a new user decision.

The four-rank alternative (rank 0 then, conditionally, ranks 1–3; up to 3 concurrent, 420 GPU-minutes, 3,360 CPU-minutes, 64 GiB) was considered but is not the current request. Historical single-mode output and time do not establish the new two-mode costs. Rank-1 strict, Qwen observation, all-rank simulator admission and formal measurements are separate.

Evidence supplied: the five original plans in `$SCRATCH/fit-executor/budget-input/`, their canonical hashes, SDK and cloud receipts, and both historical storage/time inventories. No inspection is attributed to the reviewer without a returned report. Exact call and raw exit/output: `$SCRATCH/fit-executor/{request-spending-review.py,spending-review.txt,agy-spending.exit,agy-spending.log}`; `$SCRATCH=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT`. See `target_dense_gpu_proposal_20261208host1.json` for the executor’s checked inputs and final requested plan.

## One additional submission and common-marker decision

AGY (`gemini-4-carbon-medium`, read-only plan mode) was asked exclusively whether an additional rank-0 request and rebinding the three unused rank plans under one marker preserves the authorization and accounting boundary. No runtime RCA or logs were requested. The designated inputs were the four-row `replacement-proposal.json`, the last budget decisions in `requirements.md`/`plan.md`, Ticket 09, and `prepare_target_dense_timing.py` (`prepare_plan`, `released_fit`, `admit`). The call from the frozen Dense checkout was `timeout 210s /home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print <prompt>` (the prompt is passed as a single argument). It returned 124 and `error: interrupted`; no report, inspections or endorsement can be attributed to AGY. It was not resubmitted. Exact prompt/output/exit in `/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/fit-run/{replacement-decision-review.txt,agy-marker-decision.log,agy-marker-decision.exit}`.

Executor findings: `admit()` requires all four `released_fit()` calls to accept the same marker, and each rank owner must match that marker and its exact plan path. The exclusive old attempt was consumed even though the worker did not start. Four newly generated proposals equal the four prior ones after marker substitution only; none is approved or reserved. The replacement asks for one additional rank-0 attempt (105 GPU-min, 840 CPU-min, 16 GiB), while retaining one attempt apiece for the other three. If all five reservations were charged to their maxima, the total would be 525 GPU-min / 4,200 CPU-min / 80 GiB, not the actual use. No formal validation or other GPU unit follows from this choice.

## Released Dense rank 0 and activation of the three remaining fits

Independent reviewer: `agy-review`, Gemini 4 Carbon Medium, read-only plan mode for 240 seconds. Scope: the verified `20261208host1fitb` rank-0 release JSON; replacement proposal; effective final requirements and plan; Ticket 09; `prepare_target_dense_timing.py`. No runtime errors or platform/log investigations were submitted. The report began with a PASS specifically for the rank-0 capture/simulator-preparation milestone, then was interrupted mid-sentence (exit 124). No complete findings, recommendation to spend, or independent signoff on ranks 1–3 is asserted. Prompt/output/exit: `$B/milestone-review.txt`, `$B/milestone-agy.log`, `$B/milestone-agy.exit` in the execution scratch cited in the test report.

Executor disposition: the actual original `released_fit` check, personal platform UID and replica, zero exit/restarts, both 5+10 captures, 7/7 original digests, 1,766 source pins, 1,955 s container time and 25,992,722 bytes meet every rank-0 gate. Rechecked canonical hashes and source equality on all four plans. The effective replacement authorization in `requirements.md` covers the three unused comparable fits; the older proposal records the prior approval state. Registered exactly one submission per remaining rank in `97998f4`; their individual live admissions still apply. No strict diagnostic, Qwen probe, formal matrix or numerical accuracy result follows.

## Four Dense captures and mounted CPU preparation — completed milestone

AGY (`gemini-4-carbon-medium`, read-only `--mode plan --print`) returned 0 on `cc4f0ce35c90ca54b663f458d3b96a88101cbf14`. It reviewed the nine local JSON files (four rank verifications, Dense preparation, admission, consumer, profile devices and aggregate result) and the final relevant portions of requirements, plan, Ticket 09 and the execution report. Its PASS covers only capture and simulator preparation. The review did not access the platform or cloud and did not independently export the original Nsight profiles. The exact prompt, response, raw-output digest and completion receipt are in `validation_2026-12-08_phase_m/20261208host1fitb_milestone_review.json`. The earlier partial rank-0 review remains partial. No CC review was invoked.

Executor disposition: accept the milestone verdict; no code or production artifact changes requested. Independently rehashed the 1,766 local source files and 13 preparation inputs. All 28 capture paths and digests agree across the four releases and the preparation record. Each of the ten cloud simulation readbacks has all four ranks, no pending work and an exact match between max finish minus min start and its prediction. The four GPU profiles have different device UUIDs, kernel device ID 0 on their respective workers, and model NVIDIA H800. The profile digest and original job receipt establish job ownership; the hardware table alone does not contain the RJob UID.

One review wording correction: eight of the nine top-level JSON files contain `formal_accuracy_passed: false`. The ninth (the profile devices report) only records devices and has no accuracy field. All recorded accuracy flags are false; all ten native values and errors are null. This correction is to the review, with no change to the measurements or acceptance criteria. Ticket 09/10, MG (Ticket 12) and Phase C remain open.

## Decision only: first Dense rank 0 strict allocation

Reviewer: AGY CLI, `gemini-4-carbon-medium`, read-only plan mode. Scope supplied: the exact `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_{proposal,plan_proposed}.json`, prior fit scope/results, requirements, plan and Tickets 09/10/12. No runtime-error analysis was requested. From the delivery checkout: `timeout 230s /home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print "$(cat "$S/decision.txt")"`, with `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0`. **Exit 124**, stderr `error: interrupted`, empty stdout; no independent findings, inspected paths or verified recommendations can be attributed to AGY. No retry or model switch.

Executor disposition: the archived fit authorization excluded strict; four fits are complete. Matching card/time limits do not change the distinct command. The verified strict proposal covers one cold rank 0 observation only. Current SDK and cloud inputs passed; the real gate refused it for lack of an exact approved budget. Request that one decision, preserve the refusal and keep formal numerical acceptance open. The Qwen fixture was diagnosed and verified locally, outside the AGY scope.
