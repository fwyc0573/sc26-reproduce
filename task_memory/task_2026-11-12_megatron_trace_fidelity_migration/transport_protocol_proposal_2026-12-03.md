# Prospective transport protocol proposal — I004 / Track A

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | User reopened CPU preparation through grilling; new GPU studies and expanded measurement contracts still require their concrete decisions. |
| 2026-12-03 | User selected no additional capture: do not prepare a new transport control; proposal retained as historical investigation only. |
| 2026-12-03 | Recorded one bounded read-only investigation and a prospective control proposal. No existing measurement, criterion, threshold, or approval was changed. |

## User decision

**Updated 2026-12-03:** the user now requires continuous ticket completion and selected **“恢复必要准备”** in the focused grilling question. CPU preparation and verification of the existing host-issued route are authorized. Start with the demonstrated missing complete-path initialization and its direct regression; do not assume this fixes posting variability, polls, sham comparability or reference support. A new GPU study still needs an exact scale/budget decision. A device gate or an expanded control format/reader is not implicitly approved. The concrete preparation is tracked in `transport_preparation_2026-12-03.md` and the current plan.

The earlier **“暂不追加采集”** decision and investigation below remain historical evidence; the ban on CPU preparation is superseded, not the original negative result or measurement requirements. Criterion6 and spending remain unpassed.

## Recommendation and decision boundary

**Do not schedule a new full capture yet.** The smallest evidence-backed producer change is to initialize the **complete measured path**, not only NCCL/Gloo, before the registered schedule. The retained trace directly identifies expensive first-use CUDA library loading in the consumer path that the existing bootstrap never executes. This justifies a startup change; it does **not** establish a fix for retained-wave posting variability, missing negative observations, or directional-reference coverage.

Recommend a single, separately identified **posting-feasibility control** of a warmed, host-issued path as the prerequisite to any full-capture proposal. Its candidate changes are: complete-path initialization; moving the benchmark-only ready-marker submission and completion before the common rendezvous; and a fixed, balanced arrangement of direct and grouped reference conditions. Preserve native `batch_isend_irecv`, parity order, Work identity, consumer semantics, and the current polling budget. The control must show that these changes actually leave observable service after effective posting. If it cannot, stop with the missing observation; do not keep tuning or retry selected waves.

This document proposes that control and its proof obligations. It authorizes neither implementation nor GPU execution. Hardware feasibility cannot be proved by a CPU fixture. A full capture would require separate authorization after the independent control and the measurement-meaning decision below.

## Scope and evidence identity

- A: `/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib`, locally verified HEAD `face20a`.
- C: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- T: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`.
- Authentic archive: `/data/ycfeng/tmp/t05_p2p_h800_1128f`, read-only.
- Governing records read: C/T `requirements.md`, current `plan.md`, `issues.md`, Ticket 05, and recent `progress.md`; A/T `review_track_a_h800_1128f_2026-12-03.md` and `test_report_2026-12-03_p2p_32mib_h800_1128f.md`.
- Producer/reader evidence: A `tests/integration/megatron_fidelity/{cp_p2p_benchmark.py,cp_p2p_protocol.py,cp_p2p_profile.py,analyze_cp_p2p_benchmark.py,evaluate_t05_transport_sensitivity.py,CP_P2P_BENCHMARK.md}` and the capture flags in `run_cp_p2p_benchmark.py`.

The accepted review establishes faithful negative reporting, not a passing transport price. The latest supplied mainline update is that B's repaired `20261203cal02` succeeded on eight H800s and independent CPU extraction is active. No new clock bound is available. That update supersedes older launch-only snapshots for this proposal; B extraction and C/F031 integration remain with their existing owners. Neither assignment was duplicated or its active source inspected.

## What the actual mechanism and measurements establish

### Existing controls are already substantial

`cp_p2p_benchmark.py:123–158,219–274,275–358` already warms an all-reduce, a bidirectional P2P batch and Gloo barrier/broadcast; reserves disjoint physical issuer cores and a separate helper pool; prepares buffers, operation objects, contexts and profile hooks before the barrier; broadcasts a common RAW deadline with a 5 ms lead; and records receipt, spin exit, batch entry/return, eligibility, gather and poll times.

After the spin, however, the issuer still submits `marker.add_(1)`, executes the Python/c10d batch path, enqueues Work wait and consumer gather, proves submission eligibility, and only then polls the exact Work. The initial bootstrap does **not** execute this consumer gather, the complete observation tail, or the complete per-condition sequence. The profile-only baseline calibrates markers, not that missing consumer path. Recommending merely “warm NCCL,” “add affinity,” or “prepare hooks before the barrier” would repeat mechanisms already present.

The analyzer does not equate the deadline, batch entry, or kernel start with exact effective posting. `cp_p2p_profile.py:1147–1234` retains the full prerequisite/submission interval, takes the minimum of valid upper witnesses, and bounds usable release through the verified gather. `cp_p2p_protocol.py:213–260` requires positive service and independent four-pair overlap. These meanings must be preserved.

### Narrow additional observations

Times below are raw differences within one rank/run or one SQLite clock, not comparisons of unrelated executions. The observations supplement, rather than rerun, the accepted analysis.

| Retained witness | Observation | Supported conclusion and limit |
| --- | --- | --- |
| Profile rank 0, wave 0, `consume` | NVTX span 57,238,070 ns; `cuLibraryLoadData` 33,633,814 ns; `cudaLaunchKernel_v7000` 23,389,817 ns. Wave 1 `consume` is 43,580 ns and contains no corresponding library-load call. | Actual first-use library loading and a long launch call occur inside the uninitialized consumer path. This is a concrete startup mechanism, not an inferred OS fault. It does not explain the separate minimal-mode deadline miss. |
| Profile rank 2, wave 30, `consume` | NVTX span 57,040,238 ns; library load 33,407,806 ns; launch call 23,352,416 ns. Wave 31 `consume` is 43,965 ns. | The same uninitialized path appears on another rank's first active condition. Complete-path initialization is justified beyond rank 0 alone. |
| Profile rank 2, wave 30, held calibration | RAW bracket width 1,453,234 ns; `cudaDeviceSynchronize` duration 1,216,883 ns; exported upper held slack 1,356,629 ns. Rank 2 post upper is 1,430,984 ns after its spin exit. | Broad calibration enclosure is an observed contributor to the failed positive-service proof. The reason that fence took so long is not identified. Removing library loading alone is not proved to remove this uncertainty. |
| Profile waves 366 / 367 | All-rank spin-exit spreads are only 107 / 78 ns. On the late rank (6 / 2), span-start to batch-entry is 122,547 / 123,955 ns and batch call duration is 217,003 / 223,490 ns; many other ranks are near 20–30 / 90–110 microseconds. | Divergence occurs after aligned spin exits, both before and inside the batch. Moving only the ready marker cannot guarantee alignment inside c10d/NCCL. |
| Profile wave 372, rank 1 | Spin-exit spread across ranks is 62 ns. Rank 1 span-to-batch is 544,139 ns and batch duration 1,331,286 ns. Its `ready` NVTX span is 401,873 ns, including a 205,048 ns launch API. | This is not just a missed common deadline. The trace locates delayed work but does not identify CPU descheduling, contention, Python overhead, or driver behavior as the cause. |
| Profile wave 374, rank 0 | Spin is 2,558,514 ns late; all-rank spin spread is 2,558,490 ns. | There is also a genuine pre-issue timing failure, distinct from post-spin divergence. |
| Minimal wave 351, rank 3 | First Work poll is true, 421,684 ns after the later pair eligibility; batch-return to gather-enqueued is 438,835 ns. | Polling begins after completion is already observed. Additional tail polls cannot recover an earlier negative. |
| Minimal wave 232, receiving rank 1 | All 16 polls are negative, but the last is 788,889 ns before the later pair eligibility. | A full poll budget does not establish service after both posts. A longer budget alone would not address first-true observations or posting spread. |

These selected observations locate mechanisms; they are not new population estimates. The capture explicitly uses `--trace=cuda,nvtx --sample=none --cpuctxsw=none` (`run_cp_p2p_benchmark.py:145–151`). Consequently no scheduler trace identifies the cause of the host gaps. Missing observations, if causal diagnosis becomes necessary, are the issuer/helper on-CPU versus off-CPU intervals and call-stack attribution across the delayed ready/batch segments. The minimal wave-0 record also lacks timed barrier entry/return and broadcast entry/return, so it cannot distinguish delayed deadline distribution from descheduling after distribution.

## Failure families, B-clock relevance, and independent proof

| Failure family and preserved result | Can fresh B clock results affect it? | Required control/reference before a full capture |
| --- | --- | --- |
| **Startup/completeness:** 675/675 attempted waves per mode; warmups 0 and 30 incomplete. All eight minimal wave-0 receipts are 44,279,483–44,331,257 ns after the deadline. Wave-30 guaranteed service difference is −870,912 ns. Retained isolated A 240/240 and C 120/120 admit. | **No** for RAW deadline receipts. **Potentially informative, not transferable**, for A's calibrated device intervals. A uses its own marker-add, fenced, per-wave train/held clock mapping; a B scalar cannot replace it. | Fixed complete-path initialization in both modes; timed exact rendezvous path; valid A baseline and per-wave training/held calibration after startup. Keep all five registered warmups and their failures. A missed deadline or nonpositive bound must remain a failure, never trigger local rescheduling. |
| **Effective posts/profile simultaneity:** 8/9 cells; B rep1/orientation1 is 6/10 against 8/10. Four failures have release margins −25,796, −34,235, −1,562,826 and −2,461,912 ns. | A justified A-specific clock improvement could change uncertain intersections. B cannot remove observed host delays, and no new A outcome follows from B's success. | Demonstrate the measured release-to-effective-post intervals, not only spin alignment: unchanged 250,000 ns spread cap, latest post upper strictly before earliest release lower, and a common calibrated device interior. Isolate ready-marker preparation from the still-variable batch path. |
| **Clean service/concurrency:** two A and four B directional keys have zero lower bounds. Clean concurrency resolves only 50/54 admitted B and 27/29 admitted D waves. | **No direct effect:** these failures use same-run RAW host witnesses. | For positive directed lower bounds, a receiver's negative query must occur after the later pair eligibility. For B/D, every rank must have a negative and `min(negative) > max(eligible)`, with the unchanged spread rule. Observe an actual post-eligibility negative; do not infer one from a pre-release gate, a later true poll, or profiler overlap. |
| **Probe/sham comparability:** 7/48 cells; 214/288 valid warm rank-pairs. All 41 failed cells lack six valid pairs, so their median is null. All 1,440 retained rank observations pass the separate coverage check, which does not fill missing pairs. | **No:** path, spread and partner-arrival-lag comparisons are RAW. This is not a measured global overhead above 25 microseconds. | Preserve six eligible warm pairs per cell, same eligibility path, spread/lag differences no more than 25,000 ns, B/D arm spread no more than 250,000 ns, median absolute delta no more than 25,000 ns, and retained exposure coverage. Qualify actual timing comparability, not merely identical code or equal sample counts. |
| **Directional references/skew:** 14/15 cells; D rep2 is 5/10 against 8/10. C matches 118/120, D 25/30. Ten unsupported wave–pair entries span seven retained waves. | Only a valid A-specific clock treatment could affect calibrated skew intervals. It cannot manufacture the missing directional population or make a rejected D wave admitted. | Independently characterize effective signed-skew support in both directions, per actual pair and A-versus-B traffic. Freeze reference ordering/settings before capture; retain every trial. Both direct directions and the grouped interval need a common witness under the unchanged 250,000 ns rule. Any remaining tail needs independently measured and reviewed traffic-specific coverage, not a fitted residual from the unsupported acceptance observations. |
| **Spending:** evaluator keeps 225 attempted grouped diagnostics; width is `null`/`unknown`; 0.39 ms is extrapolated. | B may eventually support part of independently reviewed clock/regime/lane evidence. Calibration alone supplies neither A transport nor all spending axes. | Still require qualified transport, deterministic capture release, and independent approved `device_ms`, `issue_ms`, `post_lag_ms`, `lane_regimes`, and `traffic_residual_ms`. No graph sensitivity, consumer advance, or critical-path delta is established here. |

For the directional gap specifically, C waves 605 and 637 lack both A directions over signed-skew intervals [−417,493, −309,101] and [−366,642, −267,624] ns. D waves 667–670 for pair [4,5] lack source-5 B support: the 25 admitted source-5 references end at at most 55,971 ns, below even the smallest grouped lower endpoint, 56,539 ns. D wave 666 contributes four entries because the four-pair traffic itself was rejected, even where a pair had compatible references. An approved tail bound cannot repair the 5/10 floor, the 6/10 simultaneity floor, incomplete warmups, or clean concurrency.

## One concrete next-action proposal

### 1. Freeze a small prospective control specification, not a full retry

Use the existing host-issued measurement meaning: **service from the later of the two effective posts to usable release**, once per directed transfer; C/D remain grouped release observations. State explicitly that the intended regime is a warmed transport/observation path, not process startup.

The minimum candidate is:

1. **Initialize the missing path completely.** Before any registered warmup, execute a fixed, prospectively enumerated bootstrap covering every rank, both direct orientations, bidirectional order, exact buffer/gather shape and consumer stream, Work wait/query and no-poll paths, RAW rendezvous, and profile marker/calibration path where applicable. Retain bootstrap diagnostics separately. No “repeat until stable,” discarded attempts, or reclassification of old wave 0/30. The enumeration and count must be fixed before submission.
2. **Make local readiness precede deadline release.** Prepare and complete the benchmark-only ready marker before rendezvous, with a recorded completion witness. Then the post-deadline path begins with the already-built batch call. Keep an explicit join from that ready witness into the PG prerequisite proof. This removes a measured variable launch from the release-to-batch path; it does not remove batch-internal variability. It is a prospective producer/reader contract change, not permission to edit the accepted capture or substitute a deadline for a post timestamp.
3. **Keep the current polling experiment initially.** Do not increase 16 polls / 160 microseconds / at least 10-microsecond spacing or move a serial polling loop before the consumer: that would delay the consumer by construction. The warmed control must establish the required negative-after-eligibility witnesses and matched six-pair sham comparisons with this budget. If first-true or early exhaustion remains, the missing observation is explicit and this candidate has failed its purpose. A concurrent pre-armed observer would then be a separate instrument choice requiring its own Work handoff, scheduling and sham-perturbation proof, not an already justified fix.
4. **Bring the full reference conditions together prospectively.** Instead of all A, then B, then C, then D within each repetition, place each pair's complete A-orientation-0 / A-orientation-1 / C blocks together, and the complete B-orientation-0 / B-orientation-1 / D blocks together; balance block order prospectively. Preserve each condition's warm-pair identities, ten retained trials and three repetitions. This reduces separation in time without selecting outcomes. It is only a hypothesis about temporal variation: grouped versus direct parity/operation-count differences can still produce different effective skew.

The control must measure the actual signed-skew envelopes under this arrangement. If they still do not overlap in both directions, a future reference design needs **fixed signed-post-offset settings** independently validated against effective posts, not guessed from the host deadline. The existing evidence does not identify offset values that will work. Do not invent them, broaden matching, or pool a new panel into the old reference population. Deliberately staggered traffic must be named and scoped as such; it is not an interchangeable estimate of naturally occurring traffic.

### 2. Separate CPU pre-submission proof from hardware feasibility

Before requesting any control allocation, the owner should present a source-level schedule and event-order accounting that demonstrates:

- Bootstrap and control are separately identified; a future full acquisition still has **675 attempted waves per mode**, five warmups plus ten retained trials per condition, three repetitions, unchanged cell identities and original denominators. Reordering is registered, not applied retrospectively.
- No benchmark-preparation allocation, hook setup or benchmark-only ready launch remains after the release point; the normal Python/c10d/NCCL batch path remains visible, including any internal allocations, and is not claimed jitter-free.
- The actual Work, prerequisite and consumer chain stays identifiable; bootstrap does not contaminate the isolated measurement window; polling and sham differ only by the specified observation; every failure is retained.
- The prospective reference inventory includes both directions for all four real pairs and does not borrow B references for A or vice versa. No new floor, error cap, clock allowance, approval, or fitted offset is smuggled into the plan.

CPU inspection can establish those properties, **not** effective-post alignment or observer overhead. Before considering a **full** capture, a separately authorized, fixed-size eight-rank control must independently demonstrate the already-required post/release, calibration, negative-poll, six-pair sham, and directional-support properties. This is feasibility evidence only: it does not replace the full capture's own warm controls, retained-exposure checks, reference population, or cell floors. All four pairs are necessary to test contention; a two-rank control cannot qualify B/D. Its duration and resource request must be fixed by the eventual control plan, not estimated as a measured cost here. No such study is submitted by this proposal.

A failed control is a stop result. It is not a license to tune offsets, extend warmup until good samples appear, retry selected waves, reopen A's accepted reporting review, or run another unchanged full schedule.

## Measurement-meaning decision requiring the user

| Option | Meaning and practical cost | Recommendation |
| --- | --- | --- |
| **Preserve warmed host-issued service** with the minimum candidate above | Keeps the present effective-post-to-usable-release quantity and native batch path. Adds complete startup preparation and one bounded independent hardware feasibility study if separately authorized. It may still fail because batch-internal variability is unresolved. Moving readiness earlier conditions the experiment on an idle, ready caller stream; it supplies no native training post-lag bound. | **Preferred.** It addresses a directly observed startup mechanism without replacing native submission semantics. Proceed only to specification/decision, not a full capture. |
| **Pre-enqueue behind an independently released device gate** | Could decouple release timing from host launch variability, but measures already-queued gated execution. NCCL kernels may already be resident or waiting; that is not automatically the same service regime as native host-issued batches. Requires a new gate/clock/ownership proof, independent issuer-to-effective-post and traffic/lane controls, and a new perturbation/reference experiment. A negative before gate release says nothing about positive service after the later effective post. | Requires explicit user choice of the changed measurement meaning. Do not introduce a gate, CUDA graph, or persistent issuing mechanism as a transparent repair. There is no retained experiment proving this option sufficient. |
| **Retain the unresolved result without further capture** | No additional GPU cost; no qualified transport price or spending authorization. Existing negative evidence remains useful and downstream limitations remain explicit. | Valid if the additional feasibility cost is not justified. It does not close Criterion 6. |

A separately gated service estimate could be useful only if the simulator separately accounts for the missing submission/post-lag behavior and independently validates applicability to the real traffic. It cannot replace that behavior by a zero delay or by reusing the failed acquisition's median. This is why the gate option is a user decision rather than a routine implementation detail.

## Inspection method and limits

No analyzer or evaluator was rerun, no project module was executed, and no tests or mutation cases were created. Two bounded Python standard-library inspections read selected existing JSON records and existing SQLite rows. Both successful commands used:

```sh
timeout 60s systemd-run --user --scope -p MemoryMax=30G /usr/bin/python3 -B - <<'PY'
# Read only the selected existing JSON records or SQLite rows described below.
PY
```

Environment: Python 3.10.6, SQLite 3.37.2. An initial invocation with the executable name `python` failed before executing the inspection because that executable was absent; using `/usr/bin/python3` resolved command selection without installation. No scratch script was written.

JSON inputs were A/T `t05_p2p_analysis_h800_1128f.json` (selected profile waves 0,30,366,367,372,374,584; selected minimal waves 232,262,351,595,381,219) and archive `profile-0.json`, `profile-2.json` (waves 0–2 and 30–32). Arithmetic was limited to recorded host timestamp differences, post-witness selection and calibration bracket widths. No JSON was changed or reserialized to disk.

SQLite connections were opened as `file:<archive>/rankN.sqlite?mode=ro&immutable=1`. The queries were:

```sql
SELECT n.start,n.end,n.globalTid
FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
WHERE coalesce(n.text,s.value)=?;

SELECT r.start,r.end,s.value
FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON s.id=r.nameId
WHERE r.globalTid=? AND r.start>=? AND r.end<=?
ORDER BY r.start;
```

The first query selected exact `t05:<rank>:<wave>:<role>` labels: rank 0 waves 0/1 and rank 2 waves 30/31, roles `consume`, `held`, `cal1`; rank 1 wave 372, roles `ready`, `issue.send`, `group_end`. The second used each returned thread and scope bounds. Reported API durations are `end-start`; they locate latency, not its scheduler or driver root cause. No full-table analysis, database integrity sweep, new export, synthetic database, network, platform, authentication, SSH, package installation or Git mutation was performed. C integration source and approval registries were untouched.

## Bounded investigation checkpoint — check-progress

### 1. Planned work status

**Summary: PASS 3 | BLOCKED/FAILED/SKIPPED 0 | TODO 0.** These statuses concern this investigation only, not Ticket 05 acceptance.

| Subtask | Status | Evidence |
| --- | --- | --- |
| Read current scope and accepted negative result | PASS | C governing records and A published report/review inspected. |
| Locate observed producer mechanisms and missing observations | PASS | Exact A source plus narrowly selected retained JSON/SQLite observations; no new experiment. |
| Deliver one prospective proposal with decision and stop boundaries | PASS | This document; no code change or execution authorization. |

### 2. Drift detection

**Verdict: no drift in this bounded investigation.** Window: this assignment only. Frontier: the I004 prospective protocol decision; B calibration extraction and C integration remain independent owned work.

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | No harness, fixture, test or analyzer extension. |
| D2 Retry loop | CLEAR | No acquisition or speculative fix cycle; one executable-path correction only. |
| D3 Side work | CLEAR | Inspections address named I004 failures. |
| D4 Stalled parallel frontier | CLEAR | B/C assignments were preserved, not duplicated or made dependencies of this analysis. |
| D5 Scope growth | CLEAR | One requested proposal; accepted A evidence not reopened. |
| D6 Analysis sprawl | CLEAR | Investigation stops after the concrete startup witness and protocol proposal. |
| D7 Off-route work | CLEAR | Read-only evidence use and the sole permitted durable write. |

**Document checks S1–S6:** no new scope-relevant dependency, ownership, reachability, boundedness, current-decision or task-slicing defect identified. Dated B launch snapshots are superseded by the supplied success/extraction update, not used as a blocker. No lead record requires an edit from this investigator. **Attribution:** none.

### 3. Route correction

**Branch A: leave governing records unchanged.** No drift behavior requires correction. Return this proposal for the host-issued-versus-gated measurement-meaning decision. Any subsequent specification, implementation or hardware control belongs to separately assigned work; the full-capture gate remains unmet. Stop this investigation now.

### 4. Three points requiring attention

1. Complete-path initialization has a direct retained first-use library-loading witness; successful effective-post control does not.
2. B's clock result cannot repair RAW posting/poll/sham failures or create missing directional references; no new bound is assumed.
3. Ticket 05 remains 5/9, with Criteria 2/6/7/9 open and C5 accepted. This analysis closes no criterion, changes no threshold and authorizes no GPU retry.
