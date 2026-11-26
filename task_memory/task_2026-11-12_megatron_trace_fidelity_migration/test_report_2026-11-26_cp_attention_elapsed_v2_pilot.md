# Test report: the observer v2 pilot refuses host-side per-call attention elapsed measurement

Date: 2026-11-26. Case `dense_te_cp2` (world 4, TP 1 / PP 2 / CP 2, `p2p`, BF16, Transformer Engine
2.20.2, sequence length 256, 32 layers, hidden 4096, 4 microbatches, H800,
`CUDA_DEVICE_MAX_CONNECTIONS=1`). Protocol `cp-attention-elapsed-v2`.

Revised 2026-11-26 after independent review `738ae214-ddda-47fc-bbaa-a678efb6e079`, which recomputed
this pilot's statistics from the sealed files and found four numbers in the first version of this
report wrong and two claims over-stated. The corrections are carried in place; section "Corrections
to the first version of this report" lists exactly what changed, so the earlier figures are not
silently replaced. The refusal itself is unchanged, and the reviewer reproduced the archived verdict
byte for byte.

## Question and outcome

The pilot asked whether the v2 observer can measure the elapsed time of each context-parallel
attention invocation faithfully enough to price the simulator's attention budget. Its pre-declared
gate was, per rank and phase, a median `abs((measured − control)/control) ≤ 0.02` with every
individual pair `≤ 0.05`.

**Outcome: `refused`.** Reader exit 1, `freeze=false`, 5,628 refusal reasons. The decisive finding is
not the instrument's overhead but that **the comparison's own uninstrumented control fails the
gate**: seven of eight marker-free strata, in which neither side of the comparison carries the
attention observer, exceed it. The gate was set about an order of magnitude below the run-to-run
spread of the quantity the reader actually compares.

This is a trustworthy negative result. Both jobs reached `Succeeded` with no preemption or eviction
and zero Kubernetes events, all 58 of 58 receipts are present and self-consistent, and the source
digests were stable throughout. Nothing was relaxed to produce a verdict.

## Execution

Two single-H800 jobs, one per rank, on different nodes, submitted through StepMind Python
`RJobBackend` as `i-fengyicheng`, non-preemptible, pinned image
`hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.

| | rank 0 | rank 3 |
| --- | --- | --- |
| job | `exp-1126-164104-566510` | `exp-1126-163328-874239` |
| node | `gpu-h800-0178` | `gpu-h800-0108` |
| slots completed | 29 of 29 | 29 of 29 |
| terminal phase | `Succeeded` 10:11:33Z | `Succeeded` 10:14:06Z |
| preemptible | no | no |
| Kubernetes events | 0 | 0 |

29 launches per rank: 12 marker-free, 2 installed, 2 host-only, 4 selective, 9 placement. Plan SHA-256
`cb2632e0eb1f00d77c6a5abf1c1fdf41d122a67c8976df4f27f47a25856571e2`; verdict SHA-256
`7cbfc333dc43407607c04d8c7c2d6ded8fa504fa5dc671da8e2924d998a85ce3`. Totals: 58 runs, 20 pairs,
**40 strata** (each pair contributes a forward and a backward stratum), 32,768 placement comparisons.

Rank 0 was submitted excluding rank 3's node, serialized as a `metadata.name NotIn` term in every
required `nodeSelectorTerm`, and the exclusion was asserted to have taken effect.

The operand admission probe, which was a hard stop-gate before any GPU submission, passed from the
merged simulator checkout: exit 0, `passed: true`, 60 rank-steps in each of four modes, 11,520 blocks,
40 expected refusals. This confirmed the branch-consolidation diagnosis.

## Finding 1: the comparison's own uninstrumented control fails the gate

Marker-free strata, where neither side carries the attention observer. The quantity compared is the
forward or backward **CMD duration**, inclusive of the context exchanges and any waits inside it, not
an isolated attention call. Individual cell values span **40.84 to 78.33 ms**. Expected: median and
maximum both inside 0.02 / 0.05. Actual:

| rank | pair | phase | median abs rel | max abs rel | PASS/FAIL | relative difference of the means |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | forward | 0.0181 | 0.0640 | FAIL | +1.9% |
| 0 | 0 | backward | 0.0116 | 0.1541 | FAIL | −3.9% |
| 0 | 1 | forward | 0.0280 | 0.0649 | FAIL | +2.7% |
| 0 | 1 | backward | 0.0149 | 0.2526 | FAIL | −7.5% |
| 3 | 0 | forward | 0.0285 | 0.0319 | FAIL | +2.7% |
| 3 | 0 | backward | 0.0633 | 0.5245 | FAIL | +17.5% |
| 3 | 1 | forward | 0.0132 | 0.2943 | FAIL | −8.6% |
| 3 | 1 | backward | 0.0084 | 0.0103 | **PASS** | −0.1% |

The reader's aggregate reason is `control/control noise exceeds budget`. **One of the pilot's forty
strata passed**, and it is this one.

The shape of the failure matters for what to do next. Median per-cell agreement is 0.8% to 6.3%,
which is at or just outside the 2% requirement, while individual cells disagree by up to 52%. So the
distribution is tight in the middle with rare large excursions, and it is the `≤ 0.05` per-pair
condition that those excursions break.

**Averaging does not rescue it, because each stratum holds only 4 cells** (the pilot records one step
by four microbatches). The relative difference of the means, computed by the lead from
`verdict.json`, ranges over −8.6% to +17.5% — no better than the per-cell medians, and dominated by
single outlier cells. Rank 3 pair 0 backward is the clearest instance: median 0.063 but one cell at
0.524, which alone moves the mean by +17.5%.

**What this does and does not establish.** It establishes that this gate cannot be met for this
quantity, in this experiment, with these four-cell strata: the eight designated control/control
strata come from only four launches per rank, and the four cells of a stratum are four microbatches
of one measured step rather than four independent launches. It does **not** establish an intrinsic
per-call noise floor for attention, because the compared quantity is a whole phase inclusive of
exchanges and waits, and because "marker-free" means without the attention observer, not with
tracing off.

## Finding 2: the marker cost is large, systematic and not a single factor

Every instrumented pair measures longer than its control. Medians by placement:

| placement | rank 0 forward | rank 0 backward | rank 3 forward | rank 3 backward |
| --- | --- | --- | --- | --- |
| installed | 0.143 to 0.219 | 0.256 to 0.299 | 0.137 to 0.143 | 0.185 to 0.189 |
| host-only | 0.168 to 0.215 | 0.319 to 0.398 | 0.232 to 0.264 | 0.269 to 0.282 |
| selective | 0.240 to 0.278 | 0.361 to 0.436 | 0.220 to 0.246 | 0.279 to 0.328 |

Three observations. The sign is always positive, so this is overhead rather than noise. The
magnitude, 13.7% to 43.6%, is the same order as the v1 instrument's, so the v2 redesign did not
reduce perturbation. And the magnitude varies by rank, phase and placement over roughly a threefold
range, so it is not a candidate for a correction factor — quite apart from this project not
permitting an arbitrary scaling factor.

All 32 instrumented strata fail. More repetitions would estimate this bias more precisely; they
would not remove it.

## Finding 3: the structural sub-gates miss by one to two orders of magnitude

These are why the verdict is `refused` rather than `inconclusive`.

| check | gate | measured | reasons |
| --- | --- | --- | --- |
| per-launch dispatch interval width | 0.025 ms | rank 0: setup median 0.0524 / max 0.3933; partial.0 0.1100 / 0.4262; partial.1 0.0908 / 0.4804; correction.0 0.0457 / 0.1351; correction.1 0.1128 / 0.2134. Rank 3 the same order, with correction.1 max 3.0478 ms. | 5,114 |
| independent placement repeatability | 0.025 ms | 32,768 comparisons: median absolute difference 1.474 ms, p95 5.280 ms, max 28.291 ms | — |
| correction release bracket | declared | too wide | 512 |
| aggregate gate verdicts | — | `control/control noise`, `selective CMD or independent placement exceeds its declared gate` | 2 |

The placement comparisons reuse runs and compare landmark coordinates relative to the parent's
origin, so each difference carries both host and device offsets. The 1.474 ms median is the spread of
those coordinates, not the run-to-run noise of one kernel or one host call.

Separately `price_freeze` is `refused` with reason `held-out release-policy sensitivity not
established`. That is the initial state for a sensitivity that was never established, against a
declared `maximum_step_sensitivity` of 0.02; it is **not** an observed sensitivity above 2%.

## Finding 4: device execution is sparse in the profiled replay, and the native host fraction is not identified

The first version of this report asserted that the priced interval is "roughly 93% host time and 7%
device work", by dividing a one-GPU diagnostic's forward parent compute union (3.7 ms) by a separate
four-rank native structural capture's forward CMD span (51 to 57 ms). The review established that
this divides two different clocks over two different executions and two different scopes, so the
quotient is not a native duty cycle. The following medians were recomputed by the reviewer from the
original diagnostic exports:

| recomputed median, ms | rank 0 | rank 3 |
| --- | --- | --- |
| replay forward parent, owned local-device union, 4 parents | 3.698 | 3.911 |
| replay forward parent, sum of its attention-role active durations | 0.508 | 0.481 |
| replay forward invocation, owned attention-role active duration, 64 invocations | 0.03168 | 0.03013 |
| the same invocations, host NVTX span | 1.768 | 1.765 |
| the same host windows, union of **all recorded** device execution | 0.03418 | 0.03261 |
| replay backward parent, owned local-device union | 18.43 | 18.40 |
| separate four-rank structural capture, forward CMD **range** | 51.03 to 53.83 | 51.86 to 57.71 |

Two consequences. The 3.7 ms figure covers a whole forward parent across 16 invocations including
non-attention layer work, so it is not a per-invocation attention price; the per-invocation owned
device duration is about 0.032 ms against a 1.77 ms host window. And the backward parent is about
18.4 ms, five times the forward, so no single forward-derived fraction applies across phases.

What the data does support is that **device execution is sparse within the profiled replay's
invocation windows**: both ranks had zero of 64 overlapping forward invocations, and counting every
recorded kernel, memcpy and memset in the same windows regardless of owner raises the device total
only from 0.032 to 0.034 ms. That rules out a large role-classification omission as the explanation
**for these replay traces**.

What it does not support is any statement about the native run. It does not separate ordinary CPU
work from observer or replay work, does not distinguish runnable-but-descheduled time from on-CPU
dispatch or from blocked time, and the diagnostic had CPU sampling and context-switch tracing
disabled, so "scheduler jitter" was never measured. The native run also used real peers and different
command boundaries, and its CMD timer is built on CUDA events. Establishing a native host fraction
would require a matched non-acceptance diagnostic on the same rank, parent and invocation. None of
that is needed to refuse v2, and no such residual may enter a price.

## Decisions taken on this evidence

- **No further GPU capture to localize the 14% to 44% marker cost.** With the comparison's own
  control already outside the gate, reducing the instrument's overhead cannot produce an admitted
  measurement, so the spend would not change the outcome. The 58 receipts and sidecars are retained
  for CPU-side analysis. Confirmed by review.
- **The pricing basis was referred to independent review** rather than chosen unilaterally. The
  review returned `changes_required` and rejected the lead's recommendation of pricing from
  device-side activity alone. Its verdict, the four findings and the resulting plan are recorded as
  the second entry of `review.md`.
- **The two 0600 diagnostic ledgers stay as they are.** They are read only by the local plan
  generator and the local reader; the executor verified in code that the container never opens them,
  and the worker-side precheck was narrowed to the files the worker actually opens, with the ledgers'
  SHA-256 re-verified locally instead. Widening permissions for a reader that does not exist would
  add a guard for an unreachable state.

## Deviations recorded

- **Three jobs were submitted, not two.** The cloud volume cannot be mounted on the submitting host,
  so the destination directory and its `plan.json` had to be created from inside a container holding
  the mount. This used a zero-GPU helper job, `exp-1126-162613-191140` (4 CPU, 16 GB, `Succeeded`),
  which consumes no H800 quota. The aggregate H800 ceiling of 8 was respected throughout: the
  project's live H800 total was 0 before submission and 2 during the pilot.
- **The worker-side readability precheck was narrowed** to the files the container actually opens
  (the local plan copy, nine instrument sources, the qualification, the pinned Megatron target and
  the simulator engine), with a local `ledger_binding()` added to re-verify the two ledgers' digests
  against `attention_elapsed_rules.json`. This tightens content validation while reducing the
  container's required read permissions. It changed only the executor's own copy of the launcher
  under its run directory, not any tracked file.
- **The reader ran offline**, from the receipts copied back to the local run directory plus the local
  plan, because the cloud volume is not mounted on this host.
- The probe reported `harness_source_drift` as `unobserved` for `megatron/profiler/core020_capture.py`
  and `refrozen` for `target_dense_fake_work.py`. This matches the expected reporting behaviour and
  does not affect admission; the probe exited 0.

## Corrections to the first version of this report

All four were found by the independent review and then re-verified by the lead directly against
`verdict.json`.

| item | first version | corrected | how the lead checked |
| --- | --- | --- | --- |
| strata in the pilot | "one of twenty strata passed" | 40 strata, one passed | counted `pairs[*].strata`: 40 entries, 1 with `passed` true |
| dispatch-width refusals | 5,626 | 5,114 | classified all 5,628 reason strings |
| correction-release refusals | 1,280 | 512 | same classification; the remaining 2 are the aggregate verdicts |
| marker-free cell range | 41 to 62 ms | 40.84 to 78.33 ms | min and max over the 64 marker-free `observed_ms` / `control_ms` values |

Two claims were also narrowed rather than corrected, because they were over-stated rather than
arithmetically wrong: finding 1 no longer generalizes the control failure into an intrinsic noise
floor for the observable, and finding 4 no longer reports 93% as a measured native host fraction.

## Verification limits

- One pilot of one case on one node pair. The marker-cost magnitudes are specific to this
  configuration; the direction and the control failure are the findings expected to generalize.
- Each stratum holds 4 cells, drawn from one measured step, so every median here rests on four
  comparisons within a launch rather than across launches. That is enough to establish that the gate
  is not met and is **not** enough to estimate the noise distribution's tails.
- The recomputed medians in finding 4 are the reviewer's, from the original diagnostic exports with
  the reader in report-only mode. The lead verified the strata, reason and cell-range counts
  independently, and did not re-derive the per-rank millisecond medians.
- No tracked file in any checkout was modified during the pilot: the simulator worktree stayed at
  `033893b` with a clean working tree throughout, which the plan's source digests required.
