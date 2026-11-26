# CP2 issue placement: a measured-service sensitivity study, not a step price

**Publish the device characterization and conditional bounds; keep the native step unpriced.** With each invocation's issue amount, device work, peer arrival and scheduling policy held fixed, moving issue from local work to dependent submission moved the maximum of the eight-parent chain **140.239 → 165.770 ms (25.531 ms, 18.21%)** for the rank-0 profile and **140.038 → 165.261 ms (25.223 ms, 18.01%)** for rank 3. A single forward parent accounts for 7.299 ms of the first change. The four backward parents account for none of it. These are simulation results with a controlled peer, not H800 elapsed measurements. The marker-free aggregates do not distinguish either placement.

**No finite upper bound for the actual two-rank step follows from these inputs.** The measured ranks are the *opposite corners* of the registered topology: 0 pairs with 1 on stage 0; 3 pairs with 2 on stage 1. The parent completions of 0 and 3 cannot be maxed together as a CP pair. For any proposed upper endpoint T, an unobserved peer can post later than T without changing any of the supplied single-rank receipts. The matched transfer and dependent parent then finish later than T. Even bounding peer arrival alone would not bound the missing rank's tail. There are also no samples in either half of the required replay split. The evidence establishes that placement can be decisive and does not justify treating it as immaterial; it cannot establish the percentage error of a real step.

With the pilot medians *assumed*, a deliberately optimistic floor (zero issue and transport, independent lanes) for the eight sequential CP parents on the known side is **87.892 ms** on stage 0, **88.614 ms** on stage 1. Those are model lower bounds; the upper endpoints are open. They are not calibrated native lower bounds. The tighter intervals below apply **only to the enumerated fixture**. Neither a point nor a finite two-sided native bound is supported. No budget, admission rule, protocol, v5 guard or task status was changed.

## Reproduce the reviewer before using the data

Used the reviewer's original `shift.py` unchanged, then the new harness with the same one-invocation fixture: device roles 4/3 ms for partials and 2/1 ms for corrections, 1 ms per directed transfer, queue held in issue order, no peer holds. The expressly *serial* 6 ms is on rank 0 only, before the first post or after attention. In the new harness it is a separate node, not device service. The engine, not the harness, produces the zero-duration inclusive parent marker.

| Peer arrival | 6 ms | R0 post | R0 uncensored local | R0 first dependent use | R0 exposed stream wait | R0 invocation join | R0 end | R1 end | Pair max |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | before | 6 | 6 | 10 | 1 | 16 | 16 | 13 | 16 |
| 0 | after | 0 | 0 | 4 | 1 | 10 | 16 | 10 | 16 |
| 12 | before | 6 | 6 | 13 | 7 | 19 | 19 | 22 | 22 |
| 12 | after | 0 | 0 | 13 | 13 | 19 | 25 | 22 | 25 |

PASS against the review table, without tuning. A stream waiting for 13 ms need not add 13 ms to the critical path: in the last row local device work can execute on the other lane.

## What was priced and what was varied

The two original SQLite exports passed the existing `context_budget.py --report-only` attribution and conservation checks in their bound checkout. The classifier assigns kernel/memcpy/memset activity by launch owner, rank, phase, invocation and stream; only owned local roles are used. Replay I/O (including the restore copies), bookkeeping/validation, comm and outside-parent activities do not enter role prices. The v2 observer contributes no device prices or timing correction. A role's service is the median of its occurrence-wise union across streams. The independent work statistic is the median of the occurrence-wise **sum** of durations. They coincide to the printed precision here. A recorded empty `finish` is a measured inventory entry with zero activity, not a fallback for a missing role.

| Phase / role | Occurrences per rank | R0 union ms | R0 sum ms | R3 union ms | R3 sum ms |
|---|---:|---:|---:|---:|---:|
| forward / before | 4 | 0.0671200 | 0.0671200 | 0.0572640 | 0.0572640 |
| forward / between | 60 | 0.1982070 | 0.1982070 | 0.1970850 | 0.1970850 |
| forward / after | 4 | 0.1470065 | 0.1470065 | 0.4143805 | 0.4143805 |
| forward / setup | 64 | 0.0020160 | 0.0020160 | 0.0020160 | 0.0020160 |
| forward / partial.0 | 64 | 0.0099835 | 0.0099835 | 0.0098880 | 0.0098880 |
| forward / partial.1 | 64 | 0.0094390 | 0.0094390 | 0.0096155 | 0.0096155 |
| forward / correction.0 | 64 | 0.0025920 | 0.0025920 | 0.0025920 | 0.0025920 |
| forward / correction.1 | 64 | 0.0076320 | 0.0076320 | 0.0059520 | 0.0059520 |
| forward / finish | 64 | 0.0000000 | 0.0000000 | 0.0000000 | 0.0000000 |
| backward / before | 4 | 0.7678205 | 0.7678205 | 1.8076080 | 1.8076080 |
| backward / between | 60 | 1.0355955 | 1.0355955 | 1.0351945 | 1.0351945 |
| backward / after | 4 | 1.2912255 | 1.2912255 | 0.2684795 | 0.2684795 |
| backward / setup | 64 | 0.0054720 | 0.0054720 | 0.0033280 | 0.0033280 |
| backward / partial.0 | 64 | 0.0165120 | 0.0165120 | 0.0207840 | 0.0207840 |
| backward / partial.1 | 64 | 0.0218550 | 0.0218550 | 0.0192960 | 0.0192960 |
| backward / correction.0 | 64 | 0.0029120 | 0.0029120 | 0.0027840 | 0.0027840 |
| backward / correction.1 | 64 | 0.0055680 | 0.0055680 | 0.0034560 | 0.0034560 |

For context, the median **whole parent** device union was 3.698/3.911 ms forward and 18.432/18.400 ms backward (ranks 0/3). Forward includes non-attention work across all 16 invocations. Both exports have 64/64 serial-in-issue-order forward invocations. That observation does not select the late-peer policy. A device clock that accumulates only owned activity drops launch gaps; the engine releases successors at the graph join and does not restore the inclusive CMD duration.

**Scope of the controlled step.** For each measured rank, its own four forward and four backward parents run in the order found in every one of its marker-free receipts. Each rank carries its previous engine completion into the next arrival. Each invocation uses the case's actual BF16 KV/dKV extent and directed round inventory. Each counterparty is an explicitly constructed zero-local-service controller on the correct peer position, with matched sends, receives and dependencies. It is *not* an estimate of rank 1 or rank 2. The H800 analytical backend prices each directed 2,097,152-byte transfer once from both posts; two endpoint views do not add two charges. There are 384 directed requests per chain. Optimizer, DP, PP, get-batch and other non-CP-parent commands are not part of this conditional maximum. Their contributions and the missing peer prevent identification of the native full step.

**Host schedules.** The production `p2p_attention` builder emits all service and transfer dependencies. The study adds a rank-local ordered submission clock. A device node needs its submission, stream/resource and data predecessors. A stream wait does not block this clock unless the explicit blocking-drain policy is selected. The clock can therefore run ahead of queued work. We vary the boundary at the grouped **post**, submission of **local** partial work, submission of the first **dependent** use (forward partial.1 or backward correction), the invocation **join**, or the actual **surrounding** non-attention sites (following initial before-work submission, between invocations, and at the tail). The two backward rounds share a pulse equally when both have the boundary. All non-attention device work stays at `before/between/after` in every scenario.

There are 51 issue hypotheses per source rank:

- One zero-issue reference; 5 boundaries × 3 distributions (first invocation, uniform, last invocation) × 3 declared stress amounts (16, 48, 96 ms **per parent**). These pulse magnitudes are hypotheses, not estimates. No amount was obtained by subtracting device time from a parent or dividing a parent by its device shares.
- Five more keep a **different, observed scale for every invocation**. From the bound diagnostic launch ledger, sum `last_launch − first_launch` *within* each owned attention role of that invocation; do not bridge different roles, a post, or a drain. Move that same nonnegative amount to each candidate boundary in turn. For surrounding work, half goes to each side of the invocation. Total scales per parent: R0 F 8.612–9.596 / B 6.109–6.519 ms; R3 F 8.282–9.500 / B 3.123–3.299 ms. These are spacings in an instrumented replay, **not measured productive host work or upper/lower limits on native issue time**. Redistributing the spacings is a controlled intervention independent of the marker-free envelopes.

Each crosses 2 peer arrivals (0 or 12 ms from step origin, once), 2 serial arbitration choices (queue held versus ready stream), and all 4 combinations of local partial held until grouped completion / host return held at the first drain. The latter choices affect forward only. Nothing in these receipts singles out one such policy. This is a finite witness set, not a discretization guaranteed to cover the extremes of all continuous submission schedules. Other splits within a parent and unbounded peer releases remain possible; the missing-peer argument above does not require sampling them.

## Independent marker-free constraints and protocol coverage

Used the existing bound `read_plan`, `read_business` and `read_ledger`, including operand, source, role-signature, timing-basis and slot checks. **All 12 marker-free launches per rank**, 8 CMDs each: 192 measured parent cells from 24 launches. Instrumented runs supplied no envelopes. The published v2 refusal stands. Ranges over all 12 differ from the corrected report's ranges over designated control/control pairs only. These are inclusive CMDs on the replay's coarse clock with its explicit replay intervals removed; not native acceptance or per-role elapsed times.

| Rank | Forward parent range | Backward parent range | Per-launch forward phase sum | Per-launch backward phase sum |
|---|---:|---:|---:|---:|
| 0 | 47.52–62.64 | 40.24–59.90 | 197.72–212.40 | 165.95–184.63 |
| 3 | 51.90–78.33 | 42.92–65.98 | 215.07–248.74 | 173.95–204.39 |

A hypothesis specifies local issue and device service, **not all elapsed work inside the replay CMD**. Its necessary check is a floor: remove charged transport, peer holds and serial resource contention in the actual one-rank graph. A surviving minimum must fit *each* actual `(rank, phase, mb)` CMD and the phase sum in the **same launch**, for **all 12** launches. Allow only the producer's 0.01 ms CMD rounding (half a tick per CMD); no discretionary percentage tolerance. Phase sums are dependent on their constituents. A short floor is compatible with unmodeled work; it is not a successful prediction of that CMD. No difference is placed at entry, join, or any other boundary. Rejecting a short floor as an exact forecast, or testing a late native-like peer against a one-rank replay envelope, would compare different quantities.

**21/51 placements survive on each rank**, or **336/816** scenarios per rank, **672/1,632** total. All 15 placements at 16 ms, all five diagnostic-scale placements, and zero are compatible with all 12 launches. All 30 placements at 48 or 96 ms contradict at least one identified parent in every launch. Example: R0 uniform join at 48 ms has backward mb2 floor **49.291 ms**, but this CMD ranges **40.24–42.98 ms**. The five diagnostic-scale hypotheses have forward floors 8.759–9.763 / 8.696–9.933 ms, far below even the minimum observed CMD; within that family the aggregates eliminate **zero** placements. This is information about the size of a mandatory local chain, not a localization of its internal submissions.

`budget_windows` for the ordinary registered case gives pooling ordinals **5–9**, held-out **10–14**. Both the device exports and marker-free pilots have `pilot_steps=2`, one warmup and **only ordinal 1** measured. Pooling coverage **0/5**, held-out **0/5**, complete CP pairs **0/2**. The pilot role medians above are descriptive across ordinal-1 occurrences, not protocol-pooled medians. No launch slot, microbatch, opposite stage or strict replay was recast as a held-out timing ordinal. The number of actual-pair candidates passing held-out checks is **not estimable**; zero combinations were eligible to test.

## Conditional completions and spreads

All times are ms. “Local” is the profiled rank's side of the controlled chain. “Pair” is the maximum of the last two engine completion markers. Percentages use `(max − min)/min` of the **same fixture**, not a hidden native denominator.

| Source | Cohort | Scenarios | Local min–max | Controller min–max | Pair min–max | Pair width | Relative width |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | all | 816 | 117.875–894.106 | 116.579–892.809 | 117.875–894.106 | 776.231 | 658.52% |
| 0 | screened | 336 | 117.875–254.106 | 116.579–252.809 | 117.875–254.106 | 136.231 | 115.57% |
| 0 | profile | 80 | 129.411–165.770 | 128.114–164.473 | 129.411–165.770 | 36.359 | 28.10% |
| 3 | all | 816 | 118.505–890.590 | 118.233–890.318 | 118.505–890.590 | 772.085 | 651.52% |
| 3 | screened | 336 | 118.505–250.590 | 118.233–250.318 | 118.505–250.590 | 132.085 | 111.46% |
| 3 | profile | 80 | 129.095–165.261 | 128.823–164.989 | 129.095–165.261 | 36.166 | 28.02% |

At fixed diagnostic spacings, late arrival, queue-held lanes, unheld local partial and blocking first drain, changing only **local → dependent** gives the opening result. R0's counterpart changes **138.942 → 164.473**; R3's changes **139.766 → 164.989**. R0 forward mb0 end moves **20.483 → 27.781** from arrival; R3's same change is visible in scenarios 1577/1593. Because this study can compare at identical amounts and policies, the result is not just the effect of comparing 0 and 96 ms. Across the larger surviving family the largest placement-only widths are **85.728 ms** (54.39%) / **81.399 ms** (51.37%) at a fixed 16 ms per parent, including redistribution across invocations.

The following are the **largest width at a matched coordinate** on the measured side, not the last invocation minus the first. Compare the same `(rank, phase, mb, invocation, block)` across scenarios. Timestamps are relative to the rank's parent arrival, pair-parent completion to the earlier arrival. `post` is the effective grouped endpoint post; `local` is readiness on the consuming stream *without the current transfer* before a blocking drain return; `submit` is the host's dependent submission, `first use` is actual dependent device start, `wait=max(0,grouped release−local)` is exposed at that stream (not step idle), and `join` is the invocation join. The parent's finish includes the tail. Columns need not attain their extremes in the same scenario.

| Source | Cohort | Phase | Post | Local | Submit | Release | First use | Wait | Join | Parent | Pair parent |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | all | forward | 108.110 | 108.110 | 114.168 | 108.110 | 108.119 | 12.101 | 108.122 | 108.122 | 192.194 |
| 0 | all | backward | 95.232 | 95.232 | 96.000 | 95.232 | 95.232 | 0.153 | 95.232 | 95.232 | 170.043 |
| 0 | screened | forward | 28.110 | 28.110 | 34.168 | 28.110 | 28.119 | 12.101 | 28.122 | 28.122 | 32.194 |
| 0 | screened | backward | 15.232 | 15.232 | 16.000 | 15.232 | 15.232 | 0.153 | 15.232 | 15.232 | 16.003 |
| 0 | profile | forward | 17.648 | 17.648 | 18.564 | 17.648 | 18.194 | 12.101 | 18.038 | 18.038 | 18.038 |
| 0 | profile | backward | 0.000 | 0.000 | 0.571 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.536 |
| 3 | all | forward | 108.118 | 108.118 | 114.127 | 108.118 | 108.128 | 12.111 | 108.131 | 108.131 | 169.243 |
| 3 | all | backward | 94.192 | 94.192 | 96.000 | 94.192 | 94.192 | 0.151 | 94.192 | 94.192 | 169.077 |
| 3 | screened | forward | 28.118 | 28.118 | 34.127 | 28.118 | 28.128 | 12.111 | 28.131 | 28.131 | 28.131 |
| 3 | screened | backward | 14.192 | 14.192 | 16.000 | 14.192 | 14.192 | 0.151 | 14.192 | 14.192 | 16.003 |
| 3 | profile | forward | 17.610 | 17.610 | 18.782 | 17.610 | 18.412 | 12.111 | 18.014 | 17.997 | 17.997 |
| 3 | profile | backward | 0.000 | 0.000 | 0.327 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.805 |

The open question is primarily **forward dependent submission relative to the first drain** in the diagnostic-scale family. Its backward local service is long enough to hide the redistributed issue in this fixture: the backward dependent submission moves, but the measured-side parent duration does not (to 0.001 ms). This does not prove backward issue is always hidden or select a forward hold on hardware.

- **5% device-compute target.** In the screened schedules the engine's measured-side device union over four parents is R0 F/B **14.775326/73.720330**, R3 **15.635742/73.593492** ms; placement spread below 0.000001 ms. In the original ordinal-1 exports the corresponding unions total 14.774393/73.756316 and 15.644198/73.629189. This is a same-pilot service sanity check, not the all-rank native/replay 5% comparison or a repeatability check.
- **10% native step target.** The **18.21% / 18.01%** fixed-amount differences and **28.10% / 28.02%** diagnostic-scale overall widths are material on the scale of the conditional CP-parent chain. Other step work could dilute or expose them. Neither the true native denominator nor the other stage/ranks' critical paths are available here; no claim that the native step passes or fails 10%.
- **2% policy/instrument sensitivity.** Holding placement and peer arrival fixed and varying only arbitration/holds in the diagnostic-scale cohort changes its maximum by up to **27.900 ms (20.24%) / 27.656 ms (20.10%)**. Holding arbitration/holds and placement fixed and varying *only arrival* gives at most **11.931/11.941 ms**. Neither is a measured held-out or instrument sensitivity. The archived `price_freeze` refused for lack of held-out sensitivity; do not reinterpret it as a measured 2% failure. The separate instrument intrusion checks were already refused.

## Reproduction and handoff

The durable data supplement is `tests/integration/megatron_fidelity/study_results/dense_te_cp2_placement_pilot.tar.xz`. It contains `study.json` (service statistics, input hashes, matched slots, floors, every scenario, all individual parent arrivals/completions and chain maxima), `boundaries.csv` (**626,688 rows**, all 1,632 scenarios, including discarded ones, both sides and all rounds), `spreads.csv` (each matched coordinate, both sides, three cohorts), and `spreads.json` (extrema and witness IDs). CSV boundary timestamps are from step origin and retain 9 decimals of ms. Join on `scenario` to `study.json:ranks[*].scenarios[*].id`; witness 761 versus 777 is the R0 comparison above. Absolute origins and parent-relative widths are not interchangeable. For example:

```sh
tar -xOf tests/integration/megatron_fidelity/study_results/dense_te_cp2_placement_pilot.tar.xz boundaries.csv | awk -F, 'NR==1 || (($1==761 || $1==777) && $3=="forward" && $4==0 && $6==0 && $7==0)'
```

Working root was the assigned consolidation checkout at `b03b92f` at intake. A concurrent lead operation advanced HEAD to `335cefa` during execution; the CP graph, engine, budget, protocol and guard are unchanged from `b03b92f`. The pre-existing one-line CP1 registry edit, staged pilot/review/CP1 receipts, and concurrent ticket edits were left alone. No Git mutation, remote write, GPU, package change, native acceptance read for calibration or cloud-volume access. The only task-directory write was this report.

Exact commands (bash; `S` below is the executed private scratch, or choose a fresh directory to rerun). `W` holds the study/engine, **`B` is `-simulator`, not `-budgets`**. The absolute keys in both diagnostic receipts and the v2 plan/receipt bind to `B`. A direct report-only attempt against `-budgets` exits 1 at its foreign frozen case. The current `B` diagnostic reader passes, but the v2 marker reader in `B` exits 1 at `changed instrument source .../target_dense_fake_work.py`. The private **read-only** view below restores that file's capture bytes from `033893b` for this process only (SHA `61ae90f9…`; the present file is `7b890551…`). The original readers and digest checks run normally; no sibling file is rewritten, and no refusal is bypassed. No capture or freeze is requested.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator
S=/data/ycfeng/tmp/codex-implement/c0ff149b-a1d9-49ef-981c-9ecb2005a4de/tmp
P=/data/ycfeng/tmp/cp2-obs-pilot-20261126b
D=/data/ycfeng/tmp/cp2-pilot-20261125/diag
T=/data/ycfeng/tmp/megatron-target-685fb8b
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
H=tests/integration/megatron_fidelity; U=$W/tests/unit_tests/profiler
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=$S XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/mpl
cd "$S"
PYTHONPATH="$W/megatron-sim-engine:$T" "$PY" -B /data/ycfeng/tmp/codex-review/738ae214-ddda-47fc-bbaa-a678efb6e079/tmp/shift.py
for r in 0 3; do
  PYTHONPATH="$B/megatron-sim-engine:$T" "$PY" -B "$B/$H/context_budget.py" --case dense_te_cp2 --report-only --profile "$D/rank$r/samples/business.json" "$D/rank$r/diagnostic.sqlite" --output "$S/diag$r.json"
done
f=$H/target_dense_fake_work.py
git -C "$W" show "033893b:$f" > "$S/target_dense_fake_work.py"
bwrap --ro-bind / / --dev /dev --proc /proc --ro-bind "$S/target_dense_fake_work.py" "$B/$f" --setenv PYTHONPATH "$B/$H:$B/megatron-sim-engine:$T:$W/$H" "$PY" -B -m cp2_placement_inputs "$P" > "$S/inputs.json"
export PYTHONPATH="$T:$W/$H:$W/megatron-sim-engine:$W"
"$PY" -B "$W/$H/study_cp2_placement.py" --diag "$D" --reports "$S/diag0.json" "$S/diag3.json" --pilot "$P" --markers "$S/inputs.json" --output "$S/final"
"$PY" -B "$W/$H/summarize_cp2_placement.py" "$S/final"
export PYTHONPATH="$T:$W/$H:$U:$W/megatron-sim-engine:$W"
PYTEST=(-B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q)
"$PY" "${PYTEST[@]}" "$U/test_context_attention_simulation.py" "$U/test_context_attention_landmarks.py" "$U/test_late_peer_native.py" "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py"
"$PY" "${PYTEST[@]}" "$U/test_cp2_placement.py"
```

| Check | Expected → observed | Result |
|---|---|---|
| Review fixture through graph and engine | 16/16, 19/25, max 22/25 → exact | PASS |
| Report-only input readers | original SQLite pair, 24 marker-free receipts and two bound ledgers → accepted; incompatible paths refuse as above | PASS |
| Propagate, screen and reduce the finite hypotheses | 51 × 16 × 2 source ranks, eight paired parents each; all boundary coordinates → 1,632 scenarios, 626,688 rows; 21 per rank survive, all five diagnostic placements remain | PASS (conditional) |
| Existing tests (Python 3.12.13, CPU) | all pass → **129 passed, 1 warning** in 235.26 s; existing invalid-escape SyntaxWarning | PASS |
| New tests, including hashed v5 rejection | all pass → **7 passed**. Tests cover equal-total placements split by a marker-free CMD, phase-sum masking of a bad parent, incomplete role/peer, pilot-vs-held ordinals, asynchronous versus blocking drain and one charge per direction, review fixture and guard. Guard reason exactly `GPU-active union budgets cannot price elapsed CP work`. | PASS |
| Formal replay split, full CP pair, native whole-step comparison, held-out 2% sensitivity | required ordinals and peer inputs absent; no substitution or unblinding | NOT RUN / unavailable |

The 4,193,216-byte archive was reopened and all four decompressed member hashes were checked against the produced outputs (PASS). Archive SHA-256 `bc7213ed3ec02d905ab67d0a4e8a725b99031666fb70bc1a015a5e1665fc55f7`. Raw SHA-256: compiled pilot inputs `6ceb903e7b84dfb542fb8aeb44ee576d2b3efd93e2990b65e282b0235a725f91`; `study.json` `7af26e07a64eec0e57489fbfe7a2288bf203528315e77550159e4944707734e6`; `boundaries.csv` `f2ecefca12204f18b98aa5fc8d5d24b190fecf9659a7444ad9bd5bb3f674d617`; `spreads.csv` `0d4d8481bf6dd8b552d629737c4b090c37fc7dee6d4b597b6830c5d7690b1280`; `spreads.json` `cc9338157d9a3c610a04074b150313d9302131106ce28a21219bfcbd3bce673e`. The study has no API for producing a formal budget.

**Review decision for Claude.** Inspect the boundary dependencies and the controlled-peer assumption before citing a number. The defensible result at sequence length 256 is a role-level service characterization, conditional scheduling ranges and unqualified native elapsed time. If the deliverable must be native elapsed prediction, the discriminating evidence is when the forward issuer can submit dependent work relative to first drain/peer release, on an actual matched pair with the protocol's pooling and independent held-out ordinals. No new allocation or relaxation follows from this report.
