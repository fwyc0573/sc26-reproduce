# Measurement-method diagnosis: retained long CP2 evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Completed the user-confirmed CPU-only diagnosis: all96 clock certificates, conditional proof and limits, actual consumer gaps, and one stop disposition. |

## Result and disposition

**The existing records do not establish the missing physical bounds required for long-CP2 formal admission. No arithmetic implementation defect was demonstrated; do not patch the production clock method or relax a threshold on this evidence.** Keep the current measurement contract and its refusals. A conditional tighter model envelope can be proved, but accepting it instead of independent precision validation would require a separate, explicit contract decision and justified assumptions. This report does not make that decision or prepare an experiment.

The diagnosis is complete, not Ticket05: **5/9** remains, Criteria **2/6/7/9** are open, and `05 -> {06,07} -> 08 -> 04` remains. A's deferred capture/control preparation is not resumed. Even an accepted future B method could not supply A's missing transport observations or the remaining sensitivity axes.

Three main results:

1. All **96/96** retained B certificates reproduce exactly. Held-observation slack dominates the winning error term in **94/96**. The worst **25.529564 ms** bound is uncertainty under the current validation rule, not a measured physical offset or e2e prediction error.
2. Under the declared mapping/rate/allowance assumptions, the conditional mixed envelope is **8,156–121,724 ns** (median **12,789.5 ns**). These are not independently validated errors or an approved ceiling. All96 still exceed the frozen1000ns requirement. Retained controls also have **3/16 matched triples** with a necessary landmark comparison that cannot pass for any nonnegative error allowance; smaller clock bounds alone cannot qualify them.
3. Allocation registration and the recording report's case selector already exist. Remaining long observer, attribution, transport, control, clean native/replay, approved-bound and formal operand/price needs have concrete consumers, not a newly demonstrated generic interface bug. Correct source/evidence refusals must remain.

## Scope, authority and verification

User confirmation: **“确认，继续”**, following the three-step plan in `requirements.md` and `plan.md`. Baseline: C commit `94a1c7aa485d6738df49cef7655c47cfd406fcbd`.

Path aliases:

- `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- `H=C/tests/integration/megatron_fidelity`
- `T=C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`
- `A=/data/ycfeng/tmp/calibration_20261203cal02/analysis`
- `S=/data/ycfeng/tmp/cp2_cpu_diagnosis_20261203`

Direct general-purpose/high assignments separated clock mathematics (`a2fea7d1-1802-4cc`) and current-path inventory (`4b516827-740f-4a2`); the lead checked downstream predicates and accepted the combined result. The inventory agent wrote its report but the runtime ended with **`This operation was aborted`**. The lead read the retained report and verified the decisive source/presence claims; it is not recorded as a successful agent run or independent review. No replacement investigation was launched. The earlier single AGY timeout still supplies **no review findings**.

The only new Python file is [analysis_calibration_bounds.py](../../tests/integration/megatron_fidelity/analysis_calibration_bounds.py), an offline diagnostic of this immutable acquisition. Existing production source, tests, contracts and registries were not changed. No native reader/admission rerun, SQLite query, new extraction, full analyzer, broad suite, cloud/platform operation, dependency installation or GPU work occurred.

Lead execution of the final script used Q/Python3.10.6, a60-second/30GiB scope, and finished in **4.451s**, exit0. Its four JSON outputs are byte-identical to the clock assignment's outputs. Four selected input hashes match the original39-entry manifest; this pass did not reauthenticate the full capture. Commands, exceptions and checks are in [the test report](test_report_2026-12-03_measurement_method_diagnosis.md).

Retained local selected evidence:

- [Clock summary and input/source identities](calibration_bound_summary_20261203cal02.json).
- [All96 endpoint arithmetic rows](calibration_bound_endpoints_20261203cal02.csv).
- [All32 necessary control comparisons and96 device geometries](calibration_predicate_precision_20261203cal02.json).
- [Lead equality/protection checks](calibration_bound_verification_20261203cal02.json).

Detailed scratch reports are `S/clock/clock_diagnosis.md` and `S/gaps/gap_inventory.md`; the2392-row expansion is `S/clock/clock_held_constraints.json`. Original inputs remain durably archived under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_analysis_20261203cal02/analysis/`. No new cloud write was made. The small retained artifacts plus the new script make this diagnosis reproducible from those original inputs.

## 1. What the clock calculation measures

### Existing formula and exact decomposition

`ClockMap` in `H/cp_p2p_protocol.py:253–324` and `H/late_peer_profile.py:1457–1520` distinguish the host RAW mapping, GPU residual constraints and validation allowance. Let:

- `rho` be RAW resolution (1ns here), not GPU accuracy.
- `q = max(marker GPU extents)+1`, taken over both training and held markers. This is the existing allowance, not a measured hardware tick.
- `d(D) = ceil(D*500/1,000,000)+rho`, using the declared500ppm rate envelope.
- `T(t)` be the intersection of every training RAW/API residual cone at actual comparison timestamp `t`.
- `[L,U]=[min_t T(t).lower, max_t T(t).upper]` over all retained comparison timestamps.
- `S_left=max(0,T(x_j).lower-O_j.lower)` and `S_right=max(0,O_j.upper-T(y_j).upper)`, maximized over held markers `[x_j,y_j]` and their RAW/API interval intersection `O_j`.

The published method computes:

```text
R = [L - S_left - q, U + S_right + q]
E = max(abs(R.lower), abs(R.upper)) + rho
isolation_error = E + host_offset_width
```

The host offset width is the sampler host-envelope width plus the issuer's independent translation-interval width. Its large absolute origin is not error, and the width is not an additional term in the field named `host_gpu_error_ns`. The marker allowance already affects training constraints and is also added at the endpoint; the outer-q column alone is not its total influence.

| Quantity over96 endpoints | Minimum ns | Median ns | Maximum ns |
| --- | ---: | ---: | ---: |
| Host sampler envelope width | 1,082 | 1,980.5 | 7,761 |
| Issuer translation width | 2,985 | 4,110 | 6,644 |
| Total host offset width | 4,386 | 6,194.5 | 12,845 |
| Marker allowance q | 930 | 2,336.5 | 57,697 |
| Pre-held training envelope width U-L | 10,946 | 16,309 | 124,932 |
| Held left slack | 0 | 17,237.5 | 25,515,235 |
| Held right slack | 0 | 49,498.5 | 367,375 |
| Published mixed E | 10,237 | 145,648 | 25,529,564 |
| Published isolation E+width | 15,066 | 151,530 | 25,540,582 |
| Conditional mixed E, not accepted | 8,156 | 12,789.5 | 121,724 |
| Conditional isolation, not accepted | 12,554 | 18,606.5 | 126,918 |

All **6,720 comparison timestamps**, **2,488 training probes** and **2,392 held probes** are accounted for. Each saved probe's causal interval, extent, bracket widths and launch/fence gaps matches. No sample is trimmed. Held slack dominates94 endpoints; the training extreme dominates two. The conditional scalar reduction is not generally `max(S_left,S_right)`, because the extremizing side can switch.

Worst published endpoint, rank2/slot20:

```text
host sampler width  = 5786 ns
issuer shift width  = 5232 ns
host offset width   = 11018 ns
[L,U]               = [-12151,21287] ns
held slack          = [25515235,21] ns
q,rho               = 2177,1 ns
R                   = [-25529563,23485] ns
E                   = 25529564 ns
isolation           = 25540582 ns
conditional E       = 23465 ns (not an accepted certificate)
```

The worst conditional endpoint is different: rank4/slot11, where a57,696ns held marker extent sets q=57,697ns and the conditional E=121,724ns. A long marker can contain execution delay; its duration is not proof of a hardware clock tick. The scheduling causes of these durations/gaps were not established.

### Held consistency and precision are different

All2392 held intervals pass the original consistency test and overlap both corresponding training intervals. They are not equally informative:

| Relation at both marker boundaries | Count |
| --- | ---: |
| Held interval contains both training intervals | 223 |
| Held interval lies inside both training intervals | 1,364 |
| Partial overlap | 805 |

Thus it would be wrong to call all held observations uninformative. Held interval widths are9,498 /11,846 /25,534,808ns min/median/max. All96 projected interval systems admit a constant residual0 and constants±2000ns. Those are simultaneous solutions of projected inequalities, not measured offsets or a reconstructed single physical RAW map. They do not independently establish1us accuracy.

For actual rank2/slot20/held3:

```text
GPU extent                  928 ns
API-entry to GPU-start      25525208 ns
GPU-end to fence-return     5246 ns
held RAW/API intersection   [-25527385,7423] ns
training boundary interval  [-12150,7852] ns
```

Both0 and-25,000,000ns satisfy this one held interval. It therefore neither measures a-25ms offset nor independently excludes it. However,-25ms violates the full declared training/drift model; the constant-residual intersection of all markers at this endpoint is[-8666,4744]ns. The complete dataset must not be described as allowing an arbitrary25ms constant shift. This is an identifiability limit, not a demonstrated clock displacement or e2e error.

### Conditional proof and the missing premise

Assume valid causal anchors/brackets, valid timestamp allowances, and the declared bounded-rate model everywhere in the relevant span, without unmodelled discontinuities. A training constraint bounds the residual at its endpoints. Propagating each bound to `t` with the declared rate allowance and intersecting yields `T(t)`. Taking its envelope over actual comparison timestamps and retaining the same endpoint q/rho gives:

```text
R_conditional = [L-q,U+q]
E_conditional = max(abs(R_conditional.lower),abs(R_conditional.upper))+rho
```

This mathematical implication is sound **under those assumptions**. Additional consistent constraints restrict or preserve a feasible set: `F_training ∩ F_held ⊆ F_training`; they do not enlarge it. The production expansion instead deliberately charges inadequate held precision. Removing that charge would change the validation contract, not merely fix arithmetic.

The conditional diagnostic still uses held marker extents in q; it is not entirely held-data-independent. It never adds held intervals to training, writes a replacement certificate or runs a policy verdict.

No inspected source/report independently establishes500ppm as an H800/Nsight hardware guarantee. It is a declared code envelope. Nor does the largest observed positive marker duration independently establish all timestamp reconstruction error or stable granularity. A uniform quantization interpretation requires its own premise.

Finite probe consistency does not prove an everywhere rate bound. For example, residual0 at0 and1s permits both a constant-zero clock and a triangular1ms excursion at0.5s; the latter violates500ppm while its mapped clock remains monotonic (rates0.998/1.002). This is a counterexample to an inference, not a claim about this hardware.

**Specific missing observation/justification:** an independently justified residual-error bound at the host/device comparisons, with a justified relation between probe locations and the intervening timestamps, and justified exported-timestamp error. Tight observations at some probes cannot alone establish a global rate or reconstruction guarantee. This report does not specify an acquisition mechanism.

## 2. Precision needed by actual decisions

There is no single observed percentile that can be called sufficient precision. `H/late_peer_rule.py:358–557` first requires authentic ownership/Work/clock certificates and eligible controls, then applies distinct inequalities:

| Decision | Actual requirement | Consequence |
| --- | --- | --- |
| Definite GPU kernel overlap | Intersection margin `>2*g`, using same-device error g (`:203–258`). | Does not require a host mapping by itself; cannot prove a host hold, peer delay or disturbance isolation. |
| Matched early/sham controls | Landmark difference `D+4*e<1.5ms`, plus activity-pattern/order, causality and dependency checks (`:260–287,399–419`). Here e is the pair's measured error, not simply the configured ceiling. | A candidate global ceiling is neither this inequality's actual error nor sufficient control qualification. |
| CPU drain hold | A proven grouped-Work completion interval, `before(a,b): a+2*e<b`, and an identified matching synchronization or native poll chain (`:473–483`). | A slow CPU span alone is not a Work hold; same-GPU geometry cannot replace mixed comparisons. |
| GPU post hold / lane observation | Mixed comparisons of API issue, device starts, completion bounds, NCCL chain and normal control landmarks (`:484–499`). | Conditional on qualified controls, observed intervention and no competing dependencies; no automatic serial policy. |
| Intervention opportunity | `lo-origin-opportunity-4*e>0`, RAW peer-delay/baseline checks and identified causal signals (`:423–465`). | Must separate actual delay from ordinary work opportunity; shrinking one allowance does not supply missing native causality. |
| Disturbance isolation across profiles | Completion/join/device endpoints translated by host offset plus mixed error; isolation error must fit the budget (`:518–531`). | Same-clock overlap alone cannot replace these cross-profile comparisons. |

The design condition `4*clock_error_ns < control_tolerance_ns < delay_ns` (`H/late_peer_plan.py`) gives a necessary configured ceiling below375,000ns for1.5ms tolerance. It is not sufficient and does not justify250,000ns.

### Independent control obstruction in the retained calibration

The lead directly inspected the raw landmarks; the reusable script reproduces the result byte-for-byte. No `interval_verdicts` call or changed-budget policy decision was run.

| Early/sham endpoint comparison | Largest D ns | Limiting landmark |
| --- | ---: | --- |
| rank1 / invocation1 | 1,546,511 | partial.1 device start |
| rank5 / invocation5 | 1,850,163 | join end |
| rank6 / invocation3 | 2,546,515 | join end |

These are3 of32 endpoint comparisons, covering3 of16 matched triples. Because D already exceeds1,500,000ns, `D+4e<tol` fails for every nonnegative e on these unchanged records. Among the other29 comparisons, rank3/invocation7 alone needs actual e **strictly below53,284ns**; that is only one cell's necessary condition, not a new global ceiling or sufficient pass.

All96 raw device geometries lack positive cross-lane kernel overlap; the largest pair margin is-30,240ns. Absence of overlap does not prove a serial lane policy. Only7/96 same-device allowances meet the frozen1000ns ceiling. All these rows are calibration-purpose, not registered policy-eligible captures. Current certificates/verdicts remain unchanged.

## 3. Actual long-CP2 e2e gaps

Classification: **established**, **repaired interface**, **correct refusal**, **missing physical evidence**, **later formal evidence**. Earlier successes below are saved evidence, not suites rerun here. File absence means absence at the current registry-selected local path, not a global cloud search.

| Consumer / e2e purpose | Established fact or exact missing input | Classification and consequence |
| --- | --- | --- |
| `target_timing_cases.resolve_allocation_bounds`; `target_dense_timing_matrix.unit_contract` | CP1 16/16 and CP2 56/56 allocation units already admitted below105min; historical sealed cold2 inventory remains exact. | **Established**, Criterion5 done. Allocation minutes are not step prices; do not repeat registration. |
| Shared A/B source and endpoint contracts | F031 accepted71 cases and2160 authentic A endpoints; A uses first-use API start, B first dependent device start. Historical A CLI still refuses foreign registration/instrument source. | **Repaired interface** plus **correct refusal**. Do not rewrite pins or infer full Criterion2. |
| `report_context_io_intervals.report_recording`, CLI | `case_name` and `--recording --case` already exist (`:115–118,153–163`). It needs ordinary released native/qualification evidence (`:60–111`). | Selector **established**; ticket's old selector statement is annotated as historical. Missing formal input is not a selector bug. |
| `attention_elapsed_plan.observer_rules/create_plan/read_plan`; `report_attention_landmarks.read_ledger`; interval report | No long deterministic case-bound observer rules/release at selected paths. Needs actual TE backend, layout, connections and rank-specific diagnostic launch ledgers (`attention_elapsed_plan.py:221–292`). | **Correct refusal / missing physical evidence**. Evidence-bound rule/reader work may follow observations; borrowing short-case rules is invalid. Full-window ledgers are later07 evidence. |
| `context_budget.read_profile`; `target_dense_residuals.explain_case`; `summarize_steps` | Long cases retain `diagnostic_bookkeeping=None`, native/fake residual policies None. Missing measured schedule/launch-ancestry bookkeeping refuses; residual output remains `qualified=False`. | **Correct refusal / missing physical evidence**, not demonstrated prediction error. Future measured rules may require scoped code/registry entries; no claim all production paths are already qualified. |
| `evaluate_t05_transport_sensitivity._transport`; `ReadinessBudget.service` | A lacks qualified post/release, clean negative-after-eligibility, comparable sham and directional-reference coverage. Retain incomplete warmups0/30, simultaneity8/9 (one6/10), probe/sham7/48, skew14/15 (one5/10), ten unsupported wave-pair entries and absent positive clean directional bounds. | **Missing physical evidence**. B mathematics cannot supply it.0.39ms remains extrapolated; A preparation remains deferred. |
| `context_readiness.interval_policy` | Needs decision-purpose registered-policy-eligible evidence, all ranks and admissible repeated controls (`:338–398`), not this calibration-purpose run. | **Correct refusal / missing physical evidence**. Clock precision, sham matching, real host/post holds and lane policy are separate needs. |
| `extract_regime_screen.screen` | Matched clean native/replay same-parent compute/elapsed measurements, calibrated boundaries, matching schedules and every rank (`:600–684`). | **Missing physical evidence**. The clean `screen_plan` path does not require elapsed-observer rules; accepted F031 entry is not a measured95% result. The95% ratio is only a pricing screen. |
| `ScreenInputs`, `alternatives`, `ScreenBudget.bind_strategy`; `t05_spending_evidence.approved_axes` | Independently justified same-case bounds for **device_ms, issue_ms, post_lag_ms, lane_regimes, traffic_residual_ms**, plus qualified transport. `BOUNDS_APPROVALS` remains empty. | **Missing physical evidence / correct refusal**. A tail cannot repair a failed cell floor. Width remains unknown, not zero or a guessed range. |
| `graph_from_capture`; `t05_spending_evidence.deterministic_capture` | Deterministic structural capture already exists; its same-case non-CP/graph release is not registered (`CAPTURE_RELEASES` empty). | Existing structure **established**, approval **correctly absent**. Review/binding of exact existing evidence may be possible later; absence of approval is not proof another structural capture is needed. Default timing cannot qualify deterministic spending. |
| `target_dense_timing_matrix.prerequisites/released_native_reference/prepare_matrix` | Current selected CP1/CP2 formal owner, business, verifier, qualification and native timing slots are absent. CP2 ordinary structural CPU readiness exists. | **Later formal evidence**, real dependency on05 then06/07. Representative ranks0/2/4/7 over a short window are not eight ranks×15 steps. CP1 needs all four ranks. |
| `context_readiness.evaluate/freeze/read`; `analyze_target_dense_q6.read_formal_budget` | Released operands plus all-rank strict/local ledgers, separate directed transport and typed policy; wait-free local prices from ordinals5–9, held-out10–14, frozen before native acceptance data. Old GPU-union and report-only outputs cannot become formal prices. | **Later formal evidence**,07 supplies operands/strict evidence and08 prices/comparison after06. Preserve compute≤5%, step≤10%,5 warmup+10 measured×3 repetitions, all samples retained. |

Key sources: `target_timing_cases.py:87–90,283–317,490–543`; `target_dense_timing_matrix.py:248–266,409–456,632–662,741–817`; `context_budget.py:427–434,612–613`; `target_dense_residuals.py:312–324`; `evaluate_t05_transport_sensitivity.py:362–370,403–549,613–684`; `context_readiness.py:551–560,678–719`; `t05_spending_evidence.py:15,48–168`. Protected spending code is unchanged.

## 4. Stop boundary and next decision

**Recommended disposition: retain the current contract, record these specific missing facts, and stop this execution.** No production repair is supported by the observed arithmetic. The conditional envelope is a method candidate only; the current independent-precision requirement is not satisfied by relabelling it.

A later proposal would first have to state which clock assumptions can be justified independently, what independent validation must establish, and why that revised certificate answers the actual hold/control/isolation predicates. Any adoption changes the measurement contract and requires separate approval. This report does not set a ceiling, design a new sampler/control, or authorize capture. Even a future accepted B certificate cannot close A's missing measurements, the five sensitivity axes, the clean screen or formal all-rank operands/prices.

No actual long-CP2 e2e prediction/measurement comparison was performed; no error percentage or sensitivity interval is inferred. The prior Dense baseline pass and Qwen failures remain separate results. The target remains deterministic32-layer S4096/TP1/PP4/CP2/world8 with four CP pairs, frozen Megatron Core0.20.0/685fb8b, and a matched CP1/world4 control. Original1000ns failure, provisional250000ns status, unknown spending width and both empty approval sets remain.
