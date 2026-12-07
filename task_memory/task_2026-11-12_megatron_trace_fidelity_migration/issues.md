# Issues

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Assigned concrete legacy blockers to09-11 and the authorized NCCL contract repair to Phase C05b; corrected stale approval wording. |
| 2026-12-04 | Rechecked I007 against the registered recipe and platform rule; source-level clearing is confirmed, while the previously cited archived rank sample was unavailable for this resume and is not treated as newly verified. |
| 2026-12-03 | Found a concrete A preflight conflict: its closed NCCL environment erases platform values; changing that registered acquisition/reader contract awaits a focused user decision. |
| 2026-12-03 | Adopted the narrower empirical claim; I006 remains unresolved physically but no longer blocks that route, and the A initialization repair is CPU-verified. |
| 2026-12-03 | User reopened A CPU measurement preparation; I004/I006 remain open and new GPU/contract decisions remain separate. |
| 2026-12-03 | Recorded A's user-deferred negative transport result (I004), verified runtime recovery (I005), and independently reviewed mixed-clock precision blocker (I006). |
| 2026-11-26 | First record. Two group-vocabulary defects found in the four-stage context-parallel capture: the gradient all-reduce and the embedding all-reduce both carry labels that name a different parallelism than the group they actually run on. |
| 2026-11-26 | Added I003: every strict single-GPU replay child of the memory screen fails at four pipeline stages, with the candidate causes the lead could rule out from local evidence. |
| 2026-11-26 | I003 root causes recorded from the children's full logs: interior stages skip training because the replay does not deliver rank 0's train flag; boundary stages are refused because native gradients are not repeatable between runs at this sequence length. |
| 2026-11-27 | Corrections from review `c08c7635`, each checked against the source by the lead. I001 is narrowed to an optional backend the registered path does not use. I002 is withdrawn: it misread the simulator's `ep` label, which means the embedding group. The shared repair proposal is withdrawn. I003 gains the decided repair for cause A, the decided judging rule for cause B, a corrected description of where the context-parallel-2 case is refused, and a clearer line between what was observed and what was inferred. |
| 2026-11-28 | I003: cause A (`348c552`) verified fixed on real H800 hardware during memory-pilot rung `mp1128a` across both CP1 (`rank1`, `rank2`) and CP2 (`rank2`, `rank4`) interior stages. Deterministic qualification (`cp2-deterministic-qual`) passed CPU verification and entered closure review. |
| 2026-11-28 | I003 **closed** on real H800 hardware (`test_report_2026-11-28_deterministic_qualification_h800.md`): 29/29 RJobs succeeded with zero restarts; both `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det` released `verdict="fit"` with 16/16 exact zero-tolerance bit-for-bit strict single-GPU replays across both repetitions and interior/boundary stages under `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`. |
| 2026-11-27 | I003: cause A repaired on CPU (`348c552`); cause B located by the one-card probe as the default attention backward at 4,096 tokens, repeatable under the deterministic setting (`c9c923f`). |

## I007: A's closed environment conflicts with preserving platform NCCL settings

**Status:** open implementation, owned by Phase C05b after MG. The current accepted execution authorizes preserving platform NCCL_* and binding observed environment identity; no further user decision is needed for this compliance repair. Historical measurement meaning and failed results stay unchanged.

`submit_cp_p2p_benchmark.py::plan` clears every `NCCL_*` variable, then supplies exactly the three entries in `cp_p2p_protocol.TARGET_TRANSPORT`. The worker and analyzer require that exact three-entry environment. The platform rule requires preserving injected NCCL values for distributed jobs, so this recipe conflicts with the current platform rule at source level. A previous note cited `archive/samples/rank0.json:127` with `NCCL_IB_DISABLE="0"`; that archived sample was not present in the resumed workspace and has not been re-opened in this checkpoint. Do not treat that specific sample value as newly verified. In either case, the recipe alone does not prove a latency effect or invalidate all old observations.

Simply removing the unset loop would leave the worker/reader refusing preserved extra settings; allowing arbitrary unbound settings would weaken provenance. Recommended change: preserve platform values, explicitly record and bind the actual communication environment and observed intranode route through the existing A plan/worker/reader, and require compatibility with subsequent native measurements before using its prices. Do not overwrite a conflicting inherited value; refuse if required observation or route evidence cannot be collected. Keep measurement meaning, Work/consumer identity, thresholds, all waves and historical negatives unchanged. The accepted ticket plan assigns this concrete change to05b; verify the producer, worker and reader together before acquisition. Alternative: defer A acquisition while independent empirical software work proceeds.

## I006: complete calibration does not establish the required mixed-clock bound

**Status:** unresolved physical-accuracy limitation, independently reviewed. After the user's2026-12-03 empirical-contract decision, independent physical clock precision is no longer a hard prerequisite for that specifically identified route. The failed acquisition certificate remains failed; this issue is not physically solved. Owner: Track B / revised Criterion7 contract and uncertainty disclosure.

Native extraction/recompute agree byte-for-byte:48slots/96endpoints,12perrank and96 certificate pairs; all16 matched triples refuse the frozen1000ns budget. All96 mixed bounds exceed1000ns and37 exceed the provisional250000ns. Max certified same-device/mixed/isolation bounds are57697/25529564/25540582ns. These are conservative error bounds, not observed absolute clock offsets. The report preserves actual bracket/residual/held-out evidence and leaves underlying scheduling causes unknown. See `test_report_2026-12-03_calibration_20261203cal02.md` and `review_calibration_20261203cal02.md`, published on B as `a40e63d`. Review `678df65d` returned `no_findings`; lead acceptance covers truthful negative publication, not any precision/policy gate.

Do not raise the ceiling, register clock-v2 or infer physical policy qualification. Primary-source and endpoint-feasibility investigations are complete: no supported drop-in certificate was found. The user instead approved the narrower empirical claim in `measurement_contract_proposal_2026-12-03.md`; implement its separate measured-versus-assumed contract without changing the original verdict. No new GPU run follows from that decision alone.

## I005: calibration cannot identify the loaded CUDA runtime

**Status:** closed as an acquisition defect. Repair accepted/published as `dad3653`; fresh `20261203cal02` completed successfully on8H800, with source release and42-file archive authenticated. P3/Q3 targeted tests and independent review `dffade09` verify the resolver repair. Subsequent native extraction and measured-result review are complete; the separate precision failure is I006, not recurrence of this runtime exception. No clock-v2/Criterion7 or policy acceptance is inferred. The already-accepted C Criterion5 is unchanged; do not reopen the full r20 closure review.

**Observed:** `20261202cal01`, RJob `exp-1203-163835-999870`, ran on `gpu-h800-0260` and Failed at 10:29:52 UTC, container/owner exit 1 and zero restarts. Ranks 0/1 first report `ValueError: Late peer: cannot identify the loaded CUDA runtime for calibration` from `_loaded_cudart`'s `len(paths) == 1` check. Six other ranks subsequently hit the 600,000-ms NCCL store timeout. All eight reports are incomplete, with zero calibration blocks; no profile inventory or clock bound exists. The retained cuDNN warning explicitly names both `libcudart.so.12` and `.13`; the absolute CUDA-12 path/origin remains unknown. Actual CPU co-loading reproduces the exception, while Torch's dependency-scoped symbols remain CUDA 13. Agent `23880ef8` repaired only that lookup and added the direct call-seam regression: two expected pre-fix failures, three post-fix P passes, actual single/dual-runtime probes green. Review `dffade09` covers this new two-file repair only; GPU stream/calibration correctness still awaits a fresh run.

**Evidence and disposition:** [calibration failure report](test_report_2026-12-03_calibration_failure_20261202cal01.md), 18/18 authentic cloud diagnostics, complete scoped platform RCA queries and 1,845/1,845 source hashes independently rechecked after release. Both launcher PIDs exited; the failed plan/receipt and all original logs are preserved. Agent `23880ef8` completed actual CPU red/green reproduction and the smallest runtime-resolution repair. No library installation, timeout adjustment or protocol/threshold change was made. The bounded fix review and fresh successful run establish this defect's closure; the earlier A/B/C closure evidence remains accepted within its stated limits.

## I004: h800_1128f does not establish a qualified 32 MiB transport bound

**Status:** open; blocks Ticket05 Criterion6 and the joint spending decision. **Updated user decision2026-12-03: A CPU preparation is reopened through “恢复必要准备”; new GPU capture still needs a concrete size/budget decision.** Preserve the negative result and thresholds while preparing the smallest evidence-backed change to the existing host-issued route. The prior investigation is in `transport_protocol_proposal_2026-12-03.md`; `transport_preparation_2026-12-03.md` records the completed fixed30-wave initialization repair. Independent review found only a missing token test assertion; its restoration passes64 cases and detects the injected corruption. This CPU result does not establish improved hardware measurements. The later empirical decision changes auxiliary admission, not the host-issued measurement meaning, wave denominators or floors. No device gate or unchanged recapture is authorized. Owner: Track A. The bounded analysis and independent review `680b4b5c` are complete (`no_findings` in the negative report); Track A published result commit is `face20a93e885308d38732a88ef4aa2c6bc3ebe9`.

**Observed evidence.** Track A's `test_report_2026-12-03_p2p_32mib_h800_1128f.md` and original analysis/evaluator JSONs authenticate all 51 archive members and 70 source pins. Analyzer `complete=false`, rc 2: warmup 0 misses the minimal common deadline by about 44.3 ms on every rank; warmup 30 has no provable positive service lower bound (release lower minus later post upper = -870,912 ns). The B repetition 1/orientation 1 simultaneity cell admits 6/10 against the fixed 8/10 floor. Only 7/48 probe/sham cells have all six required matched warm pairs. The D repetition 2 skew cell matches 5/10; ten wave/pair entries on seven waves have no prediction/approved residual coverage. The evaluator independently authenticates the report and refuses approval: width is unknown, not zero or a measured threshold exceedance.

**Inference limits.** Late receipts and post jitter are measured; an OS/root software cause has not been established. Negative interval subtraction is uncertainty, not negative physical transfer time. First-true observations cannot be repaired by polling later. Valid diagnostic medians do not qualify transport prices or consumer/critical-path deltas.

**Disposition.** Retain the complete negative result and previous 1128e evidence unchanged. Keep the analytical 0.39 ms term labelled extrapolated and the approval registries empty. No selected-wave retries, trimmed samples, relaxed floors, borrowed bounds or unconditional recapture. The single review confirms the negative result and conditions any new acquisition on a concrete prospective protocol change; it does not approve an unchanged retry. Hypothetical non-Nsight edge cases remain deferred and do not drive another review loop.

## I001: the gradient all-reduce runs on the data-parallel-with-context-parallel group, which the optional placement-aware cost backend does not have

**Status:** open but **not on the registered path**, narrowed 2026-11-27 on review `c08c7635` finding
F003. It does not block the numerical phase.

**Correction, 2026-11-27.** The text below describes a real incompatibility, but it is in a backend
this task's registered route does not select. The route that prices a captured step
(`tests/integration/megatron_fidelity/simulate_trace_step.py:176`) uses the `analytical` backend,
which prices a collective from its actual participants and bytes. The trace reader already resolves
the capture's `dp` label for a gradient bucket to the data-parallel-with-context-parallel groups
(`megatron-sim-engine/src/core/context_trace.py:162-166`, whose comment says so). The reviewer
replayed one captured step of the eight real traces through the registered entry: all 8 ranks
complete, 768 directed transfers and 1,628 of 1,628 children are accounted for, and rank 0's gradient
reduction on `[0, 1]` with 7,350,124,544 bytes enters the prediction. The failure described under
"Expected consequence" was reproduced only by calling the placement-aware `collective_sim` backend's
alignment guard directly. So this issue becomes a blocker only if that backend is selected. The
earlier statement that it "blocks the numerical phase" was wrong and is withdrawn. A structural pass
of the registered route is not evidence that its prices are accurate; that is ticket 08's question.

**What was observed.** In the real four-stage context-parallel-2 capture
(`exp-1127-014331-902793`, evidence in `test_report_2026-11-26_pp4_structural_fit.md`), every rank
records one gradient bucket all-reduce per step whose traced membership is its **context-parallel
pair**, labelled `group=dp`:

| Ranks | Label | Real members | Elements, float32 | Bytes |
|---|---|---|---:|---:|
| 0, 1 | `dp` | `[0, 1]` | 1,837,531,136 | 7,350,124,544 |
| 2, 3 | `dp` | `[2, 3]` | 1,611,038,720 | 6,444,154,880 |
| 4, 5 | `dp` | `[4, 5]` | 1,611,038,720 | 6,444,154,880 |
| 6, 7 | `dp` | `[6, 7]` | 1,820,762,112 | 7,283,048,448 |

These are the largest transfers in the step by a wide margin — about 6 to 6.9 GiB per rank per step,
against 3 GiB of context-parallel point-to-point traffic and 800 MiB of embedding reduction.

**Why the membership is right and the label is wrong.** Data parallelism is 1 in this geometry, so a
data-parallel group is a single rank and a data-parallel all-reduce would be a no-op. What actually
runs is Megatron's data-parallel-**with-context-parallel** group: the two context-parallel ranks hold
gradients computed from different sequence chunks of the same sample, so their gradients must be
summed. The traced membership `[0, 1]` is therefore correct and the label `dp` names a parallelism
whose degree is 1.

**Expected consequence, which has not yet been triggered.** The cost backend exposes group lists for
`mp`, `tp`, `dp`, `cp`, `exp`, `ep` and `dp_modulo_exp` only
(`megatron-sim-engine/src/core/cc_backend/collective_sim_backend.py:550-565`). There is no
data-parallel-with-context-parallel kind. Two paths then misread the transfer:

1. `collective_sim_backend.py:651-659` validates the traced membership against the group partition
   for the label and raises when it does not match. `strict_mpu_alignment` defaults to **true**
   (`collective_sim_backend.py:228`, `simulator_config.py:143`), so with data parallelism 1 the
   `dp` partition is singletons, `{0, 1}` matches none, and pricing this transfer raises
   `comm_group does not align with mpu_info group partition for placement-aware mode`.
2. `op_mapping.py:55-63` maps the label `dp` to the `DP` domain, so even without the alignment check
   the transfer is priced in the wrong domain.

This is a loud failure rather than a silent wrong number, which is the better of the two, but it
blocks the numerical phase: this transfer is the biggest single cost in the step and it appears only
when context parallelism is above 1.

**Confirmed against the control case, 2026-11-26.** The control case's CPU qualification report
(`target_dense_te_cp1_s4096_pp4_operands_20261126cp1s4096pp4operands_pilot2.json`) lists every
reduction it captured, so this needed no further GPU time. At context parallelism 1 the same gradient
bucket reduction is issued, but on a **single-member group**, and the element counts are identical to
the context-parallel-2 case stage for stage:

| Pipeline stage | Control, context parallelism 1 | Experiment, context parallelism 2 | Elements |
|---|---|---|---:|
| 0 | members `[0]` | members `[0, 1]` | 1,837,531,136 |
| 1 | members `[1]` | members `[2, 3]` | 1,611,038,720 |
| 2 | members `[2]` | members `[4, 5]` | 1,611,038,720 |
| 3 | members `[3]` | members `[6, 7]` | 1,820,762,112 |

This is the observation the claim needed, and it is stronger than the original prediction. The group is
not absent at context parallelism 1; it is a group of one, which makes the reduction a no-op and
carries no traffic. The per-stage element counts are equal across the two cases, which is what
Megatron's grouping rule requires: context parallelism changes the *membership* of the gradient
reduction group without changing what each stage owns. So the traffic exists only because context
parallelism is above 1, while the collective itself is present either way.

The same report also shows the tied word-embedding reduction of I002 at context parallelism 1, with
shape `[51200, 4096]` on members `[0, 3]` — the first and last pipeline stage, matching `[0, 6]` and
`[1, 7]` in the experiment case. This confirms I002's scope note: that defect needs only a pipeline
degree above 1, not context parallelism.

## I003: every strict single-GPU replay child fails at four pipeline stages

**Status:** **closed 2026-11-28** on real H800 hardware (`test_report_2026-11-28_deterministic_qualification_h800.md`). Both default-kernel memory pilots (`mp1128a` CP1 + `mp1128b` CP2, 12/12 `fit` each) and both deterministic numerical qualification screens (`dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det`, 12/12 `fit` each, 16/16 exact zero-tolerance strict single-GPU replays across interior and boundary stages, 29/29 RJobs `Succeeded`, zero restarts) completed and published `verdict="fit"`. Historical `long_fit_pilot2.json` remains untouched (`unverified`).

**What was observed.** The memory screen runs three measurement modes. The two distributed modes pass
and the strict mode fails, in all eight of its children:

| Mode | Children | Verdict | Return code | Peak reported |
|---|---:|---|---:|---|
| timing-off | 2 | `fit` | 0 | board peak 54,169 MiB |
| native profiled | 2 | `fit` | 0 | board peak 54,197 MiB |
| strict replay | 8 | `unverified` | 1 | none |

Every strict child reports `reason` `Workload failed without a CUDA OOM witness`,
`execution_completed` false, no collected sources and no memory observation. The eight children are
four pipeline ranks times two repetitions, they ran on different nodes, and they fail identically, so
this is systematic rather than a bad card. For comparison, a passing child reports
`completed_steps` 2 with an empty error list.

**The screen's handling is correct.** A harness fault must not be read as a memory verdict. The screen
marks only its own child `unverified`, which does not advance the fit ladder, and healthy work
continues; it did not cancel the run or report `non-fit`. That is the soft-gate behaviour the
large-run rule requires, and it held on first contact with a real failure.

**What this does and does not cost.** The fit question itself is already answered by the structural
capture and the four distributed children, which measured the real peaks. What the rung cannot say
while this is open is the stronger sentence "every repetition of every mode fits", because the strict
mode produced no memory evidence at all.

**Ruled out from local evidence.** Each of these was checked against the receipts and the source, not
assumed:

| Candidate | Why it is not the cause |
|---|---|
| Malformed child command | 17 well-formed arguments; paths consistent with the recorder and the screen |
| Missing or truncated qualification report | 36,292 bytes, `passed` true, `execution_completed` true |
| Qualification bound to another pilot window | report `case`, `native_directory` and `pilot_steps` equal the child's arguments exactly |
| Qualification changed after its release | recorded `qualification_sha256` `f87d8863…` equals the file's actual digest |
| Wrong fit window | `FIT_STEPS` is 2, the case's `pilot_steps` is 2, and the case is on the registered ladder |
| Any argument-validation failure | every such path calls `parser.error`, which exits 2; the children exit 1 |
| Missing ring schedule for a four-member sum | the only four-member reductions in this capture are scalars, which take the scalar-schedule path, and that schedule is present and covers both steps |
| Non-sum scalar reductions without a schedule | integer sums and min/max scalars are order-independent and bypass the schedule by `exact_scalar_reduction` |
| Unpublished gradient bucket layout | `ddp_bucket` is only recorded when the recorder was given a bucket binding, which only an overlap case does, so the bucket branch is not reached |

**The actual failure, read from the children's own logs.** The eight children do not fail in one way.
They fail in exactly two ways, and the split follows the role of the pipeline stage:

| Ranks | Pipeline stage | Exception | Raised at |
|---|---|---|---|
| 1, 2 | interior | `Fake pipeline schedule did not consume all native steps` | `target_dense_replay.py:156` |
| 0, 3 | first and last | `Fake local collective input differs from native; replay refused` | `dense_reduction_replay.py:248` |

Both repetitions produce the same message on the same rank, so each symptom is reproducible and tied
to the stage's position rather than to a node or a run.

**The two symptoms have two separate causes.** The earlier reading, that one defect in how the replay
models a four-stage schedule produces both, was an inference and the full logs disprove it. The logs
of one interior rank, the first rank and the last rank were read whole on 2026-11-26 (copies in
`/data/ycfeng/tmp/ds4_runs/cp2-pp4-strictlog-1126b/scratch`).

### Cause A, interior stages: the replay never starts training

**Observed.** The interior rank's log has no training iteration line and goes straight to
`validation loss at iteration 0 on validation set`. Its only traceback is the check that runs after
`pretrain` returns. So the interior rank completed **zero** training steps: it did not fail inside
training, it skipped training.

**Why.** Megatron decides whether to train from a three-value flag tensor
(`megatron/training/training.py:6116-6128` in the pinned target). A rank sets its own train flag only
if it built a training data loader, and only the first and last pipeline stage build one
(`pretrain_gpt.py:404-412`). Every rank then receives rank 0's flags through
`torch.distributed.broadcast(flags, 0)`. In a real run that broadcast is what tells an interior stage
to train. The strict replay runs one rank alone on the target's own `--fake-process-group` transport,
where a broadcast delivers nothing, so the interior rank keeps its own flags — train off, validation
on — and `pretrain` skips the training loop and returns cleanly.

**Why this geometry is the first to show it.** Interior stages exist only when the pipeline degree
exceeds two. Every earlier case had two stages, both of which own a data loader.

**Repair.** The replay has to deliver what the native broadcast delivered. This is a defect in the
replay harness, not in the hijack and not in the simulator.

**Repair decided 2026-11-27, on review `c08c7635` finding F002.** The native recorder records the
three flag values rank 0 sent, and the replay delivers them at that one broadcast call, into the
tensor the target passed, so that the target's own code computes `args.do_train`, `args.do_valid`,
`args.do_test` and its training state. Rank 0 recomputes and compares instead of being overwritten.
A missing, repeated, wrong-source or unconsumed record is refused.

The simpler repair the lead had in mind, setting the three arguments before the target starts, is
rejected. The target computes each as `getattr(args, name, False) or flag`, so a pre-set value can
only turn a flag on. If rank 0 sent train on, validation off, test on, and the interior rank's own
flags were train off, validation on, test off, the real broadcast yields on, off, on, while
pre-setting yields on, **on**, on. Pre-setting would also keep training running if a future target
stopped broadcasting, which hides the very regression the replay exists to catch.

**Evidence gap.** The existing pilot recordings do not contain the three raw values, so the strict
children cannot be repaired against the old recording: the recorder has to run again.

### Cause B, first and last stage: native gradients are not repeatable at this sequence length

**Observed, three facts.**

1. Both boundary ranks fail inside their first training step, at the gradient bucket reduction
   (`param_and_grad_buffer.py:791`, reached through `finish_grad_sync`). The shape and dtype
   pre-check passes, so the tensor has the right layout and different values. Each child's own
   partial audit confirms it ran all four forward and four backward passes of that step first.
2. On the last stage, the native record puts twelve forward-phase reductions before the gradient
   bucket — the per-token `(4096, 1)` loss reductions, three for each of four microbatches. The replay
   passed all twelve under the existing equality check and failed on the thirteenth, the bucket. So
   the twelve forward reductions that are checked agree with native. That is narrower than "the whole
   forward pass is bit-identical": only these reductions were compared, and the check treats positive
   and negative zero as equal.
3. Five native runs of this same case, with the same seed, exist: the recorder and the four
   distributed measurement children. Their printed loss agrees digit for digit, and their printed
   gradient norm does not:

| Native run | Iteration 1 loss | Iteration 1 gradient norm | Iteration 2 loss | Iteration 2 gradient norm |
|---|---:|---:|---:|---:|
| recorder | 1.167343E+01 | 15.065 | 1.167694E+01 | 14.263 |
| timing-off, repetition 0 | 1.167343E+01 | 15.065 | 1.167694E+01 | 14.264 |
| timing-off, repetition 1 | 1.167343E+01 | 15.065 | 1.167694E+01 | 14.263 |
| native profiled, repetition 0 | 1.167343E+01 | **15.067** | 1.167694E+01 | 14.264 |
| native profiled, repetition 1 | 1.167343E+01 | 15.065 | 1.167694E+01 | **14.265** |

The iteration 1 gradient norm is computed before any weight update, so it depends on one forward and
one backward pass from identical weights and identical data. It still differs between runs.

**What follows, and how far.** The printed native gradient norm varies between runs that share a
seed, which is enough to doubt that a bitwise gradient check against one recording can be relied on
to pass. It is **not** yet shown that the gradient tensors themselves differ between native runs, or
by how much: a printed norm is rounded, and the norm computation could itself contribute. Nor does
"not repeatable" mean "never equal". These three facts locate the refusal; they are not an
element-by-element comparison between two native runs.

**Why the short cases never showed it — an inference, weaker than first written.** The short
Transformer Engine cases replay bitwise at 256 tokens. They differ from the long case in more than
sequence length: two pipeline stages against four, a different world size, and 2,048 against 4,096
maximum positions. So "something that depends on size" is a hypothesis and not a deduction.

**Leading suspect, not yet observed.** Transformer Engine's attention backward. The installed version
(2.20.2) chooses between a deterministic and a non-deterministic attention algorithm when the
attention module is *constructed* (`dot_product_attention.py:949-951`), from the environment variable
`NVTE_ALLOW_NONDETERMINISTIC_ALGO` or from PyTorch's deterministic flag at that moment. The default
allows the non-deterministic one. The harness's existing `deterministic_backward` case option turns
PyTorch's flag on only around the training step, after the model is built, so it would not reach this
choice even if the case enabled it. A one-card probe that repeats one stage's backward pass with the
variable set each way, at 256 and at 4,096 tokens, turns this suspicion into an observation.

**A second defect could still be hiding behind this one.** Non-repeatable native gradients are
sufficient to explain the refusal, which is not the same as showing nothing else is wrong. The
refusal reports no numbers, so the size of the difference is unknown. The repair therefore includes
making the refusal say which reduction it refused and how far apart the two tensors are.

**The context-parallel-2 case fails in a consistent place, read from a summary and not yet from its
own tensors.** Its interior ranks 2 and 4 stop with `CP rank unknown exchange step 0: incomplete run`,
which is the context-parallel operand reader noticing that no training step ran: cause A. Its
boundary ranks 0 and 7 stop on a digest mismatch at the backward **`dkv` send, round 1**, between the
context-parallel pairs `[0, 1]` and `[6, 7]`. The backward exchange sends two things in order
(`context_operands.py:38-46`): round 0 carries the *saved* key/value tensor from the forward pass,
and round 1 carries `dkv`, the first gradient. The refusal is at round 1, so the saved forward value
passed and the first gradient did not. An earlier wording here said "the first backward key/value
send", which pointed at the wrong round and is corrected on review finding F004. That this is the
same cause as the control case's bucket refusal is a reasonable reading and not an observation; the
evidence is the monitoring executor's log summary.

**The decision, made 2026-11-27.** The user adopted the lead's recommendation after review
`c08c7635` examined it (finding F001), with the review's limits attached:

1. **Memory evidence** comes from a separately named memory pilot that runs the default kernel and
   does the real work — forward, backward, the live local reduction with qualified peer operands,
   the optimizer update, and the same preloading and copying — and judges completed steps, finite
   values and the memory peak. It does not require the gradient to equal the recording. It keeps
   every check that does not depend on gradient values: sender-to-receiver byte equality of what was
   recorded, group, peer, round, shape, dtype, copy-before-consume and exhaustion. It has its own
   receipt version, and no formal reader may accept it. The rung measured on 2026-11-26 stays
   `unverified`; it is not relabelled.
2. **Numerical qualification** at 4,096 tokens uses the deterministic attention setting on both the
   native recording and the replay, as its own case, **only if** the one-card probe shows that the
   setting restores repeatability. If it does not, the search for the non-repeatable step continues
   and no threshold is loosened.
3. **Timing** of the default workload keeps the default kernel.
4. **No substitution between the two.** A deterministic-kernel receipt cannot fill a default-kernel
   slot or the reverse. Until the default configuration has matched-work evidence of its own, its
   timing is a characterization and ticket 08 does not publish a default-configuration pass on the
   strength of the deterministic qualification.

A tolerance on gradients was rejected: five printed norms are not an element-wise error bound, and a
wrong tensor with the same norm would pass.

**Probe result, 2026-11-27.** Job `exp-1127-151021-079347`, marker `i003probe02`, commit `c9c923f`,
observations in `native_backward_observations_i003probe02.json`. One H800, the first pipeline stage
(8 of 32 layers), one microbatch, two passes per cell in one process over identical inputs and
weights. At 256 tokens the two gradients are bitwise equal with either setting. At 4,096 tokens with
the default setting 1,280,775,699 of 1,837,531,136 gradient elements differ; with
`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` none differ. Forward outputs are equal in all four cells. So
the non-repeatable step is the default attention backward at this sequence length, it is a property
of that kernel and not a harness defect, and a bitwise replay of a default-kernel recording cannot
exist. The condition of point 2 of the decision is met. Not shown by the probe: equality across
processes and across cards under the deterministic setting; the first deterministic recording and
replay will show or refute it.

**Live H800 verification of Cause A, 2026-11-28.** During memory-pilot rung `mp1128a` (`test_report_2026-11-28_memory_pilot_h800_rung.md`), interior pipeline stages on both CP1 (`rank1`, `rank2`, reps 0 and 1) and CP2 (`rank2`, `rank4`, rep 0) received the recorded rank-0 dataloader broadcast flags in single-GPU replay, completed 2 full training steps, passed all work-audit checks, and reported `verdict='fit'`. Cause A is verified fixed on real hardware. I003 remains open only for Cause B's multi-rank deterministic qualification on H800 (`dense_te_cp{1,2}_s4096_pp4_det`, currently in closure CPU review).

**Consequence for the plan.** This is an accuracy-path defect, not a memory result, so it does not
change the fit conclusion or the geometry. It does block the strict mode's contribution to the rung,
and it must be fixed before the numerical phase relies on strict replay at four stages.

## I002: the embedding gradient all-reduce is labelled as expert-parallel

**Status:** **withdrawn 2026-11-27** on review `c08c7635` finding F003, confirmed by the lead in the
source. The text below is kept as the record of the mistake and should not be acted on.

**What was wrong.** This issue read the label `ep` as "expert-parallel". In this simulator's
vocabulary `ep` is the **embedding** group and `exp` is the expert group:
`megatron-sim-engine/src/core/static_graphs/parallel_group_manager.py:139-141` assigns
`ep_groups = groups_info['embedding_global_ranks']` and
`exp_groups = groups_info['expert_model_parallel_group']`. The hijack's label is therefore correct.
The reviewer called the placement-aware alignment guard with the real topology: `ep` with members
`[0, 6]` and `[1, 7]` is accepted, and a deliberately wrong `ep` with `[0, 1]` is refused, so the
alignment failure predicted below does not happen. In the registered `analytical` route the same
reduction, 838,860,800 bytes on `[0, 6]`, enters the prediction.

**What remains, as a separate and smaller question.** `op_mapping.py:20-28` maps both `ep` and `exp`
to the one price domain `EP`. Whether the embedding reduction should share a price domain with expert
traffic matters only for a backend that prices by domain, and is recorded here for whoever selects
one. It is not a defect on the registered path.

**What was observed.** Ranks 0 and 6, and ranks 1 and 7, each record one all-reduce of shape
`[51200, 4096]` float32 — 838,860,800 bytes, 800 MiB, measured at 5.42 ms — labelled `group=ep` with
traced membership `[0, 6]` and `[1, 7]`.

**What it really is.** 51,200 is the vocabulary size and 4,096 the hidden size, and ranks 0 and 6 are
the first and last pipeline stage within one context-parallel lane. This is the tied word-embedding
gradient reduction over Megatron's **embedding group**. Expert parallelism is 1 in this geometry, so
there is no expert-parallel traffic at all.

**Where the label comes from.** It is deliberate, not a fallthrough:
`megatron/profiler/core020_capture.py:783-786` carries a two-entry table pairing a finalization
function with a label, and pairs `_allreduce_embedding_grad` with `"ep"`. The neighbouring entry,
`_allreduce_non_tensor_model_parallel_grads` with `"tp"`, is correct.

**Expected consequence.** The same two paths as I001: the strict alignment check compares `{0, 6}`
against the expert-parallel partition and raises, and `op_mapping` prices the transfer in the `EP`
domain. Additionally `collective_sim_backend.py:598-602` substitutes the expert-parallel degree into
the placement arithmetic for an `ep`-labelled request, so the placement context is built from the
wrong dimension as well.

**Note on what already exists.** The simulator's static-graph layer already computes embedding group
membership, as `embedding_global_ranks` in
`megatron-sim-engine/src/core/static_graphs/sim_parallel_state.py:315-338`, and the scheduler has
`get_embedding_group`. The concept is present in the engine; it is the cost backend's group table
that lacks it.

## Proposed repair for I001 and I002: withdrawn 2026-11-27

The proposal that stood here was to make traced membership the thing the cost backend trusts, and to
relabel the two reductions in the hijack. It is withdrawn on review `c08c7635` finding F003, for
three reasons the lead checked:

1. I002 was a misreading, so one of the two relabellings would have made a correct label wrong.
2. Membership cannot by itself say what a transfer is. In this task's geometry the
   context-parallel groups and the data-parallel-with-context-parallel groups are the **same sets**,
   `[0, 1] [2, 3] [4, 5] [6, 7]`, so membership cannot distinguish an attention exchange from a
   gradient reduction. The trace reader's existing joint check of producer, label, primitive, bucket
   fields and ordered members (`context_trace.py:151-204`) is the stronger rule and stays.
3. Relabelling in the hijack would break that reader's frozen table of capture calls and make traces
   already captured unreadable, which is the cost the proposal claimed to avoid.

No change to the cost backend's alignment guard is proposed, so the confirmation the lead had asked
the user for is no longer needed. If the placement-aware backend is ever selected for this task, I001
is repaired then, with a versioned decoding so that existing traces stay usable.

**Scope note, superseded.** The earlier note here called both labels wrong. The embedding label is
correct, and the gradient label is resolved correctly by the registered trace reader. Both became reachable because the chosen geometry has four pipeline
stages and context parallelism 2, which is the geometry this task exists to support.


## I008: Phase M routing, D1 identity and B.4 simulator remain unverified

**Status:** open; owners09,10,11, then independent gate12. Shared allocation-v1 lacks the five
legacy cases and applies CP pilot evidence to non-CP routes. D1 observed optimizer phases create
UIDs absent from the complete trace. B.4 selection drops backward trigger dependencies and uses
a simulator configuration that refuses the captured gradient overlap. These are concrete Phase M
blockers; CPU fixes alone cannot close formal fidelity. CP-only H800 empirical export and the
15-step/10-trial transport-reader mismatch are parked in05a/05b and must not displace09-11.
