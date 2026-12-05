# 01: Dense Transformer Engine control at CP1

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-05 | Reconciled the partial CPU preparation: dataset/cache and local runtime checks passed, while source-bound readiness needs a fresh publication under new evidence identities; this can proceed without GPU allocation. |
| 2026-12-03 | Corrected current readiness using the recorded input deletion, missing flag qualification and changed source pins; the remaining short regression requires fresh inputs. |

**What to build:** a registered dense case that trains through Transformer Engine attention instead of
the local implementation, at one context-parallel rank, and goes the whole way through native capture,
trace, simulator replay and comparison. Context parallelism is unreachable without Transformer
Engine, so every later ticket's error is only attributable if a Transformer Engine case at the same
shape has already been measured on its own.

The case is dense, BF16, causal, one tensor-parallel rank, two pipeline stages, one expert-parallel
rank, one data-parallel rank, no sequence parallelism, no distributed optimizer and no gradient
overlap. The case registry gains a context-parallel dimension, set to one here, with existing cases
keeping their current behaviour and their current evidence paths untouched.

This ticket measures the Transformer Engine baseline on its own, and no more than that. The two
registered Transformer Engine cases today report raw numerical failures concentrated on the first
pipeline stage, diagnosed as several ranks of one stage waiting on each other, which compresses native
active time against an uncoupled single-GPU replay. This case has world two, so one rank per pipeline
stage, and cannot exhibit same-stage waiting by construction. It therefore does not settle whether the
context-parallel tickets can pass: two context-parallel ranks are the first shape here in which two
ranks of one stage wait on each other inside attention, and that risk is first measured in ticket 03.

The ticket has two parts with different dependants. Registration and CPU qualification unblock
ticket 02. The measured report is what ticket 03 needs for attribution.

**Blocked by:** None (can start immediately).

**Status:** in-progress — registration and CPU qualification done 2026-11-25; native operand capture
`exp-1125-163445-719031` succeeded on 2 H800 the same day; operand qualification and native timing
are recorded.

**Current prerequisite state,2026-12-03:** the retained November27 cleanup record reports deletion of
this case's447-GiB native operand store. Its old qualification lacks the dataloader flag send now
required by replay, and selected readiness source pins differ from current sources. Therefore this
is **not** a replay-only continuation; fresh native inputs/qualification and current CPU readiness
are required. Lead verified these decisive local facts after the inventory agent wrote its report
but ended aborted; no cloud existence query or new readiness certification was performed. See
`ticket01_replay_prerequisites_2026-12-03.md`. The user's all-ticket instruction reactivates this
remaining regression without making it a blocker of the long-case line. A new capture budget is
not yet approved; the old replay-only allowance excludes that additional cost.

**CPU readiness route,2026-12-05:** the independent dataset/cache-content and local runtime asset
checks were completed on 2026-12-03 (`ticket01_cpu_preparation_2026-12-03.md`). The source-bound
readiness publication itself was not refreshed after later source changes. Register fresh native,
operand and readiness identities first, then run the existing
`prepare_target_dense_overlap_timing_cpu.py --case dense_te_cp1` path. This CPU-only prerequisite
can proceed without GPU approval. It does not establish that the historical cloud store is present,
replace the missing dataloader flag qualification, or authorize fresh native capture and replay.

**Historical readiness,2026-11-26:** the replay matrix was not yet produced. Its prerequisite gate
had refused after branch consolidation generalized the constructor probe, then passed after readiness
was re-recorded at marker `20261126cp1formal4` with 1,707 qualified paths, verified independently of the executor that
produced it (2026-11-26). The recording order is fixed by the chain itself — the manifest certifies
the file that names the marker, so the registry edit comes first and the recording certifies that
content.

The replay matrix itself still needs a GPU allocation, and the earlier attempt was closed by the
platform's idle-GPU policy during a two-hour strict state replay with an idle card. The registered
duration bound for this case is 55 minutes strict and 104 minutes per replay repetition, inside the
105-minute cap that the 120-minute preemptible limit less a 15-minute margin allows.

**Scope note, 2026-11-26.** The user set the calibration sequence length to at least 2048 tokens per
context-parallel rank, so this case at sequence 256 is a short-context control and no longer the
attribution control for the numerical line. The long shape's control is
`tickets/06-long-te-control.md`, which is a separate case and cannot be satisfied by this one. The
remaining replay matrix here is a short-context Transformer Engine regression and historical
attribution result; it is off the long critical path and is scheduled only when a named short-context
consumer needs it.

- [x] The case is registered with its own name, its own evidence paths and a context-parallel
      dimension of one; no existing case's configuration, evidence identity, coarse operation counts
      or published results change.
- [x] Native capture runs on its own fresh evidence and the resolved configuration is read back from
      the run rather than assumed: Transformer Engine attention actually selected, sequence
      parallelism actually off, one context-parallel rank.
- [ ] The trace replays through the formal simulator entry point and the step simulates to
      completion, with the pipeline payload bytes matching between native send, native receive and
      the simulator.
- [ ] The matched per-rank numerical report is published for every rank and repetition under the
      established protocol, with absolute and relative errors and untrimmed samples. A failure is an
      acceptable outcome; an undiagnosed failure is not. The report includes, per rank, the native and
      replay difference between GPU activity and the union of active intervals, so ticket 03 has a
      one-rank-per-stage reference for that quantity.
- [ ] The report states plainly whether this case is a passing control or a measured-and-diagnosed
      one, so later tickets cite it correctly.
