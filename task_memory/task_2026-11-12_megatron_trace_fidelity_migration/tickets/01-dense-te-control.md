# 01: Dense Transformer Engine control at CP1

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-07 | Superseded by the Phase M to Phase C topology: retain only the short `seq=256` result as historical/regression evidence; formal long-shape CP1 control is owned by Ticket06, and this ticket has no downstream blocking edge. |
| 2026-12-06 | Confirmed through the read-only remote task-root audit that CP1 formal native-input stores are absent; retained `op1128a` pilot stores cannot satisfy the fresh formal-input requirement. |
| 2026-12-05 | Completed source-bound CPU readiness for the short case and six PP4 cases; formal replay, fresh native inputs and matched comparison remain open. |
| 2026-12-05 | Reconciled the partial CPU preparation: dataset/cache and local runtime checks passed, while source-bound readiness needs a fresh publication under new evidence identities; this can proceed without GPU allocation. |
| 2026-12-03 | Corrected current readiness using the recorded input deletion, missing flag qualification and changed source pins; the remaining short regression requires fresh inputs. |

**Historical scope only:** this ticket records the short `seq=256` Transformer Engine control at
`CP=1` for historical and regression evidence. It is superseded as the formal control for the long
context-parallel work. The formal long-shape CP1 control is owned by Ticket06. The deleted short `447`
GiB store is not recreated or promoted, and this ticket does not block Ticket03, Ticket06, Ticket07,
or Ticket08.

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

The historical ticket once described registration, CPU qualification and a measured report as
inputs to Tickets02 and03. That dependency wording is superseded. Those records remain historical
context only; the active long-shape route starts from the Phase M gate and uses Ticket06/07/08 for its
formal control, qualification and prediction criteria.

**Active dependency:** none. This superseded ticket has no downstream blocking edge.

**Status:** superseded — retain the short `seq=256` registration, CPU preparation, receipts and
historical evidence for regression and attribution context. Do not schedule new formal capture, replay or
matched numerical work under this ticket.

**Historical prerequisite state,2026-12-06:** the retained November27 cleanup record reports deletion of this case's447-GiB native operand store. Its old qualification lacks the dataloader flag send now required by replay, so fresh native inputs and qualification remain necessary. The December5 source-bound CPU readiness is complete as documented below; it does not restore the deleted store or replace that qualification. See `ticket01_replay_prerequisites_2026-12-03.md`. This regression remains off the long-case critical path. A new capture budget is not approved; the old replay-only allowance excludes that additional cost.


**Remote visibility audit,2026-12-06:** the personal cloud task root does not contain either expected CP1 formal native-input store (`target_dense_te_cp1_native_inputs_20261125cp1inputs` or `target_dense_te_cp1_native_inputs_20261126cp1formal4`). The retained CP1/CP2 `op1128a` stores are two-step pilot artifacts with `formal_eligible=false`, and 26 of 1,892 unique pilot source pins differ from the current tree. They remain historical evidence and cannot satisfy this ticket's fresh formal-input, qualification or replay requirements. Evidence: `test_report_2026-12-06_remote_native_input_visibility_audit.md`.

**Historical CPU readiness,2026-12-05:** after registering native marker `20261205cp1`, operand identity
`20261205cp1operands` and readiness identity `20261205cp1readiness`, the existing
`prepare_target_dense_overlap_timing_cpu.py --case dense_te_cp1` path passed and published source-bound
records. The short case and six PP4 cases have14 independently verified readiness/receipt records
covering 1,724 unique source paths, including 1,653 target assets. See
`test_report_2026-12-05_ticket01_cpu_readiness.md`. This verifies CPU preparation only; fresh native
inputs/qualification, formal replay and the matched report remain open, and no GPU operation is authorized.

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
- [x] Historical native capture and resolved configuration evidence record Transformer Engine
      attention, sequence parallelism off, and one context-parallel rank.
- [ ] Historical formal replay was never completed; this remains an open historical regression
      item and is not an active prerequisite for the long CP route. The trace replays through the formal
      simulator entry point and the step simulates to
      completion, with the pipeline payload bytes matching between native send, native receive and
      the simulator.
- [ ] The matched per-rank numerical report is published for every rank and repetition under the
      established protocol, with absolute and relative errors and untrimmed samples. A failure is an
      acceptable outcome; an undiagnosed failure is not. The report includes, per rank, the native and
      replay difference between GPU activity and the union of active intervals, so ticket 03 has a
      one-rank-per-stage reference for that quantity.
- [ ] The report states plainly whether this case is a passing control or a measured-and-diagnosed
      one, so later tickets cite it correctly.
