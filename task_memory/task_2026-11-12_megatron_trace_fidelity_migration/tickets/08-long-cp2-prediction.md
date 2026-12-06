# 08: Long-sequence two-rank prediction, measured and published

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-07 | Made the active dependency explicit: Ticket08 requires 05b, 06 and 07; Ticket01 has no blocking edge. |
| 2026-12-03 | Applied the approved empirical acceptance claim while retaining all numerical thresholds, coverage, independence and diagnosed-failure requirements. |

**What to build:** the actual numerical answer the user asked for — a simulated per-rank compute cost
within 5% and a simulated step time within 10% of the native long-sequence two-rank run, or a
measured, attributed failure.

This is the ticket the whole context-parallel line exists to reach. It is separate from
qualification because the order is what makes the result honest: prices are measured and frozen
first, from the operand-qualified replay, and only then are the native acceptance cells opened. The
protocol is the registered one — five warm-up steps, ten measured steps, three repetitions, every
sample retained, no trimming and no scaling — and prices are pooled on the first half of the measured
steps and tested on the held-out second half.

At 256 this comparison was never published, because the predicted step moved by 18% depending on
where the unmeasured host issue time was assumed to sit, while device compute did not move at all.
**Scope of that 18%, labelled 2026-11-26 on review `b84469c3` finding F007:** it is a CPU *fixture*
result, not a job-level measurement. It comes from an eight-parent chain with a constructed
zero-service counterparty, on ranks 0 and 3, which are not context-parallel peers of each other, and
it has no complete-job denominator. Read it as evidence that the placement is not identifiable from
the scalars, which is what it does establish, and never as the spread that ticket 05's 5% spending
gate is measured against.
Whether that ambiguity survives at the long shape is the open question ticket 05's screen answers: if
the long case is device-dominated, the ambiguity shrinks; if it is not, the same wall is reached at a
shape that matters. Either outcome is a result. What is not acceptable is a number that looks right
because a factor was fitted to it.

Same-stage waiting is the specific risk this ticket is the first to be able to measure at the long
shape. Two context-parallel ranks of one pipeline stage wait on each other inside attention, and a
single-GPU replay shows none of that waiting. The registered Transformer Engine mixture-of-experts
control already failed exactly here, with 7.931 ms of native backward overlap against 0.000 ms on
replay and an active-time error above 10%. That is a demonstrated mechanism in a different case, not
a measurement of this one.

**Blocked by:** 05b, 06 and 07. Ticket05's 05a/05c work is upstream of 05b, while 05b is the
only Ticket05 sub-ticket that directly blocks this prediction ticket. Ticket01 is historical and has
no blocking edge.

**Status:** blocked pending 05b, 06 and 07.

**Approved contract,2026-12-03:** numerical agreement is against the declared launch-attributed
GPU-active and matched unprofiled native step observables; it does not establish independently bounded
physical endpoint accuracy. Clock/mechanism/sensitivity unknowns remain explicit. Ticket05b must supply the bounded empirical price/admission result and the applicable staged budget;
that result alone supplies neither the long control nor the CP2 qualification needed for this ticket.
The old1000ns failure is retained.

- [ ] Role service, host issue and release policy assumptions and the exclusion ranges are bound
      to the operand-qualified replay and declared observables. Pool prices on5–9 and test on10–14;
      freeze prices, method and policy-assumption treatment before any native acceptance is opened.
      Distinguish measured evidence from unknown mechanisms and assumed policies, with no post hoc
      winning-candidate selection. No native acceptance parent interval, modelled communication or
      fitted factor enters the prices; physical policy certification is not implied.
- [ ] The matched per-rank report is published for every rank, phase and repetition, comparing
      replay and native profiled compute independently for total, forward, backward and optimizer,
      with absolute and relative errors and every untrimmed sample. Each verdict uses its own
      within-repetition median. No failed rank or repetition is averaged away.
- [ ] The step comparison is published per repetition against the corresponding slowest native rank
      completion, with the predicted and actual values and both error forms.
- [ ] The report gives, per rank and repetition, the native and replay difference between summed
      GPU activity and the union of active intervals, set beside the long control's values and the
      registered Transformer Engine cases' values, and states whether available evidence identifies
      same-stage waiting or leaves it unknown. Summed-minus-union measures overlap in the declared
      instrument's activity records, not time spent waiting or independently certified physical
      overlap, and is reported as such.
- [ ] Any failure is attributed, using the long control, to either the Transformer Engine baseline
      at this sequence length or the context-parallel addition. An unattributed failure does not
      close this ticket, and a measured failure is a reportable outcome rather than a result to be
      adjusted until it passes.
