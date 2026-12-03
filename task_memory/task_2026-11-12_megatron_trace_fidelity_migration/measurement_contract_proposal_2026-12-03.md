# Approved empirical acceptance-contract decision

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-03 | User selected “按独立实测验收”; the disclosed contract direction is approved. Implementation, verification and each GPU budget remain separate pending work. |
| 2026-12-03 | Prepared the explicit contract decision after primary-source and actual-endpoint feasibility work. Proposal only; not an approval or implementation. |

## Decision and approval

**User approved:** in the focused grilling question the user selected **“按独立实测验收 (Recommended)”**, after disclosure of the changed clock/mechanism/sensitivity prerequisites, the narrower scientific claim, unchanged5%/10% targets and staged-budget requirement. The table below is the approved direction, not a claim that its code, evidence or experiments are already complete. The exact Q&A is in `requirements.md`.

The user requires continuous completion of all tickets. Existing source and arithmetic work found no clock implementation defect. The inspected official documentation does not establish the needed endpoint accuracy/rate guarantee. Direct host/Work/Event observations support some semantic statements but cannot independently identify all actual kernel starts, ends and overlaps. See `clock_timestamp_sources_2026-12-03.md` and `clock_endpoint_feasibility_2026-12-03.md`.

An unchanged clock capture, a 250000ns ceiling, deleting held slack, adding nearby markers, or substituting outstanding Work for kernel occupancy does not supply that missing fact. None is a proposed repair.

**Approved direction:** qualify the registered simulator by independently frozen predictions against declared measured observables, retaining compute <=5% and unprofiled step <=10%, instead of requiring independently certified physical endpoints and complete causal classifications before an accuracy experiment. This narrows the scientific claim and changes auxiliary admission requirements. It does not establish physical clock precision or approve a GPU budget.

## Exact proposed changes and invariants

| Current requirement | Approved disposition to implement |
| --- | --- |
| Ticket05 Criterion7 requires accepted clock/lane evidence for price/policy admission. | Retain old clock FAIL and unresolved mechanism classifications as unknown. Permit a separately identified empirical comparison whose model assumptions and candidate policies are declared and frozen before held-out native acceptance is opened. Do not label an assumed policy as measured/qualified or silently choose serial. |
| Ticket05 Criterion9 uses independently approved sensitivity bounds and <=5% width as a precondition to spending. | Replace that mandatory precondition for the empirical route with explicit, staged resource approval and transparent uncertainty reporting. Keep unestablished sensitivity width unknown. Do not insert fabricated approvals into `BOUNDS_APPROVALS`, label unknown width <=5%, or claim the old spending gate passed. A bounded budget may fund a falsifiable experiment that later fails. |
| Ticket05 Criterion2 and downstream consumers require the current evidence contract. | Make only the necessary, explicit consumer/registry-contract adjustments for the approved claim. Preserve case binding, ownership, causality, all-rank coverage, numeric input qualification and immutable source/evidence identities. No generic bypass or compatibility exemption. |
| Criterion6 needs real transport evidence; formal cases need real qualified operands/prices. | Still required. No extrapolated 0.39ms transport price, placeholder attention cost, invented host cost or borrowed short-case evidence. The method must state which actual observable each measurement supports and what remains unverified. |
| Compute <=5%, step <=10%; fixed matched workload and all samples. | Unchanged. Compute acceptance is agreement with the declared launch-attributed native GPU-active observable, not a newly proven SI-time/physical endpoint guarantee. Step reference remains matched unprofiled native step timing. |
| Formal protocol and independence. | Unchanged: 5 warmup +10 measured steps x3 repetitions; required CP1 ranks0–3 and CP2 ranks0–7; price ordinals5–9, held-out10–14; freeze predictions/method before native acceptance is opened; all cells/repetitions retained, no scaling/trimming or post hoc winning-policy selection. |
| Allocation and experiment authorization. | Existing limits remain. Each new GPU slice needs a concrete prepared-input/resource/time/storage proposal and explicit approval. This decision does not authorize all formal captures, a retry loop, or unlimited resources. |

If several policy assumptions remain supportable, their treatment must be fixed before validation: report the declared candidates/interval without selecting a winner from held-out outcomes. A failed numerical cell remains failed; an unmeasured mechanism remains unknown even when numerical agreement passes.

Update the effective ticket criteria and admission contract explicitly before implementing or running the route. Preserve original criteria/history and negative artifacts as historical requirements/results; do not retroactively mark the old contract passed. The protected spending module and approval sets remain unchanged during this decision phase; the implementation proposal must identify any affected consumer/interface rather than silently bypassing it.

## Retained alternative, not selected

Retain independently bounded physical timing as mandatory. This is the stronger claim and preserves the existing criteria unchanged. The current primitives cannot complete it; the next necessary input is an applicable external device-endpoint reference or independently justified instrument guarantee, not another marker-density adjustment. A user-provided applicable guarantee/reference would change the recommendation. Independent A CPU work may continue, but no claim that the blocked criteria are complete is made.

## What the approval does not settle

- It approves the disclosed contract direction, not an implemented/reviewed method, a clock-v2 release, or a policy certificate.
- It does not make A's missing transport evidence or the later all-rank measurements disappear.
- It does not choose a concrete price-model implementation or authorize a large interface refactor before its scoped design is inspected.
- It does not decide whether the old short Ticket01 regression should be freshly recorded; its recorded input deletion and stale qualification must be accounted for separately.
- It does not promise that the simulator will meet 5%/10%. It defines a test that can genuinely fail without falsely asserting unavailable physical-clock knowledge.
