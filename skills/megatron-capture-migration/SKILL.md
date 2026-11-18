---
name: megatron-capture-migration
description: Upgrade a Megatron fork with fake distributed capture, or investigate capture fidelity when logical ranks execute on fewer physical GPUs. Match native computation and communication semantics before evaluating simulated step time.
---

# Megatron Capture Migration

This skill is a repository draft derived from measured capture corrections and inspected target APIs. The originating task has not completed its target migration or formal timing acceptance. Use the verified findings within their stated scope; add target-version experience after actual validation.

## Establish the reference

Read the task's requirements, plan and current results. Record the selected source commits, resolved runtime and required workloads. Resolve a requested latest release from official release metadata, then retain the user's chosen revision throughout the task. A fork's package version does not establish upstream ancestry.

For each workload, bind native and fake logical rank, topology, initialized shards, precision, kernel path, inputs, routing, scheduler and measurement window. Keep coarse forward, backward and optimizer operations. Compare recorded compute with corresponding native compute and simulated step time with native step elapsed. Retain the reference quantities and the user's numerical criteria in every report.

Completion: source/runtime identities and an executable matched case are recorded; any unknown ancestry or unmatched work is explicit.

## Qualify actual execution

Start from the prescribed interpreter and offline inputs. A successful import or command exit establishes only that checked capability. Inspect complete F/B counts, gradient finalization, optimizer success and the resulting artifacts. For target runtime or constructor failures, read the target runtime cases in [verified findings](references/verified-findings.md); qualify the actual configured constructors and selected fused-kernel branches before allocating another GPU. Fake admission can change native safety checks; restore the matched native configuration before construction, using its actual precision-specific values.

When TP or EP is represented by physical singleton groups, read [verified findings](references/verified-findings.md). For missing training steps on non-source TP ranks or a first send mismatch after matching MoE work, use the mock-data and cached-linear cases there. Check active group objects and imported collective call sites before treating operand coverage as sufficient for strict replay. Check actual weight initialization, intermediate tensor dimensions, routes, local send values and receive values. Exercise the real autograd and third-party collective call paths. An embedding-body stub can miss an outer physical-world-size guard; a top-level Torch replacement can miss implementation-module bindings.

Completion: the first differing boundary is identified with a reproducible check that fails on the original behavior.

## Correct the demonstrated cause

Use the existing logical topology and communication classifications. Preserve local slicing, scaling, permutation and gradient work when suppressing physical communication. Validate the actual native send operands before reconstructing peer contributions. Use actual results only to check the reconstruction; a native output substituted for changed local work cannot establish fidelity.

For required exact state, test native arithmetic repeatability. Keep a matched deterministic diagnostic separate from acceptance of default algorithms. When reusing a qualified reduction schedule in a new native window, read the independent-window case in [verified findings](references/verified-findings.md) and verify that entire window. Bind the schedule to its measured inputs; numerical agreement does not identify the physical protocol.

Completion: the original check passes, affected native/singleton behavior remains verified, and the correction has actual GPU evidence at the affected boundary.

## Port native semantics

Inspect the target startup, configuration, process-group objects, schedule, loss scaling, DDP launch/wait ownership, MoE token/probability exchange and optimizer update sequence. Reuse the target's native sequence at the observed seams. Verify resolved logical membership and local shard behavior separately: equal rank lists alone cannot establish group object behavior. When the target batches collectives through a coalescing manager, read the target completion case in [verified findings](references/verified-findings.md) and observe its native launch and completion boundaries before reusing an operand recorder.

Keep changes tied to a reachable required case. Preserve simulator operation labels unless an observed capability requires a reviewed format change. Compare old and new versions against their own matched native executions when kernel implementations change.

Completion: the required target capture, communication metadata and simulation paths run with recorded source/runtime provenance.

## Verify and retain evidence

Use paired instrumentation controls to separate recorder perturbation from changed computation. For same-operation raw spans that include communication or standalone compute regions, read the Dense same-CMD case in [verified findings](references/verified-findings.md) before interpreting a phase sum. CUDA event elapsed, active GPU intervals and whole-step elapsed remain distinct measurements. Before subtracting a scalar collective interval from its coarse parent, read the scalar synchronization case in [verified findings](references/verified-findings.md) and identify queued computation inside the wait. Investigate their differences before changing capture behavior; exclude explicitly marked experimental replay I/O only under the defined measurement protocol.

When an analytical communication estimate disagrees with measured collectives, read the physical-placement case in [verified findings](references/verified-findings.md). Resolve the table from configured rank placement and validate the default backend on complete retained traces after inserting independent measurements. Apply the declared compute and simulated-step bounds per required case/rank and phase. An aggregate pass cannot compensate for a failed required component. Retain raw metrics, absolute/relative errors, work qualification, simulator inputs and limits. Reuse CPU-qualified immutable operands with identity and change checks rather than repeating GPU preparation.

Freeze files read by running jobs. Use another checkout for corrections, respect the current task's total resource ceiling, and consolidate code and records after readers end. Completion requires verified business outputs, owner/container terminal evidence, source release, commits and the task's final acceptance record.
