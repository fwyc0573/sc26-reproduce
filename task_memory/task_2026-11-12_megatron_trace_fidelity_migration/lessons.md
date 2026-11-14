# Verified Trace-Fidelity Lessons

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Added actual optimizer scalar queued-compute clock ownership evidence. |
| 2026-11-14 | Added actual autograd guard and Torch alias findings; updated completed TP1 two-step state evidence. |
| 2026-11-13 | Recorded actual TP primitive requirements and the isolated backward repeatability evidence. |
| 2026-11-13 | Added exact received-pipeline and native expert-send evidence, distinguishing peer reconstruction from local output substitution. |
| 2026-11-13 | Verified logical vocab/sequence/RNG corrections against actual native weights and module layouts. |
| 2026-11-13 | Extended the elapsed/active lesson with the completed four-rank original repetition and its limits. |
| 2026-11-13 | Added observed all-zero fake expert values/gradients and limits of functional optimizer success. |
| 2026-11-13 | Recorded measured TE, RoPE, timing and fixed-routing lessons for the later migration skill. |

## Compare intermediate work, not only final shapes

The native/fake TP2 TE boundary diagnostic produced QKV outputs with256/128rows despite equal weight shards and equal final projection-output layouts. TE1.3 used physical singleton collectives because its TP group wasNone. Reusing the existing logical mappings restored QKV and projection-input layouts. The next complete forward then exposed a separate RoPE length error:256QKVrows versus128positions. Check actual inputs and outputs at each sequence-parallel boundary and the dependent positional tensors before accepting complete F/B work.

Evidence: `test_report_2026-11-13_qwen_te_sequence_parallel.md`, jobs exp-1113-132624-304478, exp-1113-133421-277371 and exp-1113-134352-078567. Scope: the pinned old TE1.3 and supported TP2Qwen workload; these results do not qualify TE2.20 or native state identity.

## Preserve coarse-operation timing semantics and independent quantities

The rank0/repetition0 native and fake CMD-off forward profiles both contained approximately70msbetween GPU activities, with equal1360activities per complete four-forward step and no interior synchronization API calls. Event elapsed, active-compute interval union and whole-step elapsed answer different questions. A span-active difference alone does not establish a fake timer defect or communication overlap slowdown. Check paired native/fake controls and profiling perturbation before attributing ordinary host/launch gaps to the recorder.

Evidence: `test_report_2026-11-13_dense_forward_gap.md`. Scope: profiled forward intervals only; CPU sampling was disabled and the detailed CPU/observer causes remain unresolved. The complete first original repetition later showed all32total/phase active comparisons within0.287120750% across four ranks and two profiled modes, while unprofiled coarseCMD totals included59–74seconds of replay. This corroborates the distinction across ranks; it still does not qualify three fake repetitions, normal elapsed-time attribution or simulated step accuracy. Additional evidence: `test_report_2026-11-13_dense_original_repetition.md`.

## Zero remote router logits can change expert work while conserving total work

The actual fixed-routing generator had equal native/fake weights, hidden inputs and local logits, and identical native logits across TP ranks. Native gathered those replicated logits; fake inserted zero remote chunks. Remote top-k assignments differed by509/511indices per EPinput. Expert-rank rows shifted from996/1052to1522/526, while totalassignments remained2048. Track per-expert and per-rank loads; a global assignment sum and final tensor shapes can hide a large workload difference.

For this generator alone, seed+EP inputs are deliberately replicated across TP ranks, so local generated routes can be repeated using a copied routerconfig that prevents the fake zero gather. CPU regression verifies exact routes/scores and unchanged model config. Corrected H800 table comparison then matches all four TP/EP combinations exactly; full fake steps use996/1052expert rows with complete TE metadata. Do not apply this reconstruction to arbitrary model activations or remote logits that have not been shown equal.

Evidence: `test_report_2026-11-13_qwen_fixed_routing.md`, original GPU comparison exp-1113-140529-307680, regression `tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py`, correction a01eade, corrected GPU jobs exp-1113-141302-877189 and exp-1113-141302-026097.


## Finite optimizer success does not establish matched expert values

The corrected15-step fake audit preserves native-equivalent fixed-route row counts996/1052 but every observed dispatched expert input, expert output and final MoE output matches zero storage despite nonzero MoE inputs. All360expert gradient identities are zero. The existing variable-split fake all-to-all returns a zero tensor, so route counts and final layouts can succeed while the model values and gradients change. Compare actual values at dispatch and returning-expert boundaries as well as operation shapes and optimizer status. Retain corresponding backward tensors with their own microbatch identities when collecting native evidence; pipelined backwards need not immediately follow their forward.

Evidence: `test_report_2026-11-13_qwen_work_audit.md`, `old_qwen_fake_values_1113a.json` and source reportSHA256a013da26. Scope: corrected old Qwen TP2/rank0/rank7 fake work. Native values and timing impact remain pending; zero inputs still execute GEMMs of the observed shapes, so this finding alone does not quantify compute bias.


## Resolve logical topology before accepting weight and output work

The old fake path used physical TP1 to pad vocabulary, gather an ordinary output projection and select model/expert RNG trackers. For matching logical TP2, native vocabulary49153pads to49408/shard24704, while original fake padded to49280/shard24640 and projected128rather than256rows. Rank7 had25/56different initial parameters. Reusing logical padding/mappings and reseeding custom trackers after rank selection (while preserving default warmup RNG state) restores all111initial parameter identities and every552-call module layout per step for ranks0/7 on H800.

Evidence: commits2054126/4f33185/a297274, jobexp-1113-164832-263216, `old_qwen_output_shape_comparison_1113b.json` and `test_report_2026-11-13_qwen_output_shapes.md`. Scope: old Python3.9/Torch2.1.2/TE1.3 Qwen TP2; native/fake values and timing still differ. The output GEMM row correction does not establish a twofold change in totalF/Btime. Match exact initialized shards and intermediate module inputs/outputs before analyzing compute error; retain value and remote-operand checks afterward.


## Validate actual receive operands separately from computed outgoing values

The all-rank Qwen pipeline audit has1920 exact received tensors (960 activations and960 output gradients) across both topologies. Its combined pipeline equality still fails because the same audit includes computed outgoing values, which depend on missing TP/EP payloads. A single aggregate false result does not identify which receive path failed. Compare the actual incoming activation and output-gradient fields separately, then trace the earliest computed boundary that differs.

Evidence: `test_report_2026-11-13_qwen_native_pipeline_replay.md`, jobexp-1113-181146-417877. Scope: both measured old Qwen topologies, all16case/ranks/15steps/8microbatches. This does not qualify remote collectives or optimizer state.

## Derive remote expert sends and keep local computation checked

Actual first native TP1/EP2 dispatch is exactly the sender/expert assembly from retained native inputs/routes; the fake dispatch is exactly the self-only assembly. Missing4064/8192 first-boundary peer rows are therefore a value cause, while self offsets/order are correct. Do not continue changing offsets after this check passes.

Using the existing snapshots, sender-derived forward dispatch/combine and backward combine payloads reproduce all384 native step0 boundaries, including expert-output gradients:1152 exact checks. A separate differentiable CPU graph checks the corresponding full dispatch input gradient. Remote receive replay can retain the existing local self block and fill only the selected peer send block. It must first check the local send shape/dtype/value and input/output splits; a changed local operand is a new discrepancy rather than an invitation to substitute a native result.

Evidence: `qwen_expert_peer_diagnosis_1113d.json`, `qwen_expert_exchanges_1113f.json`, `test_report_2026-11-13_qwen_expert_exchange_assembly.md`, commit2e9e83d. Initial assembly scope: measured old TP1/EP2 Qwen pair groups at step0. The later matched deterministic-backward GPU run verified all16 rank-steps,3072 EP exchanges and208 complete state checks, including an actual nonzero-LR update; see test_report_2026-11-13_qwen_reduction_outputs.md. TP2/default algorithms and formal compute-duration accuracy remain unqualified.


A flatten/copy GPU probe must use at least two separately allocated gradient buffers. A single buffer can make flatten return the original buffer and make the final copy a no-op, so an exact gradient result would not demonstrate the intended local work. Verified by actual H800 primitive `exp-1113-210655-002424` and `test_report_2026-11-13_tp_finalization_capture.md`; this evidence is local finalization and metadata only, not full-model timing.


Exact intermediate gradients can still lead to different input gradients when token-gradient accumulation is nondeterministic. On rank0/layer5/microbatch0, production permutation/router branch decomposition showed default expert and combined gradients vary over20repeats; router gradients are exact across repeats and modes; deterministic branches and their combined gradients repeat exactly. A deterministic local result still differs from the old default native result, so matched native/fake deterministic controls must precede claiming exact state identity. Evidence: `test_report_2026-11-13_qwen_backward_branches.md`, exp-1113-211533-581415. Limit: one local backward boundary; neither full downstream causality nor timer error is established.


## Exercise the complete autograd dispatcher and actual Torch bindings

An embedding-body substitution passed while the real embedding/autograd path skipped every logical TP2 reduction at an outer physical TP1 guard. The actual call-chain regression reproduced3FAIL/7PASS; removing only the redundant guard yielded10PASS and four exact native embedding outputs from both singleton fake ranks on H800. Reuse the existing logical _reduce decision instead of adding a second fake topology rule. Evidence: test_report_2026-11-14_qwen_tp_embedding.md, commits a01d42b/4d47b30. This is an embedding forward/value gate, not full TP2 backward/state or timing.

Installed Torch private gather/scatter aliases resolve the distributed_c10d implementation module's globals. Replacing only torch.distributed exports can miss these actual calls. A real alias regression failed before the two-binding correction; company Python3.9/Torch2.1.2 then passed11 checks, including six actual Gloo send-based outputs. Preserve original native handles and record diagnostic waits separately from timing. Evidence: test_report_2026-11-14_qwen_parallel_capture.md. Those CPU checks alone establish interception and send-based reconstruction. The later all-eight-rank TP2 gate verifies two complete deterministic native/fake state steps; see test_report_2026-11-14_qwen_tp2_odd_state.md. Default algorithms, formal timing and migration remain unqualified.


## Account for queued computation inside a scalar synchronization

The complete native event experiment preserves120measuredrank-steps and240scalarobservations. Global scalar wall sums23.925–24.340ms include21.853–22.931ms of compute launched before the collective phase. Event scalar sums0.335–1.540ms are much shorter, while phase-start to host synchronization-end remains23.807–24.225ms. The optimizer parent remainsapproximately90ms andcomputeactiveapproximately88ms. An entire global scalar wall subtraction would remove computation that belongs to the parent. Determine actual event synchronization boundaries and queued launch correlations before assigning a collective duration.

Evidence: test_report_2026-11-14_native_scalar_clock_rca.md, native_scalar_clock_rca_1114fc.json, ended_owner_verification_1114fc.json. Scope: old Dense TP1/PP2/DP2 native executions and same-capture event activity; no productiontimer change, ordinary-gap removal, unperturbed-time qualification or core_v0.20.0 migration pass.
