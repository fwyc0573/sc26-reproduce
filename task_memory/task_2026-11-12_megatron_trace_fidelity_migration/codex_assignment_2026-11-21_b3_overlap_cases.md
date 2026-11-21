# Task: Prepare the Stage B.3 `--overlap-grad-reduce` native/fake timing cases for GPU execution

## Goal

Stage B.3 validates the migrated Megatron `core_v0.20.0` trace capture and simulator with DDP gradient-reduction overlap enabled. Overlap-off Q6 is complete: Dense passed and Qwen failed with a documented root cause. Now make an overlap-on pair (native reference plus one-H800 fake ranks) ready for the lead to submit, first for Dense and then for Qwen `expert_replicas`.

Acceptance conditions:

1. Each overlap-on case is one new entry in the existing registry `tests/integration/megatron_fidelity/target_timing_cases.py::CASES`. Suggested names are `dense_overlap` and `expert_replicas_overlap`. Callers and CLI choices derive from the registry, with no per-case branches in callers. Both sides of a case run identical training arguments with `--overlap-grad-reduce`. The DDP bucket layout is an explicit, frozen case input. Dense reuses the existing 10,000,000-element dense DDP bucket from the reference, as the plan states. The Qwen bucket size is an explicit case input recorded with its evidence.
2. Every native input that fake exact replay depends on is regenerated, or proven unchanged, for the overlap-on layout. Exact replay means fake mode replays the native reduction windows, TP/EP windows and PP receives. Overlap changes the bucket layout, so existing overlap-off native operands must not be reused silently. If a new native operand capture is needed, provide its source-bound launcher path and plan.
3. Source-bound native timing plans and fake rank matrices are produced for each case. The protocol is unchanged: 5 warmup + 10 measured steps × 3 repetitions, the existing mode set and order, and fresh markers. The resulting plans contain `--overlap-grad-reduce` on both sides. Counts (commands, records per rank and mode, and DP bucket events per step) are derived and checked by the plan generators or readers, not only documented.
4. The Q6 analysis path (`submit_target_dense_q6_analysis.py` and its readers) accepts the overlap cases:
   - Thresholds and the protocol are unchanged: per case, rank and repetition, total and forward/backward/optimizer compute ≤5%, `event_on` distributed step ≤10%, untrimmed and unscaled.
   - It also reports overlap evidence: per-bucket launch, completion and wait order from the new `ddp_grad_comm` events, overlap intervals of DP communication with backward compute on native, the communication exposed after backward, and the simulator's overlap/slowdown attribution.
   - Missing or unqualified slowdown inputs must make overlap acceptance UNQUALIFIED with a clear reason, never an estimate.
5. CPU-level checks pass: existing regressions plus targeted tests for the new behavior, and CPU qualification of the overlap-on argument vectors where the existing mechanism allows it. The existing overlap-off cases, markers, plans and released evidence stay byte-identical in behavior.

## Approach

- Read the task records first: `requirements.md`, `plan.md` (step 8 "Run overlap off, then on" and the "Current Integration — 2026-11-20 B.3 verification refresh" section), and the newest `progress.md` sections dated 2026-11-21.
- Reuse the existing mechanisms rather than adding parallel ones:
  - `TARGET_TIMING_CASES.md` documents the registry, the native timing launcher (`submit_target_native_timing.py` / `run_target_native_timing.py` / `capture_target_native_timing.py`), the fake matrix (`target_dense_timing_matrix.py` / `submit_target_dense_timing_matrix.py`), the residual policies and the analysis.
  - The overlap observer committed in `bf31a90` (`megatron/profiler/core020_capture.py::_overlap_gradient_buckets` / `finish_gradient_buckets`) emits one `ddp_grad_comm` event per bucket. Native timing records it with `timing_domain=actual`; fake scaling mode records the same schema as `metadata_only`.
  - The simulator parser in `megatron-sim-engine/simu_engine.py` already consumes padded `bucket_numel` (`cc6cff0`).
- Existing overlap blockers you will meet:
  - `target_qwen_work_audit.py` requires overlap false, and base `NativeWorkAudit` rejects overlap.
  - The fake arguments come from the overlap-off CPU-qualified configuration.
  - Handle these with case-level inputs, so overlap-off behavior is unchanged.
- Dense first: topology TP1/PP2/DP2, world 4, 4 fake ranks. Qwen `expert_replicas` second: world 8, TP1/PP2/EP2, DP4 with expert-data-parallel 2. If the Qwen case needs a capability that Dense does not, finish Dense completely first and report the Qwen gap with evidence.
- The simulator may be changed only where an overlap-on trace exposes missing support. Each such change needs a unit test. Keep the analytical backend, byte interpolation, `--require-measured-collectives` and closest-configuration refusal semantics unchanged.

## Scope and context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `bf31a90`. The working tree is clean apart from untracked historical receipt JSON files in the task directory; leave those untouched.
- Task records: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/{requirements.md,plan.md,progress.md}`. The lead owns these records; do not edit them. Write your own report only where the launcher puts it.
- Fixed decisions:
  - Target is Megatron `core_v0.20.0` @ `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, with image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.
  - Q6 thresholds and protocol are fixed. Qwen keeps the default `TEGroupedMLP` path.
  - Stage B may use at most 8 H800 GPUs at once across all jobs: native 8-GPU work first, then fake ranks.
  - Do not trim samples, change tolerances or apply post-hoc scaling.
- Exclusions:
  - No platform or API queries, RJob submission or dry-run against the platform, or cloud-volume (`/mnt/codesign-exp`) reads or writes. The lead runs all of these through the personal StepMind route.
  - Do not modify released markers or their receipts, and do not change existing overlap-off registry entries, residual policies or source-bound files that released readers depend on.
  - Do not commit; the lead reviews and commits.
- Environment: target interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (use `-B`). The local host has no usable CUDA, so CPU-only checks are expected.

## Expected return

- Report language: English.
- Changed paths and behavior.
- For each case:
  - the generated plan paths and markers;
  - the derived command and record counts;
  - the exact lead-owned command sequence (CPU qualification, native operand capture if needed, native timing, fake ranks, admission and formal analysis, all with `--dry-run` first), with the GPU count of each step.
- Checks run, with expected and actual results.
- Any remaining blocker or open design choice, with evidence and a recommended action.
