# B.3 milestone 1 checkpoint

- Assignment complete for CPU-ready review: first-batch observer, B.4 norm observation, registry-driven Dense4/expert8 native operand capture. Final acceptance and GPU/platform actions belong to Claude. No platform/API/cloud-volume access, GPU operations, commits or milestone-2 work performed.
- Allowed task-directory write: this checkpoint only. Caller progress.md modification and all historical receipts preserved. No applicable AGENTS.md/CLAUDE.md found; assignment, relevant requirements/plan/progress and B.4 pilot evidence read.
- Observer: one post-finish pending pop/emission path, real all_reduce signature, unchanged event schema. Existing normal-import pinned-target probe runs readiness/start/finish/reset across first and later batches: four events, no pending, repeated finish idempotent. Removed draft AST extraction; existing overlap unit test now identical HEAD.
- B.4: optimizer count/success and present norm remain required; grad_norm and grad_norm_finite recorded as observations, including later gate failures. All other gates unchanged. No fake buffer/numeric/timing changes.
- Native authority: real grad_data tensors publish padded/unpadded bucket metadata and exact collective annotations. No inferred/meta layouts and no circular self-validation. Hash-bound native rank reports are later replay authority.
- CPU mechanism: existing capture_target_native --prepare-only is generic; retained thin overlap wrapper to invoke it once per logical rank. Historical prepare_target_qwen is Qwen-only and cannot directly qualify these cases. Dense10M world4 and expert40M world8 pass every logical rank; no model layout inferred.
- Launcher: reuse original released Dense runtime recipe plus existing native execute/account_gpus/isolation/release lifecycle (two default-preserving keyword hooks). Qwen uses existing parallel capture/inspector; deterministic_backward cases preserve established CUBLAS_WORKSPACE_CONFIG=:4096:8. Off cases keep registry/evidence/serialized fake commands byte-identical to HEAD.
- Local actual plan preparation passes for both cases (1796 source paths, 4/8 H800, one native15step command). Qualification must be readable through all parents; private execution scratch is intentionally not worker-traversable. Diagnostic scratch plan snapshots reference deleted temporary project copies and must not be submitted.

## Verification completed

Environment: /data/ycfeng/envs/megatron-core020-cu130/bin/python -B; CUDA_VISIBLE_DEVICES empty; TMPDIR/caches/artifacts in execution scratch. Checks directory: /data/ycfeng/tmp/codex-implement/264078b7-5ece-4ad3-b850-410a68fefaf4/checks.

- probe_target_gradient_buckets.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output <checks>/buckets.json: PASS existing16 plus first/later four-event regression.
- prepare_target_overlap_cpu.py --case dense_overlap --temporary-directory <checks>/dense-cpu --output <checks>/dense-cpu.json: PASS4 ranks; analogous expert_replicas_overlap/expert-cpu: PASS8 ranks. Final qualification source hashes verified current.
- Existing overlap/profiler pytest selection: 79 PASS (pytest-overlap.log).
- Final combined target suite: 308 PASS,20.55s (pytest-final-recipe.log): test_target_overlap_operands.py, test_target_full_profile_fake.py, test_target_timing_cases.py, test_target_dense_timing_matrix.py, test_dense_reduction_replay.py, test_target_qwen_operands.py, test_target_qwen_operand_submission.py. Uses -q -p no:cacheprovider and scratch --basetemp.
- probe_target_coalesced_reductions.py: PASS real2rank Gloo direct/coalesced sync/async; two-rank torchrun probe_target_work_audit.py: both ranks PASS2 stages/steps.
- Actual local prepare_plan both cases, syntax/readability checks, baseline argv/SHA check, git diff --check: PASS. Initial fixture current_stream stub and pinned-import test isolation issues were corrected; private-scratch qualification rejection was expected and verified using temporary readable project copies.

## Next step (Claude)

Review diff, regenerate CPU reports into a readable project qualification directory after final source edits, source established rjob_env.sh, set STEPMIND_BACKEND=rjob; run submit_target_overlap_operands.py --case CASE --cpu-qualification REPORT --dry-run with $STEPMIND_PYTHON, then same without --dry-run after reviewing accounting. Marker20261121b3inputs; Dense4H800, expert8H800; do not overlap expert with any live task GPU allocation. Platform dry-run and native GPU evidence remain NOT_RUN here by assignment.

Milestone2: independently qualify exact reduction replay from fresh native operands/layouts before timing/fake matrix/Q6/simulator overlap. pre_dp_grads may already be reduced during backward; collective-input payloads are pre-reduction authority. Current timing matrices/fake paths and simulate_trace_step.py still assume overlap off. CPU observer ordering does not establish physical NCCL timing or slowdown.
