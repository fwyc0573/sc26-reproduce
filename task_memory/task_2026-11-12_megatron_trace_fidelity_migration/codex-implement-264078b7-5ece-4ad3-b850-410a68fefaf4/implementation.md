**1. Assignment and outcome**

Implemented B.3 milestone 1 and the two B.4 fixes in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`. The result is ready for Claude’s review and lead-owned platform dry-run/submission. Final acceptance remains with Claude. Native GPU capture and B.4 GPU reruns were not performed.

Allowed writes were the project working directory and execution scratch. Within the task directory, only `codex_checkpoint_2026-11-21_b3m1.md` was written. No applicable `AGENTS.md` or `CLAUDE.md` was found during the initial inspection. The assignment, relevant requirements/plan/progress, and B.4 pilot report were read. The pre-existing `progress.md` modification and historical receipt files were preserved.

Settled behavior:

- The first-batch observer collects pending launches after native `finish_grad_sync` returns and emits each bucket event once through one cleanup/emission path. Existing event fields and the later-batch launch path remain intact.
- B.4 requires one successful optimizer update and a present gradient norm. Norm value and finiteness are observations because fake communication leaves receive/output buffers uninitialized.
- Native DDP `grad_data` tensors publish the authoritative bucket layout. CPU qualification validates arguments/runtime/datasets for every logical rank and produces no bucket layout.
- Dense uses world 4, TP1/PP2/DP2 and an explicit 10,000,000-element bucket input. Expert replicas use world 8, TP1/PP2/EP2 and an explicit 40,000,000-element bucket input. The expert case uses the existing Qwen capture capabilities through the same submission path.
- Existing overlap-off registry values, evidence paths, markers, and serialized fake rank commands match `HEAD`. No released plan or receipt was edited.

No native timing plans, fake rank matrices, Q6 overlap analysis, or simulator overlap support were implemented.

**2. Changes and retained partial work**

Paths below are relative to the working root. “New” means untracked in the final worktree, including files that began as unreviewed partial work from the previous assignment.

| File and reference | Status | Change and reason |
|---|---|---|
| `megatron/profiler/core020_capture.py::CoarseCapture.finish_gradient_buckets`, `CoarseCapture._emit_finished_gradient_buckets` | Modified partial work | Replaced the pre-call pending lookup with one post-call pop in `finally`; shared emission handles first-batch inner launches and later-batch pending launches. Wait timestamps enclose first-batch launch timestamps. Callback failures also clean pending state. The real `all_reduce` argument binding remains `bound.arguments["tensor"]`; removed the draft fallback-name chain and unrelated schema changes. |
| `tests/integration/megatron_fidelity/probe_target_gradient_buckets.py::check_first_and_later_batches` | Modified | Added `check_first_and_later_batches`, using normal pinned-target imports and real readiness/start/finish/reset methods. The transport fixture has the real `all_reduce` signature. It checks two buckets in each batch, wait enclosure, four trace events, empty pending state, and repeated-finish idempotence. Existing 16 probe cases remain. |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py:137`, `:158` | Modified | Extracted existing report validation into `validate_capture` for direct regression coverage. Replaced the finite-norm gate with a present-norm gate, recorded `grad_norm` and `grad_norm_finite` in business output, and added the one-line fake-buffer explanation. All other validation and source/runtime checks remain. Observations survive a later functional failure. |
| `tests/unit_tests/profiler/test_target_full_profile_fake.py:1` | New | Added 22 checks covering finite/zero/inf/NaN observations, both pipeline stages, missing norms, unsuccessful or absent optimizer work, incomplete work/reporting, pipeline failures, bucket failures, and observation retention. |
| `tests/integration/megatron_fidelity/target_work_audit.py:46`, `:149`, `:236`, `:315` | Modified partial work | Added native buffer/bucket layout publication, exact live `grad_data` tensor association, registered overlap admission, stable-layout checks across steps, and exact per-step bucket-collective coverage. Removed the circular comparison against evidence that capture has not yet produced. Layout includes chunk/buffer identity, parameter and gradient dtype, padding, parameter names, and group participants. |
| `tests/integration/megatron_fidelity/dense_reduction_replay.py:31`, `:41` | Modified partial work | Added optional exact-tensor bucket annotations to native operand records. Participant ranks must match the bucket group. An unset mapping preserves overlap-off record output. Removed the draft membership heuristic and unconditional schema additions. |
| `tests/integration/megatron_fidelity/target_qwen_work_audit.py:24`, `:28` | Modified partial work | Passed the registered overlap case through the Qwen constructor, fixing the dropped-case defect. Added explicit overlap topology/bucket admission while retaining overlap-off admission and output behavior. |
| `tests/integration/megatron_fidelity/capture_target_native.py:33`, `:100`, `:141-152` | Modified partial work | Added optional registered overlap case validation/forwarding and source binding. Prepare-only output exposes the actual parsed overlap topology and bucket input so all-rank CPU qualification can verify them. No case keyword is passed for existing callers. |
| `tests/integration/megatron_fidelity/target_timing_cases.py:40`, `:121`, `:149` | Modified partial work | Added the two overlap registry entries and configuration argument loading. `bucket_layout(rank, native_business)` reads completed, hash-bound native rank reports; capture never calls it. Removed unused draft properties. Existing three cases and their paths/commands remain equivalent to `HEAD`. Formal timing markers are reserved names only; no timing evidence or plan was produced. |
| `tests/integration/megatron_fidelity/overlap_cases/dense_overlap.json:1` | New, rewritten partial | Retained explicit Dense arguments, 10M bucket input, and baseline provenance. Removed meta-derived layouts and frozen-layout rules. Arguments match the baseline except for the appended overlap and explicit bucket options. |
| `tests/integration/megatron_fidelity/overlap_cases/expert_replicas_overlap.json:1` | New, rewritten partial | Retained explicit expert-replica arguments, 40M bucket input, and baseline provenance. No inferred layout is present. Arguments match the baseline except for the appended overlap and bucket options. |
| `tests/integration/megatron_fidelity/prepare_target_overlap_cpu.py:13` | New, simplified partial | Kept a thin all-rank wrapper around existing `capture_target_native.py --prepare-only`. It verifies actual parsed world/topology/bucket/microbatch values, helpers, datasets, and source hashes for every rank. The older `prepare_target_qwen.py` is tied to historical Qwen qualification assumptions and does not directly cover both assigned cases. No second argument parser or model-layout derivation was added. |
| `tests/integration/megatron_fidelity/run_target_overlap_operands.py:16`, `:33`, `:97` | New | Added one native operand worker using the existing Dense torchrun/native-audit path, plus the existing Qwen parallel-input wrapper and inspector where applicable. It validates all 15 steps on every rank, initialization/state/pipeline files, optimizer behavior, and exact bucket collective coverage, then publishes hash-bound rank reports in business output. Native finite-norm validation remains required. |
| `tests/integration/megatron_fidelity/submit_target_overlap_operands.py:20`, `:84`, `:115` | New | Added source-bound preparation, dry-run/submission, and release. Reuses the original released Dense native-input runtime recipe and existing `account_gpus`/isolation/receipt/release lifecycle. Requests one 4- or 8-H800 replica. The existing deterministic Qwen runtime setting `CUBLAS_WORKSPACE_CONFIG=:4096:8` is preserved when `deterministic_backward` is enabled; Dense’s recipe is unchanged. |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py::execute` | Modified | Added default-preserving `worker_entry` and `release` keyword hooks so the operand path can reuse existing submission/accounting behavior. No native timing plan generation was changed. |
| `tests/integration/megatron_fidelity/probe_target_overlap_operands.py:11` | New | Added a pinned-import CPU fixture for native tensor association, Qwen case forwarding/admission, publication/hash validation, and missing/duplicate bucket operand rejection. Its synthetic reports are explicitly test fixtures and are not native evidence. |
| `tests/unit_tests/profiler/test_target_overlap_operands.py:82`, `:134`, `:177` | New | Added 10 checks for 4/8-H800 plans, mocked serialization and shared GPU accounting, source/rank/bucket admission, deterministic recipe preservation, overlap-off equivalence, the pinned probe, and terminal/hash-bound release validation. |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex_checkpoint_2026-11-21_b3m1.md:1` | New | Maintained the required checkpoint with decisions, completed work, check results, and the next lead-owned step. |

The draft AST/exec extraction in `tests/unit_tests/distributed/test_ddp_overlap_trace.py` was removed. That file is now identical to `HEAD`; the requested first/later-batch regression resides in the existing pinned-target probe.

The pre-existing `progress.md` diff remains present and is not part of this implementation. Historical untracked receipt JSON files were left untouched.

**3. Verification**

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2, CPU only, with `CUDA_VISIBLE_DEVICES` empty. Scratch artifacts and logs are under:

`/data/ycfeng/tmp/codex-implement/264078b7-5ece-4ad3-b850-410a68fefaf4/checks`

Commands below use these aliases for their exact paths:

```bash
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
I=tests/integration/megatron_fidelity
T=/data/ycfeng/tmp/megatron-target-685fb8b
S=/data/ycfeng/tmp/codex-implement/264078b7-5ece-4ad3-b850-410a68fefaf4/checks
export CUDA_VISIBLE_DEVICES=
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data/ycfeng/tmp/codex-implement/264078b7-5ece-4ad3-b850-410a68fefaf4/tmp
```

Executed checks:

```bash
"$P" -B "$I/probe_target_gradient_buckets.py" \
  --target-source "$T" --output "$S/buckets.json"

"$P" -B "$I/prepare_target_overlap_cpu.py" \
  --case dense_overlap --temporary-directory "$S/dense-cpu" \
  --output "$S/dense-cpu.json"

"$P" -B "$I/prepare_target_overlap_cpu.py" \
  --case expert_replicas_overlap --temporary-directory "$S/expert-cpu" \
  --output "$S/expert-cpu.json"

"$P" -B -m pytest -q -p no:cacheprovider \
  tests/unit_tests/distributed/test_ddp_overlap_trace.py \
  tests/unit_tests/distributed/test_ddp_overlap_trace_scaling.py \
  tests/unit_tests/distributed/test_ddp_bucketing_scaling_mode.py \
  tests/unit_tests/test_trace_ddp_grad_overlap_args.py \
  tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py \
  tests/unit_tests/profiler/test_cmd_ddp_overlap_schema.py \
  tests/unit_tests/profiler/test_cmd_subop_sync_mode.py \
  tests/unit_tests/profiler/test_cmd_trace_controls.py \
  tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py \
  tests/unit_tests/profiler/test_core020_backward_provenance.py \
  --basetemp="$S/pytest-overlap"

"$P" -B -m pytest -q -p no:cacheprovider \
  tests/unit_tests/profiler/test_target_overlap_operands.py \
  tests/unit_tests/profiler/test_target_full_profile_fake.py \
  tests/unit_tests/profiler/test_target_timing_cases.py \
  tests/unit_tests/profiler/test_target_dense_timing_matrix.py \
  tests/unit_tests/profiler/test_dense_reduction_replay.py \
  tests/unit_tests/profiler/test_target_qwen_operands.py \
  tests/unit_tests/profiler/test_target_qwen_operand_submission.py \
  --basetemp="$S/pytest-final-recipe"

"$P" -B "$I/probe_target_coalesced_reductions.py" \
  --target-source "$T" --temporary-directory "$S/coalesced" \
  --output "$S/coalesced.json"

"$P" -B -m torch.distributed.run --standalone --nproc-per-node 2 \
  "$I/probe_target_work_audit.py" --target-source "$T" \
  --output-directory "$S/work-audit"

git diff --check
```

Use fresh output directories/files when rerunning probes that create artifacts exclusively.

| Check | Expected | Observed |
|---|---|---|
| Gradient bucket probe | Existing fixtures pass; first and later batches each emit two events; first launch enclosed by wait; no pending or duplicate events | **PASS**: existing 16 cases plus two batches/four events. `buckets.json`, `buckets.log`. |
| Dense CPU admission | All logical ranks 0–3 preserve world/topology, overlap, 10M bucket, microbatches, native helpers and datasets | **PASS**, `TARGET_OVERLAP_ARGUMENTS_CPU_PASS dense_overlap`. |
| Expert CPU admission | All logical ranks 0–7 preserve topology, overlap, 40M bucket, microbatches, native helpers and datasets | **PASS**, `TARGET_OVERLAP_ARGUMENTS_CPU_PASS expert_replicas_overlap`. |
| Existing overlap/profiler selection | No regressions | **PASS**, 79 tests, 21 warnings, 5.59s. Warnings concern existing AMP deprecations and local Apex fallbacks. |
| Final target/replay/B.4/operand selection | New gates and launcher tests pass alongside existing suites | **PASS**, 308 tests in 20.55s; `pytest-final-recipe.log`. Includes 22 B.4 tests and 10 operand tests. |
| Coalesced reduction probe | Preserve real two-rank Gloo direct/coalesced sync/async operand capture | **PASS**, `TARGET_COALESCED_REDUCTION_CAPTURE PASS`. |
| Target work-audit probe | Complete existing CPU audit on both ranks for two steps | **PASS**, `TARGET_WORK_AUDIT_CPU_PASS 0 2` and `1 2`. |
| Source/readability and syntax | Changed sources parse and are worker-readable; CPU qualification hashes remain current | **PASS**, all 17 changed/new code/config files; both CPU reports’ source hashes current. |
| Baseline provenance and overlap-off equivalence | Baseline SHA/argv match; original case evidence/commands remain equivalent | **PASS**. New argument vectors differ only by appended overlap/bucket options. Byte comparison of serialized fake commands is covered in the new suite. |
| Diff whitespace | No whitespace errors | **PASS**. |
| Platform SDK dry-run, RJob submission, native GPU capture, B.4 GPU reruns | Lead-owned | **NOT_RUN**, as required by the assignment. |

Actual local plan preparation was also executed for both cases using `prepare_plan`, with real source/runtime hashes and no mocked readability check. Qualification reports were copied temporarily into a readable directory inside the project, then the directory was automatically removed:

```python
with tempfile.TemporaryDirectory(
    prefix=".overlap-plan-check-", dir=root / "tests/integration/megatron_fidelity"
) as name:
    temporary = Path(name)
    temporary.chmod(0o755)
    for case, report in [("dense_overlap", "dense-cpu"),
                         ("expert_replicas_overlap", "expert-cpu")]:
        qualification = temporary / f"{case}-cpu.json"
        qualification.write_bytes((scratch / f"{report}.json").read_bytes())
        plan = submit.prepare_plan(case, qualification, temporary)
        assert not Path(plan["plan_path"]).exists()
        assert not Path(plan["receipt_path"]).exists()
```

Observed **PASS** for Dense 4 H800 and expert 8 H800, each binding 1,796 source paths and marker `20261121b3inputs`. Diagnostic snapshots are in `dense_overlap-prepared-plan-final.json` and `expert_replicas_overlap-prepared-plan-final.json` under scratch. They reference deleted temporary qualification copies and must not be submitted.

Resolved verification issues: the initial first-batch fixture lacked the existing CPU `current_stream` stub; it was corrected. A direct audit import during pytest encountered the repository/target import collision; the test now uses a subprocess with normal pinned-target imports. Plan preparation correctly rejected qualification in non-traversable private scratch; it passed with a temporary readable project copy. No filesystem visibility restriction was bypassed.

**4. Remaining work and decisions for Claude**

The following commands are for Claude/the approved platform executor. They were not executed here. Regenerate qualification after final source review, because qualification and submission bind source hashes.

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob
TARGET_PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
I=tests/integration/megatron_fidelity
Q="$PWD/$I/overlap_qualification/20261121b3inputs"
umask 022
mkdir -p "$Q" /tmp/b3m1-cpu

# Dense: qualify every logical rank, inspect platform dry-run, then submit.
CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/b3m1-cpu "$TARGET_PY" -B \
  "$I/prepare_target_overlap_cpu.py" --case dense_overlap \
  --temporary-directory "$Q/dense-ranks" --output "$Q/dense-cpu.json"

"$STEPMIND_PYTHON" -B "$I/submit_target_overlap_operands.py" \
  --case dense_overlap --cpu-qualification "$Q/dense-cpu.json" --dry-run

"$STEPMIND_PYTHON" -B "$I/submit_target_overlap_operands.py" \
  --case dense_overlap --cpu-qualification "$Q/dense-cpu.json"

# Expert replicas: run after Dense is terminal/released and accounting admits 8 GPUs.
CUDA_VISIBLE_DEVICES= TMPDIR=/tmp/b3m1-cpu "$TARGET_PY" -B \
  "$I/prepare_target_overlap_cpu.py" --case expert_replicas_overlap \
  --temporary-directory "$Q/expert-ranks" --output "$Q/expert-cpu.json"

"$STEPMIND_PYTHON" -B "$I/submit_target_overlap_operands.py" \
  --case expert_replicas_overlap --cpu-qualification "$Q/expert-cpu.json" --dry-run

"$STEPMIND_PYTHON" -B "$I/submit_target_overlap_operands.py" \
  --case expert_replicas_overlap --cpu-qualification "$Q/expert-cpu.json"
```

Review each dry-run’s serialized resources, exclusions and `gpu_admission.blockers` before submission. Both paths use existing receipt-based `account_gpus`; an eight-GPU request with one active task GPU is rejected by regression coverage. Qualification files and their parent directories must be worker-readable/traversable. The short CPU `TMPDIR` avoids AF_UNIX path-length problems.

Both cases use marker `20261121b3inputs`, one replica, 256 GB memory, and 15 native steps. Dense requests 4 H800/32 CPUs and validates 60 rank-steps with four microbatches per step. Expert replicas request 8 H800/64 CPUs and validate 120 rank-steps with eight microbatches per step.

Dense output directory:

`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_inputs_20261121b3inputs`

Dense receipt:

`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_overlap_native_inputs_submission_20261121b3inputs.json`

Expert output directory:

`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputs`

Expert receipt:

`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_native_inputs_submission_20261121b3inputs.json`

In the same task directory, plans use `<native_stem>_20261121b3inputs_plan.json`, business reports use `<native_stem>_business_20261121b3inputs.json`, and successful release verification uses `<native_stem>_20261121b3inputs_verified.json`. Native rank reports are under each cloud directory’s `samples/audit/rankN.json`. Submission automatically attempts independent release. A release retry is available with the same submitter and `--release-owner-exit-code` set to the actual owner exit code.

No new expert-model capability was required. The existing Qwen parallel-input capture, MoE audit, determinism wrapper, and inspector cover this registry entry. GPU execution remains necessary to establish that the complete native run passes.

Milestone-2 constraints and recommendation:

- Bind replay to fresh, successfully released native evidence and the hash-bound per-rank bucket layouts. Bucket counts and padding remain unknown until native capture; do not substitute CPU/meta layouts or overlap-off operands.
- Preserve dense/expert group membership and exact tensor metadata. Independently qualify reduction replay before using it in timing runs.
- Overlap reductions can occur during backward, so `pre_dp_grads` captured at finalization may already contain reduced values. The recorded collective input payloads are the pre-reduction operand authority.
- Existing timing/fake matrix paths still contain overlap-off assumptions and references; `simulate_trace_step.py` still hard-codes overlap off. Do not run the new registry entries through those paths until milestone 2 updates and qualifies them.
- CPU observer checks establish host ordering and cleanup. They do not establish physical NCCL completion timing, overlap intervals, or slowdown attribution. The existing finish-return completion fallback remains relevant where work futures are unavailable.
- Keep Q6 thresholds and the 5 warmup + 10 measured × 3 repetition untrimmed protocol unchanged. Recommended order: native operand capture and release → exact replay qualification → matched native/fake timing and simulator work.
- Rerun both B.4 GPU pilots from reviewed sources to confirm first-batch bucket events and norm observations in actual business reports.

**5. Review handoff**

Inspect the first-batch cleanup/emission path, native tensor-to-bucket association and report publication, source/readability/accounting checks, and the default-preserving submission hooks. Confirm the expert deterministic recipe setting and that no CPU fixture output is promoted to native evidence.

Rerun the pinned gradient-bucket probe and the 308-test target selection after any relevant edit; rerun all-rank CPU qualification after final source changes. Existing overlap/profiler coverage passed 79 tests. Review the pre-existing `progress.md` diff separately from this implementation.

There is no unresolved CPU acceptance blocker. The remaining limits are the explicitly unexecuted platform/GPU checks and the deferred milestone-2 work. No commit, deployment, platform query, submission, or cloud-volume access was performed.
