**1 Assignment and outcome**

Implemented the `dense_overlap` replay, CPU qualification/readiness, fake matrix, and native timing paths in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing` (branch `trace-fidelity-overlap-timing`, base `7358300`). Writes stayed in this worktree and private scratch; the only task-directory file updated was the required checkpoint. No applicable `AGENTS.md` or `CLAUDE.md` was found.

Replay uses native collective inputs and the published per-rank DDP bucket layout as authority. `pre_dp_grads` is excluded from overlap state equality because native capture waits for bucket reductions; the comparison report records that policy. Fake bucket events are metadata-only. Native timing events must be completed and marked `actual`. The remaining partial status is due to missing released native operands, which prevents real evidence-bound plans and lead dry-runs/submissions.

**2 Changes**

The implementation changes were already present when this resumed session began; I retained them and updated the permitted checkpoint. The observer and capture path changed in [core020_capture.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/megatron/profiler/core020_capture.py:219), [capture_target_native.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/capture_target_native.py:34), and [capture_target_native_timing.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/capture_target_native_timing.py:21): opt-in bucket events retain bucket/group identity, launch/completion/wait fields, and native actual-domain observations.

Replay and qualification changed in [dense_reduction_replay.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/dense_reduction_replay.py:230), [target_dense_replay.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/target_dense_replay.py:148), [target_dense_fake_work.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/target_dense_fake_work.py:13), [qualify_target_dense_operands.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/qualify_target_dense_operands.py:57), [probe_target_gradient_buckets.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/probe_target_gradient_buckets.py:15), and new [run_target_dense_overlap_qualification.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/run_target_dense_overlap_qualification.py:1), [submit_target_dense_overlap_qualification.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/submit_target_dense_overlap_qualification.py:19), and [prepare_target_dense_overlap_timing_cpu.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py:41). They bind exact bucket tensors/layouts and native order, preserve async work handles, reject mismatches, provide the zero-GPU/16-CPU source-bound qualification lifecycle with `account_gpus`, and aggregate CPU readiness.

The registry and fake matrix paths changed in [target_timing_cases.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/target_timing_cases.py:74), [target_dense_timing_matrix.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/target_dense_timing_matrix.py:48), [run_target_dense_timing_matrix.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/run_target_dense_timing_matrix.py:17), and [submit_target_dense_timing_matrix.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py:182). `dense_overlap` binds its own evidence and `20261121b3formal` marker, runs a strict untimed state preflight, and counts bucket events from native layout along with coarse/PP events.

Native timing changed in [submit_target_native_timing.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/submit_target_native_timing.py:47) and [run_target_native_timing.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/integration/megatron_fidelity/run_target_native_timing.py:18): it plans one 4-H800 job, follows Dense native off/NVTX modes and repetitions, and validates completed actual-domain bucket events. Tests were added or extended in [test_dense_reduction_replay.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/unit_tests/profiler/test_dense_reduction_replay.py:72), [test_target_dense_timing_matrix.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/unit_tests/profiler/test_target_dense_timing_matrix.py:132), [test_target_overlap_operands.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/unit_tests/profiler/test_target_overlap_operands.py:215), and [test_target_timing_cases.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/tests/unit_tests/profiler/test_target_timing_cases.py:515). The permitted checkpoint is [codex_checkpoint_2026-11-21_b3m2a.md](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-timing/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex_checkpoint_2026-11-21_b3m2a.md:1).

The 18 modified tracked files are the paths above except the three new qualification/readiness scripts and checkpoint, plus `submit_target_dense_timing_matrix.py` and `submit_target_native_timing.py` as listed. New scripts are the three named above. An untracked assignment artifact, `codex_assignment_2026-11-21_b3m2a_dense_overlap_timing.md`, was present and left untouched; its origin was not established. No released evidence was edited.

**3 Verification**

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch 2.11.0+cu130); CPU-only. `S=/data/ycfeng/tmp/codex-implement/ed3c6ab7-5395-4c94-a500-d399764b4b63/b3m2a-final-checks`.

Executed the milestone-1 overlap/profiler selection with `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 TMPDIR="$S" "$P" -B -m pytest -q -p no:cacheprovider` over `test_ddp_overlap_trace.py`, `test_ddp_overlap_trace_scaling.py`, `test_ddp_bucketing_scaling_mode.py`, `test_trace_ddp_grad_overlap_args.py`, `test_training_scaling_ddp_overlap_finalize_base.py`, `test_cmd_ddp_overlap_schema.py`, `test_cmd_subop_sync_mode.py`, `test_cmd_trace_controls.py`, `test_cmd_kernel_ground_truth_nvtx.py`, and `test_core020_backward_provenance.py`; `--basetemp="$S/pytest79"`. **PASS: 79 tests, 24 warnings.**

Executed the target/replay/timing selection with the same pytest flags over `test_target_overlap_operands.py`, `test_target_full_profile_fake.py`, `test_target_timing_cases.py`, `test_target_dense_timing_matrix.py`, `test_dense_reduction_replay.py`, `test_target_qwen_operands.py`, and `test_target_qwen_operand_submission.py`; `--basetemp="$S/pytest320"`. **PASS: 321 tests** (the requested 308-test selection plus later regressions).

Executed `prepare_target_dense_overlap_timing_cpu.py --case dense_overlap --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory "$S/replay-fixtures/run" --native-cpu-output "$S/replay-fixtures/dense-native-cpu.json" --output "$S/replay-fixtures/dense-readiness.json"` with CUDA disabled and bytecode disabled. **PASS:** four-rank CPU argument admission, 16 pinned bucket cases, two state replay cases, and async work-handle/DDP wait checks for first-batch `finish_grad_sync` and later backward-hook launches.

`git diff --check`: **PASS**. A direct overlap-off Dense prerequisite check returned `ValueError: Simulator admission capture binding changed`: released admission pins `core020_capture.py` to `a50a7360…b48f0c8`, this worktree is `9e8a6fc2…2447ae3`, and MAIN is `217dfdab…3e2fa0e`. Thus the released overlap-off Dense matrix cannot be regenerated from this source without changing its pinned evidence; no such evidence was changed. Mocked source/resource/plan and dry-run checks are included in the 321 passing tests.

Not run: real-operand qualification, evidence-bound native/fake plan preparation, platform dry-runs or submissions, GPU timing, cloud-volume reads, and commits. These were excluded or blocked by assignment constraints and the absent released input evidence.

**4 Remaining work and decisions for Claude**

MAIN currently has `target_dense_overlap_native_inputs_business_20261121b3inputs.json` with `execution_completed=false`, `qualified_native_operands=false`, error `Native operand capture failed; inspect native.log`; `target_dense_overlap_native_inputs_20261121b3inputs_verified.json` is absent. The worker log is not available in the local report and the operands are on the inaccessible cloud volume. The lead must resolve/re-run the native capture and release valid evidence before the qualification plan can prepare. This is the current acceptance blocker.

After successful native release, run from MAIN. The initial all-rank CPU argument report is required before operand qualification preparation; it uses zero GPUs on the lead host. Paths and workload counts are shown in the commands and notes below.

```bash
MAIN=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions
cd "$MAIN"
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
SDK="$STEPMIND_PYTHON"
I=tests/integration/megatron_fidelity
TASK="$MAIN/task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
S=/data/ycfeng/tmp/b3m2a-dense-overlap

"$P" -B "$I/prepare_target_overlap_cpu.py" --case dense_overlap \
  --temporary-directory "$S/native-cpu" \
  --output "$TASK/target_dense_overlap_operand_cpu_20261121b3inputs.json"
"$P" -B "$I/submit_target_dense_overlap_qualification.py" --case dense_overlap --prepare
"$SDK" -B "$I/submit_target_dense_overlap_qualification.py" --case dense_overlap --dry-run
"$SDK" -B "$I/submit_target_dense_overlap_qualification.py" --case dense_overlap

"$P" -B "$I/prepare_target_dense_overlap_timing_cpu.py" --case dense_overlap \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --temporary-directory "$S/timing-readiness" \
  --native-cpu-output "$S/timing-readiness-native-cpu.json" \
  --output "$TASK/target_dense_overlap_timing_cpu_20261121b3formal.json"

"$SDK" -B "$I/submit_target_native_timing.py" --case dense_overlap \
  --marker 20261121b3formal --dry-run
"$SDK" -B "$I/submit_target_native_timing.py" --case dense_overlap \
  --marker 20261121b3formal

MATRIX="$TASK/target_dense_overlap_timing_plan_20261121b3formal.json"
"$P" -B "$I/target_dense_timing_matrix.py" --case dense_overlap \
  --marker 20261121b3formal --output "$MATRIX"
for RANK in 0 1 2 3; do
  "$SDK" -B "$I/submit_target_dense_timing_matrix.py" --case dense_overlap \
    --marker 20261121b3formal --matrix "$MATRIX" --rank "$RANK" --dry-run
done
for RANK in 0 1 2 3; do
  "$SDK" -B "$I/submit_target_dense_timing_matrix.py" --case dense_overlap \
    --marker 20261121b3formal --matrix "$MATRIX" --rank "$RANK"
done
```

Qualification is one CPU-only job (0 GPU, 16 CPU, 64 GB); plan `target_dense_overlap_operand_qualification_plan_20261121b3inputs.json`, receipt `target_dense_overlap_operand_qualification_submission_20261121b3inputs.json`, report `target_dense_overlap_operands_20261121b3inputs.json`, cloud output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_operands_20261121b3inputs/qualification.json`. Its native prerequisites are `target_dense_overlap_native_inputs_submission_20261121b3inputs.json`, `target_dense_overlap_native_inputs_business_20261121b3inputs.json`, and the verified release file with that marker.

CPU readiness is local CPU-only, no RJob GPU/CPU allocation; it writes the registry-bound readiness report shown above. Native timing is one 4-H800/32-CPU/256-GB job; plan, receipt, business, and verified files use `target_dense_overlap_native_timing_{plan,submission,business,verified}_20261121b3formal.json`; cloud output is `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_native_timing_20261121b3formal`. It captures 3 repetitions each of `off` and `nvtx`, 5 warmup + 10 measured steps, and requires actual-domain bucket events.

The fake matrix is 4 jobs, each 1 H800/8 CPU/128 GB, at most 4 GPUs when submitted sequentially. It has 3 repetitions of `off`, `on`, `nvtx`, `on_nvtx` in that order (48 rank-mode invocations total), each with 5 warmup + 10 measured steps. Cloud output is `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_overlap_timing_20261121b3formal`; receipts are `target_dense_overlap_timing_submission_20261121b3formal_rank{0..3}.json`. Keep native and fake submissions non-overlapping to remain within the 8-H800 Stage B ceiling.

`expert_replicas_overlap` is not ready by registry data alone. The overlap matrix routes to Dense GPT replay, operand qualification accepts only `dense`/`dense_overlap`, and CPU readiness is explicitly Dense-only; Qwen-specific state/replay/qualification adaptation is required and was not built. For milestone 2b, retain the current event identity, group, trigger command/batch, launch/return, completion, and wait fields, but define an explicit simulator event contract that turns the completion-emitted record into launch/completion/wait dependencies. Keep metadata-only fake durations separate from communication durations predicted by the backend; validate first-batch and later-hook ordering before overlap attribution.

**5 Review handoff**

Inspect the replay identity/order checks, the `pre_dp_grads` comparison policy, the first-batch and later-hook observer path, native actual-domain validation, and the registry evidence branch. Rerun the two pytest selections and CPU readiness command after any source changes. After native evidence is released, rerun qualification preparation/dry-run, native timing dry-run, and all four matrix rank dry-runs before submission. No GPU timing or final acceptance is claimed.
