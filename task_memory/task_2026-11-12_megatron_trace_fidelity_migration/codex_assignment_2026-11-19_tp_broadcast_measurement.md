# Task: Prepare an H800 measurement of the actual TP2 get_batch broadcasts

## Goal
The target Qwen tensor-parallel case (TP2) broadcasts each microbatch's batch tensors inside the TP group (`get_batch_on_this_tp_rank`). The simulator currently has no measured cost for broadcast: the analytical backend's NCCL profile table (`megatron-sim-engine/src/core/comm_sim/nccl_comm.py`, `NCCL_COMM_DB`) has no broadcast entry, and `collective_sim_backend.py` raises `NotImplementedError` for it. The accepted rule is that broadcast cost must come from a measurement on the target runtime; substituting another collective, a scaling factor or zero duration is not allowed.

This assignment prepares that measurement, ready for the lead to submit; it does not submit it:
1. The existing two-rank measurement workload `tests/integration/megatron_fidelity/measure_dense_allreduce.py` can measure broadcast cases with the same protocol and report structure it uses for all-reduce (explicit warmup/measured/repetition counts, per-rank synchronized spans, endpoint value checks, environment and topology capture). Broadcast uses the case's source rank and checks that every rank ends with the source's values. Existing all-reduce behavior and its retained case files stay valid.
2. A cases file in the task directory with the three distinct actual payloads from `target_qwen_batch_broadcast_cases_20261119zzcw.json` (int64 [1,256] = 2048 B, bool [1,1,256,256] = 65536 B, float32 [1,256] = 1024 B), source rank 0, group size 2. Derive it from that file; do not retype values.
3. A launcher and worker under `/data/ycfeng/tmp/` with marker `20261119ds`, modeled on `/data/ycfeng/tmp/megatron-target-allreduce-launch-1115jf.py` and `/data/ycfeng/tmp/megatron-target-allreduce-worker-1115jf.py`: one replica, 2 H800, 8 CPU, 64 GB, company image and environment recipe from the same prior receipt, protocol `--warmup-steps 5 --measured-steps 10 --repetitions 3`, cloud output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_broadcast_20261119ds`, receipt `target_qwen_tp_broadcast_submission_20261119ds.json` and business `target_qwen_tp_broadcast_business_20261119ds.json` in the task directory. The launcher supports `--dry-run` (no job), records the job name when created, blocks until the job ends, and records the terminal phase, replicas and source-hash verdict. It refuses to submit unless active task GPUs + 2 <= 8, counting the receipts listed below while they are not terminal. It binds sha256 hashes of every source the job reads.

Acceptance: the workload's existing checks still pass; a CPU-side check shows broadcast cases are parsed and validated (byte counts match dtype × shape, source rank within the group) and rejected when inconsistent; the launcher `--dry-run` prints 2 GPU / 8 CPU / 64000Mi resources and the full command, run with the StepMind environment below. Report the exact dry-run output.

## Approach
- Reuse the existing measurement workload and launcher pattern; dispatch on the case's `comm_func`. Do not add options for collectives other than all-reduce and broadcast.
- `ResourceConfig` accepts `node_selectors` (see the 1115jf launcher); use it if a node exclusion is needed instead of patching `Task.to_k8s_template`. No node pinning is needed for this measurement.
- GPU accounting receipts (count only those whose job is not terminal; read job phase from the platform as the 1115jf/zzdj launchers do): `target_dense_native_nvtx_submission_20261119dk.json` (4 GPU, currently waiting to start), `target_qwen_expert_timing_submission_20261119dq_rank0.json`, `target_qwen_tp_timing_submission_20261119dq_rank4.json`, `target_dense_timing_fit_submission_20261119zzdj_rank{0,1,2,3}.json`.
- The profile-table change in `nccl_comm.py` and analytical routing of broadcast come in a later assignment, after the measurement exists. Do not change simulator code in this assignment.

## Scope and context
- Working root: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions (branch trace-fidelity-target-reductions).
- Task records: task_memory/task_2026-11-12_megatron_trace_fidelity_migration/{requirements.md,plan.md,progress.md}. Leave task records, Git and commits to the lead.
- Frozen sources: a running GPU job binds hashes of `megatron/profiler/core020_capture.py`, `megatron/profiler/cmd.py`, `tests/integration/megatron_fidelity/run_old_dense_native_controls.py`, `tests/integration/megatron_fidelity/target_runtime_probe.py`, `tests/integration/megatron_fidelity/capture_target_native.py` and everything under `/data/ycfeng/tmp/megatron-target-685fb8b`. Do not modify them.
- Writable: `tests/integration/megatron_fidelity/measure_dense_allreduce.py`, new test files under `tests/unit_tests/` if you add a regression, the new cases JSON in the task directory, and new files `/data/ycfeng/tmp/*20261119ds*`. Do not edit other existing files.
- No GPU job submission, no platform writes. Read-only platform queries are allowed only through the StepMind environment for the dry-run.
- Environment: target runtime `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12, Torch 2.11). StepMind dry-run: `export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com; source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh; export STEPMIND_BACKEND=rjob; cd /data/ycfeng; "$STEPMIND_PYTHON" -u <launcher> --dry-run`. Do not print credentials. Temporary files go in /data/ycfeng/tmp.

## Expected return
- Report language: English.
- Changed and new paths with behavior, checks with expected and actual results, the full dry-run output, and remaining limitations.
