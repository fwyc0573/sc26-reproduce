**Both `dense_te_cp1` ranks are prepared under `20261126cp1formal2`.** The [new timing plan](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_timing_plan_20261126cp1formal2.json) has SHA-256 `3f5ad305da19a43ae5976e7b3b34cecaf58d0f5d5c1950c63ef5dd557db423ed`. All 1,702 bound files matched. Both rank commands passed local preflight and serialized as one-H800 jobs. Live admission remains for the GPU executor. No platform client, GPU, cloud volume, submission, or commit was used.

**Scope and changes.** The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel`, branch `trace-fidelity-context-parallel`, HEAD `5940778`. Project writes were limited to three preparation sources and three new evidence files. The caller's untracked `codex/assignment_cp1_timing_replan_1125.md` was already present and was left alone. No tracked task record or released JSON changed.

A preparation defect required source changes: before editing, the project's prerequisite reader accepted the released inputs, but `prepare_matrix('dense_te_cp1', '20261126cp1formal2')` raised `ValueError: Dense overlap uses its registry formal marker`. Changing only the registry marker would also have redirected the readiness lookup away from the exact file bound by the recording.

| Changed source | Behavior |
|---|---|
| [target_timing_cases.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/tests/integration/megatron_fidelity/target_timing_cases.py:45) | Separates a released native timing marker from the current replay marker. CP1 registers the new replay marker at line 150 and keeps the original readiness path at line 96. Other cases retain their existing marker behavior. |
| [target_dense_timing_matrix.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/tests/integration/megatron_fidelity/target_dense_timing_matrix.py:419) | `replay_retry_prerequisites` verifies fresh CPU readiness against current sources, binds the released native timing plan/submission/business/verification, and runs the original recording and qualification gates. The preparer and validator still require the registered replay marker at lines 456 and 561. |
| [submit_target_native_timing.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel/tests/integration/megatron_fidelity/submit_target_native_timing.py:54) | Keeps native timing preparation pinned to its original registered marker after the replay marker moves. No native timing was rerun. |

| New file under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` | Purpose | SHA-256 |
|---|---|---|
| `target_dense_te_cp1_operand_cpu_20261126cp1formal2.json` | Fresh two-rank CPU argument/constructor input; does not replace operand qualification. | `fd46ba2ef4b3851a59c3f940d1d18d11773c4ee1d6f4c3934d6c8ff5dfe1b914` |
| `target_dense_te_cp1_timing_cpu_20261126cp1formal2.json` | Four rerun probes and 1,684 source digests, including both hashing modules. | `2dc1d85bf06c29f2658887500183accd361d7fed04ca8b294730a2a90587babf` |
| `target_dense_te_cp1_timing_plan_20261126cp1formal2.json` | Two strict replays, 30 strict rank-steps and 24 timed commands; status `prepared_not_submitted`. | `3f5ad305da19a43ae5976e7b3b34cecaf58d0f5d5c1950c63ef5dd557db423ed` |

**What the plan binds.** The released `20261125cp1inputs` recording business digest remains `b410d945af4aa82f65fbc881e385ec2dddfcf6cf92c077a019064c9122519c1b`; the released `target_dense_te_cp1_operands_20261125cp1operands.json` remains `cec90f2b9ba961759f1e2112db2e4eca96dc01a9dd7f407a86c8912229c29439`. The original TE recording must still bind the original readiness JSON by path and SHA (`target_dense_timing_matrix.py:308`); its digest is unchanged at `d9782433ee54038d4bdac40c6f1ca8644a318426d4c219c43bc35ce706592ee3`. The fresh readiness passes the existing full-source and TE-stage checks in `submit_target_overlap_operands.py:21–42`. The released six-command native timing business for `20261125cp1formal` matches its verified digest `6b400e6ed6d8d9ecdb4a522897223733a3f73177e83b65985514aae07f2dd899`. Use `--native-marker 20261125cp1formal` for the eventual comparison.

The existing drift rule (`target_dense_timing_matrix.py:209–235`) keeps pinned target bytes immutable and reports changed harness files. The plan records the following `refrozen` entries; **all `unobserved` lists are empty**:

| Receipt | Changed harness files refrozen by this plan |
|---|---|
| Native recording submission; native timing submission | `audit_old_dense_work.py`, `target_work_audit.py`, `target_timing_cases.py`, `target_dense_timing_matrix.py`, `submit_target_native_timing.py` |
| Original timing readiness | Both hashing modules, `target_timing_cases.py`, `target_dense_timing_matrix.py` |
| Original operand CPU preparation | `target_timing_cases.py` |
| Released operand qualification | None |

No released input was refused. The 24 commands, their order and expectations, six simulator trace selections, protocol, resource requests and alias bindings match the interrupted plan after substituting only the output root. Each rank still has a fifteen-step exact preflight followed by three repetitions of `off`, `on`, `nvtx`, and `on_nvtx`, each with five warmup and ten measured steps. No manifest source lives in private scratch or on the cloud volume. At worker start the runner independently verifies the submission/plan, source digests and cloud aliases, then runs strict replay before timing (`run_target_dense_timing_matrix.py:149–166`).

**CPU verification — executed.** In the commands below, `W` is the working root above; `S=/data/ycfeng/tmp/codex-implement/ffc1d250-e7ea-48af-be23-bc53f1b513a2`. `source "$S/cpu-env.sh"` sets `P=/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13), `M=/data/ycfeng/tmp/megatron-target-685fb8b`, `H=$W/tests/integration/megatron_fidelity`, `D=$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, `C=dense_te_cp1`, `N=20261126cp1formal2`, hidden CUDA, and scratch cache paths.

```bash
(cd "$M" && PYTHONPATH="$M:$H" "$P" -B -m pytest "$W/tests/unit_tests/profiler/test_work_audit_tensor_identity.py" --noconftest --import-mode=importlib -q -rs -p no:randomly -p no:cacheprovider --basetemp="$S/identity-pinned")
"$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case "$C" --target-source "$M" --temporary-directory "$S/ready" --native-cpu-output "$D/target_dense_te_cp1_operand_cpu_$N.json" --output "$D/target_dense_te_cp1_timing_cpu_$N.json"
"$P" -B "$H/target_dense_timing_matrix.py" --case "$C" --marker "$N"
(cd "$W" && "$P" -B -m pytest -q -p no:cacheprovider -p no:randomly --basetemp="$S/pytest-matrix" tests/unit_tests/profiler/test_target_timing_cases.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py)
PYTHONPATH="$H" "$P" -B "$S/check-plan.py"
(cd "$W" && "$P" -B "$S/forecast.py")
```

- **PASS — identity:** 15 passed, none skipped. The first run from the project root gave 14 passed/1 skipped because the local checkout shadowed the pinned target. Running from `"$M"` exercised the pinned checkpoint test.
- **PASS — readiness and generation:** all four recorded probes returned 0: two native CPU ranks, 16 capture fixture cells, 16 causal `TEDotProductAttention` layers on each pipeline stage, and two dense replay fixture cases. The preparer wrote 24 commands and 1,702 hashes. Outputs are exclusive; use the read-only plan check for review rather than regenerating into these filenames.
- **PASS — regression and binding:** 294 registry/matrix tests passed. `check-plan.py` regenerated the matrix in memory and matched every field except `created_at`, verified all source hashes including all 1,652 target Python files, and reproduced the historical protocol. Four in-memory negative controls independently refused a wrong historical readiness binding, a stale current hasher digest, a wrong native timing business digest, and a changed pinned target source. `git diff --check` passed; `git diff --exit-code HEAD -- "$D"` confirmed no tracked historical evidence changed.
- **PASS locally for both ranks; live admission NOT_RUN.** With `STEPMIND_BACKEND` unset, the literal submitter `--dry-run` for each rank completed validation and hashing, then stopped at `submit_target_dense_timing_matrix.py:198` with `Use the real StepMind RJob environment` (exit 1). The following additional check ran the actual submitter and installed StepMind serializer (Python 3.10.6). It replaced only live status with an unavailable transport and forbade submission. Per rank: 12 matching commands; one replica; H800; requests and limits of 1 GPU, 8 CPUs and 128000 Mi; `dry_run=true`, `job_created=false`. The submitter returned **2** for the 34 deliberately unresolved status reads, and the local verification wrapper returned **0**. No successful live admission is implied. Scratch proof: [rank 0](/data/ycfeng/tmp/codex-implement/ffc1d250-e7ea-48af-be23-bc53f1b513a2/rank0-offline-dry-run.json) and [rank 1](/data/ycfeng/tmp/codex-implement/ffc1d250-e7ea-48af-be23-bc53f1b513a2/rank1-offline-dry-run.json).

```bash
for r in 0 1; do
  (cd "$S" && PYTHONPATH="$H:/data/ycfeng/steptron" STEPMIND_BACKEND=rjob KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe /data/ycfeng/tmp/stepmind-env/bin/python -B "$S/offline-dry-run.py" "$r") || exit 1
done
```

**GPU executor handoff — commands to run, not executed here.** Through the authorized executor, first check that the new `rank0` and `rank1` cloud directories below do not exist on the mounted volume and that sibling task GPU receipts are current. Leave the old rank directory intact. The live dry-run must exit 0 with no blockers; the submitter repeats accounting before submission, enforces the aggregate eight-GPU ceiling and excludes occupied task nodes (`submit_target_dense_timing_matrix.py:30–101,204–238`).

```bash
set +x
export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-context-parallel
cd "$W" || exit 1
submit_rank() { "$STEPMIND_PYTHON" -B "$W/tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py" --case dense_te_cp1 --marker 20261126cp1formal2 --rank "$@"; }

submit_rank 0 --dry-run && submit_rank 0
# In an executor shell with the same setup, after rank 0's strict replay is exact
# and its first timed command passes, repeat live admission for rank 1:
submit_rank 1 --dry-run && submit_rank 1
```

For `r=0,1`, expect `$D/target_dense_te_cp1_timing_submission_20261126cp1formal2_rank${r}.json` from the owner and `$D/target_dense_te_cp1_timing_business_20261126cp1formal2_rank${r}.json` from the worker. The cloud directories are `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp1_timing_20261126cp1formal2/rank0` and the corresponding `rank1`. Creation is exclusive (`run_target_dense_timing_matrix.py:131–147`). Keep the bound files unchanged until both owners finish and are independently released; `release_target_dense_timing_matrix.py:28–29,47–54` verifies the freeze and requires 12 PASS commands for successful release.

**Wall-time forecast from container start, excluding queue time.** The straightforward transfer of the supplied CP2 rank-3 speedup, `1,288/471 = 2.73×`, puts the CP1 startup-to-first-timed-command interval at **49.8 minutes**. For planning each rank separately, the table uses the corresponding CP2 pipeline stage and keeps setup time outside the speedup:

| CP1 rank | Fifteen-step strict replay including setup | Twelve timed commands at the old observed `off` rate | Estimated job wall time | Strict-phase margin to 2 h |
|---|---:|---:|---:|---:|
| 0, first pipeline stage | 60.0 min | 4 h 43 min | **5 h 43 min** | 60 min |
| 1, last pipeline stage | 52.3 min | 4 h 43 min | **5 h 35 min** | 68 min |

The interrupted CP1 rank-0 container ran from 12:18:09 UTC to its first timed command at 14:34:24.659 UTC on November 25, 2026: 8,175.66 s. Its strict log accounts for 706.64 s in step one and 7,447.16 s in steps 2–15, leaving 21.86 s of setup/teardown. For CP1 rank 0, I applied CP2 rank 0's measured new/old first- and second-step ratios (`288.98/729.58`, `243.52/549.94`) to those two portions. For CP1 rank 1, I used last-stage CP2 rank 3 (`258.87/715.61`, `212.38/552.76`) and the same CP1 baseline because rank 1 was never submitted. These are step-to-step comparisons from the original and faster H800 logs in `/data/ycfeng/tmp/cp2-pilot-20261125/`.

Only `repetition0_rank0_off` completed: 1,414.93 s, 15 steps, PASS. I used `12 × 1,414.93 s` per rank without assuming any timed-mode hashing speedup. The local copies of the CP1 strict and `off` business reports matched their published SHA-256s. Faster reduction hashing may shorten timed commands; profiling and concurrent volume reads may lengthen them. The estimates are planning values, not upper bounds. Both predict the first timed command before the two-hour mark; neither establishes that timed GPU utilization will prevent preemption across the full job. No exemption was enabled.

**Review handoff.** Inspect the separation between historical and fresh readiness, then rerun the pinned identity command and `check-plan.py` against the reported plan SHA. The remaining decisions are live admission, confirming both cloud paths are unused, and when to authorize each owner. GPU exactness, twelve-command completion, release, and the formal numerical comparison remain unmeasured for this marker.
