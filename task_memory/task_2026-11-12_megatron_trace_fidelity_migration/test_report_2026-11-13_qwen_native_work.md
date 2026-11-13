# Native Qwen Work Audit

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified complete native16rank/240step work and first-step fake discrepancies; queued full comparison and native step references. |
| 2026-11-13 | Recorded native placement on node0320 and verified the separate eight-rank timing analysis prerequisite. |
| 2026-11-13 | Prepared retained native/fake comparison and activated the explicitly approved Dense-stop continuation. |
| 2026-11-13 | Added microbatch-specific native backward tensors after observing all-zero fake expert work;11CPUchecksPASS. |
| 2026-11-13 | Added actual native MoE tensors to the existing replay-directory capture and verified CPU hooks and command construction. |
| 2026-11-13 | Activated the conditional launcher after its dry-run; no native job submitted yet. |
| 2026-11-13 | Prepared the retained eight-rank native audit and verified command construction. |

## Scope and reason

The existing native timing-control runner records coarse operation counts and optimizer outcomes. The existing work auditor also records parameter and optimizer fingerprints, leaf module layouts, MoE input/routes/dispatch layouts and pipeline values. This runner reuses that auditor for the two accepted Qwen cases and saves actual native pipeline activations/output gradients through its existing replay mechanism. Those observations are needed before accepting fake-versus-native timing. No native collectives are replaced and no timing result is inferred from the audit.

## Preflight command

`PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/run_old_qwen_native_work.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_native_work_1113a.json --cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --dry-run`.

Environment: Python3.12.13 on the CPU host; the actual old-worker command will select Python3.9.18/Torch2.1.2/TE1.3through the established absolute interpreter. Expected two serial native commands, each8ranks/8microbatches,5warmup/10measuredsteps,train_iters=lr_decay_iters=15,traceoff/overlapoff,existingpipelineoperandcapture andoptimizerfingerprints. Actual command construction matches all fields: PASS. Python3.9grammar anddiffchecks: PASS.

Expected runtime acceptance: every rank completes15steps, each8F/8B/1finalization/1finite successfuloptimizer and nonemptyoptimizerstate evidence; rawmodule/MoE/parameter/state/pipeline observations stay inpersonalcloud. Native/fake matching and5%/10%timing require subsequent comparison. GPUrun remains pending until the task has eight GPUs available under its total ceiling; this preparation submits no job. No timing values or errors are available.

## Conditional launcher

`bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-work-continuation-1113a.py > /data/ycfeng/tmp/megatron-qwen-native-work-continuation-1113a.log 2>&1` started session40574. The preceding `--dry-run` session19852 exited0 and verified two retained8-rank commands, existing personal-cloud paths, exact worker interpreter, and all three current GPU dependencies. Local SDK environment is Python3.10.6/brainpp2.8.6.

Receipt `old_qwen_native_work_continuation_1113a.json` remains `waiting_for_current_task_gpu_jobs`, no job name. Both corrected Qwen dependencies are now Succeeded; Dense `exp-1113-093713-924416` remains Running. The launcher reads successful terminal receipts and then uses personal Python API to require Succeeded replicas and terminated exit0 containers before requesting8H800/64CPU/256GB/codesign. This keeps the total task allocation within8. Preserve session40574 and the Dense63909/22631 launchers. Native GPU results, matching and timing are still pending.

## Native MoE values for the remaining identity diagnosis

Observed gap in available evidence: the completed fake audit has hashes for dispatched MoE inputs and expert outputs, while the native runner originally retained only those hashes plus pipeline operands. A differing hash can identify a value mismatch but cannot recover the values needed to locate the first differing expert row. Preserve those values during the already-planned native allocation rather than requiring a second eight-GPU collection.

`audit_old_dense_work.py` reuses `--native-replay-directory`: in native mode it retains actual MoE inputs, routing indices/scores, dispatched inputs, token counts, expert outputs and final outputs, labelled by layer/microbatch. Each complete step writes one tensor snapshot under `<native-replay-directory>/moe/rank<R>/step<S>.pt`; the audit JSON contains its path, size, rank, step and record count. CPU copies are independent so later tensor mutation cannot alter the snapshot. The normal hash-only observer remains available. This adds diagnosis evidence without replacing native values or collectives, and it does not supply fake replay outputs or timing measurements.

`run_old_qwen_native_work.py` requires the snapshot file and a record count equal to that step's actual MoE records, then retains the small receipt. The existing waiting launcher uses the same command and captures source hashes at submission; no new GPU job or flag is introduced. Snapshot buffers live only for the current step in worker memory; completed tensor files stay in the personal cloud directory.

Validation command: `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_moe_snapshot.py tests/unit_tests/profiler/test_work_audit_tensor_identity.py tests/unit_tests/profiler/test_work_audit_optimizer.py --tb=short`.

Expected exact raw values at six observed boundaries for two microbatches, correct BF16 storage, independent tensors after source mutation, exact loaded rank/step/count, and unchanged hash-only outputs. Actual **9 passed in3.50s** on the CPU environment, Python3.12.13/Torch2.11.0+cu130. The new tests invoke the actual observation hooks and snapshot writer with a small CPU MoE; dispatcher/expert calculations are substitutes. They do not qualify distributed CUDA execution.

Repeated the native runner's exact preflight command above, output `/data/ycfeng/tmp/megatron-qwen-native-work-snapshot-dry-run-1113b.json`: two8-rank/8-microbatch commands,15train steps,traceoff/overlapoff,existingnative-replay-directory andoptimizerfingerprints: **PASS**. Python3.9 AST grammar for changed auditor/runner/test and `git diff --check`: **PASS**. Native GPU snapshot collection, model/state identity and5%/10% acceptance remain pending.


## Backward values required by the zero-valued expert finding

The completed fake audit shows nonzero MoE inputs but zero dispatched inputs, expert outputs, final MoE outputs and expert gradients at every observed step. Exact counts and limits are recorded in `test_report_2026-11-13_qwen_work_audit.md`. Forward snapshots locate the changed values; corresponding backward tensors are needed to distinguish missing expert output gradients from differences in the local expert calculation. Retain them during the same planned native job instead of discovering their absence after the eight-GPU collection.

The existing native tensor observer registers hooks only when a retained tensor participates in autograd. It copies the gradients of MoE input, dispatched input, expert output and MoE output into the same layer/microbatch record; routing-score gradients are retained when present. Each hook closes over that record, so delayed or reversed microbatch backward execution cannot write into a later forward's record. Hooks return no replacement gradient. Hash-only observation has no such hooks. The existing snapshot receipt counts records with all four required backward boundaries, and the native runner requires that count to match the observed MoE records. No core communication replacement, fake replay, new run flag or timing claim is introduced. Audit CPU copies can perturb execution and remain excluded from timing acceptance.

CPU red command: `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_moe_snapshot.py --tb=short`. Before the change:1failed/3passed in2.27s, missing `input_gradient`. Log `/data/ycfeng/tmp/megatron-qwen-native-backward-red-1113a.log`.

CPU green command: `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_moe_snapshot.py tests/unit_tests/profiler/test_work_audit_tensor_identity.py tests/unit_tests/profiler/test_work_audit_optimizer.py --tb=short`. **11passed in4.88s**, Python3.12.13/Torch2.11.0+cu130/pytest9.1.1. Log `/data/ycfeng/tmp/megatron-qwen-native-backward-green-1113a.log`. Actual observer/writer checks verify all four analytical gradients for two forwards followed by reversed backwards, unchanged input gradients, independent copied gradients after mutation and save/load, and unchanged hash-only backward. They use the small CPU MoE substitute, not distributed TE or grouped-GEMM CUDA kernels.

Repeated the exact native preflight command above; output `/data/ycfeng/tmp/megatron-qwen-native-backward-dry-run-1113a.json`: two8-rank/8-microbatch cases,15steps,traceoff/overlapoff and existing native replay/optimizer evidence PASS. Python3.9AST anddiffchecksPASS. Unique launcher40574 still waits; Dense remains active and no new GPU allocation exists. The launcher records final source hashes when it submits. Native gradient capture and all matched-value/timing criteria remain pending.


## Approved stop route and work comparison

The user approved retaining the original Dense first repetition, stopping only `exp-1113-093713-924416`, and then continuing the unchanged prepared eight-H800 native audit once containers end. Authorization and accepted stop request are retained in `old_dense_baseline_stop_approval_1113a.json` and `old_dense_baseline_stop_request_1113a.json`. Actual stop request: 2026-11-13 15:37:54 HKT. RJob/replica stop timestamps and controller close event match that request. Later platform observations still show Running; a direct Pod read returned HTTP403. These observations do not prove container termination.

Exact continuation command:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-work-after-approved-baseline-stop-1113a.py
```

Launcher session62913 now waits for the original native owner's real dependency-failure receipt; its exact two-case worker command, eight-GPU shape and ended-container guard remain unchanged. No native job name exists yet. The original waiters preserve their actual states; no baseline completion flag is modified.

`tests/integration/megatron_fidelity/compare_qwen_work_audits.py` reuses normalized tensor identities, named gradient comparisons and zero-storage identity checks. It compares initial parameters, batches, pipeline operands, module layouts, explicit MoE layer/microbatch identities, dispatch/expert/output values, gradient boundaries and optimizer/model state. The retained fake audit covers only tensor-parallel ranks0/7; missing native case/rank coverage is recorded, and the comparison is diagnostic only.

CPU checks used `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -` with `sys.path.insert(0, 'tests/integration/megatron_fidelity')`: import PASS; source `ast.parse(..., feature_version=(3,9))` PASS. Loaded `old_qwen_fixed_routing_fit_1113c.json`, retained its first command's first audit step, and called `compare_rank(audit, audit, 5)`. Initial-parameter equality, every work check and each gradient comparison are exact: PASS. A deep copy changed only the first MoE `dispatched_input.sha256` to `diagnostic-mismatch`; that record's dispatched-input check and the step `moe_values` check both fail: PASS. These checks use retained fake evidence only and establish no native result.

Native collection, actual value/state comparison, timing impact and full three-repetition5%/10% acceptance remain pending. No core or native-observer extension was added.


## Worker-exit verification and native submission

The first approved continuation attempt created no native job and rejected the stopped replica's stale Running container snapshot. Its failure is preserved in `old_qwen_native_work_after_baseline_stop_1113a.json`. The prescribed runbook documents that stopped replicas can retain older running container fields. No container exit code is invented from that snapshot.

A personal Python incident-log query for the exact RJob/replica returned HTTP200 and one row after the approved stop: at2026-11-13T07:42:57.142017Z, the same pod/node reports `ExitCode= -1`. Replica finishTimestamp is07:47:53Z, RJob finishTime07:47:56Z; both phases areStopped and no task is active. Evidence `old_dense_baseline_worker_exit_1113a.json` binds object UIDs, replica/node, exact request path/window and the original exit row. This establishes worker exit separately from the retained container snapshot; it is an intentional stop, not a successful business completion.

The new temporary continuation verifies the exact approved job/actor, Stopped job and replica, no active task, matching object UIDs and exactly one same-pod/node worker exit between replica stop and finish timestamps. Direct Python execution of `verify_dense_worker_exit` with the actual retained evidence passes. Five altered inputs—Running replica, missing exit, wrong UID, exit before the stop and active task—are each rejected. Python3.9 AST passes. Previous receipts remain unchanged.

Executed command:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-work-after-approved-baseline-stop-1113b.py
```

Session26293 submitted `exp-1113-155151-483041` at15:51:51HKT:8H800/64CPU/256GB,codesign. Its15:52:44 platform read showsStarting/Pending, creator i-fengyicheng, and exact current-host NFS source100.96.128.195 to the replay worktree. Native business completion remains pending. The seven captured source hashes must remain stable during this run.

Zero-GPU comparison command:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-fake-work-comparison-launch-1113a.py
```

Dry-run session38135 and Python3.9 AST pass:0GPU/8CPU/32GB, the same company image, local replay worktree and personal cloud output. Session37080 waits for the exact native job's Succeeded receipt and complete business outputs before submitting the comparison; it allocates no waiting GPU. Native collection, comparisons and timing impact remain pending.


Latest platform checkpoint at2026-11-13 15:57:28HKT: nativeRJob remainsStarting; replicaPodScheduled=False/Unschedulable, assigned0. The scheduler returns `coscheduling prefilter resource gap: map[] member gap 1`. No node or worker GPU has yet been observed. Preserve this exact queued job and its live launcher; do not duplicate submission or treat queued work as a native validation result. The later CPU comparison has a real dependency on complete native artifacts.

Local source check confirms all seven native workload SHA256 identities unchanged. Native launcherPID1272673/session26293 and comparison waiterPID1321954/session37080 remain alive. HEAD38c89d7 contains the verified stop route; native source identity remains its captured853c036 code/hashes. Completed GPU values, final audit files, comparison outputs and numerical timing acceptance remain unavailable at this checkpoint.


## Resumed native placement and analysis prerequisite

Personal API command `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-platform-1113b.py` at2026-11-13 16:12:20HKT observes the same exact job, UID, creator and local NFS source. PodScheduled=True, node0320; container state remains waiting/ContainerCreating, imageID empty, restart0. Evidence `old_qwen_native_platform_1113c.json`. Placement is observed; actual worker GPU, native tensors, business completion and terminal success are still pending. Both existing launcher PIDs remain alive.

Independent CPU timing preflight corrected the existing analyzer's four-rank/fixed-Dense-filename assumptions for the required two eight-rank cases. Exact four-rank summaries remain unchanged,43affectedCPUchecks and actual Qwen12command dry-run pass. Evidence `test_report_2026-11-13_native_compute_manifest.md`. This is not a native observer extension and all seven active native/comparator source identities remain unchanged. No second GPU job or timing measurement was submitted.


## Completed native audit and first-step comparison

Native `exp-1113-155151-483041` completed both expert_replicas and tensor_parallel. Each case has eight actual H800 ranks, each15steps (five warmup and ten measured identities). Every step contains8F/8B/1finalization/1successful finiteoptimizer and48MoE layer/microbatch records with all four required backward tensors. Total240ranksteps/11,520MoErecords. Actual worker Python3.9.18/Torch2.1.2, eightH800confirmed by nvidia-smi, node0320, pinned company imageID and current-hostNFS match. Container started16:11:06HKT and exited16:22:13HKT with exit0/restart0; replicaSucceeded finish16:24:21HKT, owner completed16:24:26HKT. Exact source hashes remain unchanged. Evidence `old_qwen_native_work_1113a.json` and completed owner `old_qwen_native_work_after_baseline_stop_1113b.json`. Raw tensors/audits remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_work_1113a/`.

The existing zeroGPU/8CPU/32GB comparison waiter submitted `exp-1113-162428-011074` at16:24:28HKT. Full comparison remains queued. Because native files are complete, a bounded read-only SSH query selected first-step metadata from native tensor_parallel ranks0/7 and reused actual `compare_rank` on corresponding fake first steps. Exact commands are in progress.md; selected native reads stay in `/data/ycfeng/tmp/megatron-qwen-native-first-step-1113a.json`, compact diagnostic in `old_qwen_native_fake_first_step_1113a.json`. No native snapshot was modified and no extra GPU/CPU job was submitted for this selection. Complete-run coverage is not inferred from the selection.

Observed first-step defects: rank0 initial embedding shape24704x1024 versus fake24640x1024; native/fake output-layer rank7 layouts256x1x24704 versus128x1x24640. Native labels/loss-mask/attention-mask retain256sequence, fake slices them to128. Native dispatched inputs, expert outputs and MoE outputs are nonzero; fake counterparts are zero at the first record of both ranks. Routing indices/counts match, scores differ. Initial parameter comparison differs in one of55rank0 parameters and25of56rank7 parameters; all55/56gradient identities differ at each recorded boundary. Native/fake batch and pipeline values differ. These are work/value qualification failures, not numerical timing failures or measured timing-impact estimates.

Source inspection identifies physical-TP vocabulary padding and the ordinary fused ColumnParallelLinear sequence gather as separate structural causes to test. Rank7 physical-versus-logical RNG remains a hypothesis. Continue from the earliest initial/layout mismatch before claiming all downstream differences arise from fake all-to-all. The first-step evidence still establishes no5%/10%pass.

After native containers ended, off-only native step reference `exp-1113-162740-083100` was submitted at16:27:40HKT, eightH800/64CPU/256GB/codesign; zeroGPUcomparison runs independently. Existing native control runner uses both cases,5warmup/10measured/3repetitions, noCMD/noNVTX/noNsight/nointeriorboundarysync. CPU actual-command construction and Python3.9AST pass. Scope is unperturbed native step reference only; compute oracle, matched fake work and simulator accuracy remain pending. Launcher51257 remains alive and owns the eightGPUceiling. Receipt `old_qwen_native_off_controls_submission_1113a.json`; script `/data/ycfeng/tmp/megatron-qwen-native-off-controls-launch-1113a.py`. Keep its recorded sources frozen during this run; use a separate worktree for demonstrated fake fixes.
