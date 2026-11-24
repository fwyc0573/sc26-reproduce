# Native Compute Attribution Failure and Correction Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded completed native analysis, source/launch RCA and observer correction preparation. |
| 2026-11-13 | Reproduced three source-scope failures and verified the prepared patch in a temporary copy; prepared sequential continuation. |
| 2026-11-13 | Distinguished independent attribution failures from existing coarse CMD measurement coverage. |

Native analysis `exp-1113-002534-662473` completed on H800 node0116 with zero requested GPUs,8CPU/32GiB. Platform/replica Succeeded; container Completed exit0/restart0; local launcher20145 exit0. The analysis did not qualify compute: all120 measured rank-steps retain unknown CUDA activity, with zero orphan correlations. Successful export/execution is not timing acceptance.

Environment: company image digest `sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, Python3.9.18, Torch2.1.2+cu121, Nsight Systems2024.4.2.133. Source `b46b11a`, same local worktree mounted from100.96.128.195. Exact submission/status are `old_dense_native_compute_1113a_submission.json` and `old_dense_native_compute_1113a_status.json`.

```bash
/opt/conda/envs/megatron_env/bin/python -u tests/integration/megatron_fidelity/analyze_old_dense_native_controls.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_controls_1112a --local-report <worktree>/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_compute_1113a.json
```

All three `nsys export --type=sqlite` operations exited0. Full databases and launch reports remain under the exact personal-cloud directory above. Bounded read-only SSH analysis used `timeout55s ssh shai-ycfeng 'systemd-run --user --scope -p MemoryMax=30G timeout50s python3 -'`, with the mounted path `/mnt/ws-jfs/ycfeng/.../old_dense_native_controls_1112a`. Scripts: `/data/ycfeng/tmp/megatron-native-attribution-read.py` and `/data/ycfeng/tmp/megatron-native-unscoped-read.py`. The initial per-activity query for132 unscoped kernels timed out; one scoped NVTX query followed by in-memory containment completed. Selected source/launch evidence is retained locally; large traces remain in personal cloud.

| Rank | Unknown activities in every measured step | Classified compute median, repetition0 (ms; incomplete) | Forward activities without phase, sample5 | Forward unknown activity sum (ms) | NCCL counted as optimizer compute (ms) |
| --- | --- | --- | --- | --- | --- |
|0 |1492 |142.294067 |1360 |20.777875 |0.011264 |
|1 |1492 |142.640530 |1360 |20.635159 |0.011359 |
|2 |1564 |141.407488 |1432 |22.309215 |0.085952 |
|3 |1564 |141.723307 |1432 |22.947549 |0.161695 |

These values are attribution diagnostics, not qualified actual compute or a simulation comparison. The unknown activity sums are sums of durations; they are not silently added to the active-union denominator. Absolute/relative fake-versus-actual errors remain unverified.

Observed causes:

1. `pretrain_llama.py:forward_step` surrounds model execution with CMD but omits `cmd.phase_range("compute")`. Exact launch scopes show `forward_step` CMD identity with no phase. The fake implementation already emits this compute phase.
2. Initial native `train_step` zeroing occurs outside CMD. For rank0 sample5, four grad-buffer fill kernels launched on the main thread under only the sample/iteration scope, totaling4.052559ms. DDP `zero_grad_buffer` calls buffer.reset, whose implementation invokes `grad_data.zero_`.
3. The other128 unscoped rank0 kernels launch on the autograd worker thread with no enclosing NVTX, totaling0.415872ms. Native controls omit `torch.autograd.profiler.emit_nvtx`, which fake controls already use. The source and thread evidence support adding the existing observer to native controls; whether it resolves all128 launches requires a fresh profile and is not yet claimed.
4. `_unscale_main_grads_and_check_for_nan` launches the first optimizer scalar collective with MAX without comm phase. Its actual NCCL launch is nested under optimizer compute. The later norm SUM collective has comm phase. Kernel names alone do not determine reduction semantics: MAX is established by source and collective ordering, not the kernel's shared name.

Prepared changes use existing mechanisms: forward compute phase, standalone optimizer zero-grad phase and nonfinite comm phase. The3-source patch is prepared at `/data/ycfeng/tmp/megatron-native-scope.patch` and Python3.9 AST passes; production files stay unchanged until the current input capture completes. Native controls now enable existing engine-frame NVTX only with phase observation and clean it up on exit; source provenance includes the entrypoint and native capture script.

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_capture_steps.py -k native_controls
```

CPU Python3.12.13:2 passed,19 deselected in0.19s. Initial2 failures were fixture misuse of Mock for context-manager methods; corrected to MagicMock, with no production behavior workaround. Native wrapper Python3.9 AST PASS. Expected off mode: zero emit/enter/exit calls. Expected phase mode: one emit/enter/exit call. Actual matched2/2, PASS. GPU effect remains unverified. The running15-step input capture and its production/audit paths have not changed.


Source-scope regression preparation: `tests/unit_tests/profiler/test_native_compute_scopes.py` executes the actual zeroing, forward and nonfinite-reduction AST bodies. Current production:3 failed/3 passed in0.26s; observed-mode cases fail at their missing phase, and off-mode cases preserve their exact operation calls. The inspected patch was applied only to `/data/ycfeng/tmp/megatron-native-scopes-prepared`, where the same six checks and Python3.9 AST all pass. Current production source is unchanged; GPU attribution remains unverified. Proof: `native_scope_preparation_check.json`.

A local continuation launcher is prepared at `/data/ycfeng/tmp/megatron-dense-fidelity-continuation.py`. It waits for the existing input job, verifies creator/localNFS/replica/container success and60rank-steps/240collectives, refuses changed source or patch, then applies the inspected correction and verifies/commits it. It runs the decided native4GPU controls plus the affected four mixed-precision tests, releases that job, runs0GPU attribution, and starts1GPU formal fake only if native attribution is qualified. The accepted5/10/3 window and all native norms are checked; jobs are sequential to avoid host competition. Dry-run and Python3.10 syntax PASS, planned GPUs[4,0,1], unique names and personal cloud paths verified. No next GPU job has been submitted at preparation time.

At00:43:50HKT the existing launcher's batch status endpoint returned HTTP500. The launcher stayed alive; a later personal direct-object API read succeeded and the input worker remained Running. This is a monitoring API error, not a measured training failure. At00:50:57HKT all ranks had completed steps0–4; no final input qualification report existed. Evidence: `old_dense_matched_inputs_1113a_progress.json`.

Measurement-semantics clarification (2026-11-13): native means the real four-GPU execution, not a Megatron-provided profiler. `pretrain_llama.py:forward_step` already executes the model inside `with cmd`, and `CMD.__enter__/__exit__` records CUDA-event elapsed time when timing is enabled. The new analyzer independently requires an explicit phase to put launch-correlated activity into its compute/communication/replay buckets. The missing forward compute label therefore explains `op=forward_step, kind=None` in this analyzer; it does not prove the existing forward timer omitted the observed 20.635159–22.947549 ms of GPU activity. The prepared scope correction fixes observation coverage. No measured improvement to the original forward timer has yet been established. This baseline has overlap disabled; none of these classifications is a slowdown kernel category. Final simulator operations and reported phase totals remain coarse F/B/optimizer.

Verification for this clarification: inspected `pretrain_llama.py:243–303`, `megatron/profiler/cmd.py::CMD.phase_range`, `CMD.__enter__`, `CMD.__exit__`, and `tests/integration/megatron_fidelity/analyze_nsys_launches.py::summarize`, `analyze` from HEAD `721e323`. Expected existing forward CMD enclosure and separate analyzer phase requirement: both observed, PASS. The event span versus active-union distinction follows the inspected calculations; launch-gap causes and qualified fake-versus-native errors still require matched measurements. No source or GPU run configuration changed in this clarification.
