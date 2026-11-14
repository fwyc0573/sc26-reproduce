# Dense Same-CMD Diagnostic Readiness

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Added rank2/repetition0 same-CMD forward elapsed/active/span observations; full captures and CPU scheduling remain incomplete. |
| 2026-11-15 | Verified actual one-H800 diagnostic submission and live 366-source identity; capture is still in progress. |
| 2026-11-15 | Recorded actual company CPU command/input qualification, source release and one-GPU sequential preparation. |

The retained Dense raw-forward comparison fails its5% bound: rank3/repetition0 group median64.495ms fake vs69.440ms native, absolute4.945ms,7.121255760%. The separate default simulator failure is repetition1/sample5,357.310ms predicted vs309.120606631ms actual,48.189393369ms/15.589188276%. These raw/event and step results remain separate from GPU-active compute. The exact first-forward spike has no simultaneous activity in that original capture.

`tests/integration/megatron_fidelity/run_dense_cmd_diagnostics.py` supplies that missing capability using the already qualified formal command plan and existing strict reduction/conservation checks. Rank2andrank3 each retain off/on/nvtx/on_nvtx for three repetitions of5warmup+10measured steps. Nsight uses existingcuda/nvtx observation plus its installedprocess-tree CPU scheduling option. One physical H800 executes both logical ranks sequentially. No timer/arithmetic/schema/tolerance or ordinary launch-gap deduction changes. This is a focused diagnosis and cannot establish full all-rank formal acceptance.

```bash
python3 tests/integration/megatron_fidelity/run_dense_cmd_diagnostics.py --prepared-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_subop_formal_prepared_1114dq.json --rank 2 --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_cmd_diagnostic_1115as/rank2 --scratch-directory /workspace/tmp/dense_cmd_diagnostic_1115as/rank2 --local-report /data/ycfeng/tmp/megatron-dense-cmd-diagnostic-rank2-1115as.json --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-cmd-launch-1115as.py cpu
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-dense-cmd-cpu-identity-1115aw.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-cmd-cpu-terminal-1115aw.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-cmd-launch-1115as.py gpu --dry-run
```

Local launcher Python3.10.6/brainpp2.8.6; workerPython3.9.18/Torch2.1.2, qualified company image digestb7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Actual CPUjobexp-1115-015852-142502 requested0GPU/8CPU/32000Mi/codesign. Expected24actual argument parses and cheap immutable input checks. ActualPASS:24parses,60manifest hashes,240collective payload sizes,240pipeline sizes/links and2published initial-weight identities. Installed Nsight help verifiesprocess-tree support. No GPU was allocated for preparation.

Owner36818consumedexit0. Independent cloud reportSHA equals localbusiness; personalAPI verifiesSucceeded/container0/restart0/image/localNFS/creator, different node from current TP2, and363unchanged source hashes. CPU reader released. Evidence: `dense_cmd_cpu_1115as.json`, `dense_cmd_cpu_identity_1115aw.json`, `dense_cmd_cpu_terminal_1115aw.json`, `dense_cmd_cpu_submission_1115as.json`. Supplemental unchanged imported analyzer Git identities: `dense_cmd_import_identity_1115ax.json`. No new persistent synthetic tests were added.

GPU SDKdry-run expects1GPU/32CPU/256000Mi, one replica, sequential ranks2/3. CPU-qualified child argv remains identical; only physical execution order changed after source release. Actual GPU measurement is pending and requires independently completed TP2/state/source/container release, already verified in1115au. Its full outputs will stay at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_cmd_diagnostic_1115as/`; worker-local scratch holds temporary caches.

Before measurement, distinguish three falsifiable causes: event/record initialization predicts a first-command event gap without proportional active-work growth; extra host/replay wait predicts a corresponding CPU/scheduling or explicit replay gap; GPU execution/contention predicts longer active execution or foreign activity. The new captured CMD must supply the evidence. No historical sample is removed or replaced and no pure-compute, overlap, migration, B/A or completion PASS is claimed.


## Actual GPU execution in progress

`bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115bb.py` exits0. Independent personal API reports exp-1115-020941-715401 Running, pinned image, correct local NFS, restart0 and366 source hashes unchanged. Allocation is1H800/32CPU/256000Mi with sequential rank2/rank3. The live rank2 report records Python3.9.18 and NVIDIA H800 UUID GPU-7d515f08-bba9-1778-d8d5-05ac64eb6c37. Submission/live identity: PASS. Capture/work/activity/terminal and compute/step accuracy: PENDING. Launcher owner4294 must remain alive. Evidence: dense_cmd_gpu_submission_1115as.json and current_readers_1115bb.json.

## Partial same-CMD forward evidence — PASS for scoped observations only

Independent read confirms rank2/repetition0off/on/nvtx/on_nvtxreturn0 and bothSQLiteexportsreturn0. Complete24captures and current all-rank comparisons remain pending. Exact read script `/data/ycfeng/tmp/megatron-dense-same-cmd-forward-1115co.py` adapts the existing `tests/integration/megatron_fidelity/inspect_dense_forward_gaps.py` to these two current SQLitefiles without altering any frozen source. BoundedSSHread uses60seconds andPythonRLIMIT_AS30GiB. The first attempted systemd scope was unavailable (`Interactive authentication required`); no query ran in that attempt. The successful bounded read is saved as `dense_same_cmd_forward_partial_1115cp.json`, retaining all10measured samples/40forwardcommands per mode.

| Rank2/repetition0 mode | CMD elapsed median ms | GPU active median ms | Sum of command GPU execution spans median ms | Span minus active median ms |
| --- | --- | --- | --- | --- |
| nvtx | Undefined: timer disabled | 22.320018 | 96.516721 | 74.194315 |
| on_nvtx | 94.170000 | 22.311585 | 93.052514 | 70.730057 |

Foron_nvtx, median per-sampleCMDelapsed-minus-GPUspan is1.1345315ms. This difference is reported as an observation, not fake/native compute error or a correctionfactor. Activeunion alone omits ordinary launch gaps; all1432activities per measured sample remain. No gap is deducted fromCMDcompute. The sampledSQLitefiles expose noCPUcontextswitchtables, and these logwindows contain no explicit reason; host contention therefore remains unverified. ProfiledGPUspan and elapsed are distinct from unprofiled compute/step. Historical7.121255760%rawforward and15.589188276%defaultstep failures remain.
