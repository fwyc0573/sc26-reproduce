# Complete Qwen Native Input Windows

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded six complete native windows, independent identities, terminal state and355-source release. |

## Acceptance and observations

The native deterministic-backward input capture must complete two approved smaller-Qwen topologies, three independent repetitions, five warmup and ten measured steps, all eight ranks and eight F/eight B/one optimizer per step. Every rank must complete its gradients/finalization and a successful finite optimizer update. This capture records input/state evidence; its diagnostic waits and I/O prevent treating it as an unperturbed timing reference.

`qwen_native_formal_inputs_1114ew.json` contains six completed commands, allreturn0. Independent verification passed720 complete rank-steps,480 measured rank-steps,5760 forward calls,5760 backward calls and720 successful optimizer steps. All six cloud work reports match their published hashes. TP2 repetition2 SHA256 is `ed0fe33871b80c343629361458f1d85c03b78144cc230c0441418a856932787a`; all six identities are retained in `qwen_native_window_identity_1115m.json`.

Native RJob `exp-1114-232206-991894`, owner92247: Succeeded, replicaSucceeded, containerexit0, restart0, creatori-fengyicheng, actual pinned companyimage and localNFS match, node0084. Actual worker `nvidia-smi -L` records eight NVIDIAH800. All355 submitted source hashes match. Owner92247 was consumed with exit0 before the independent terminal check; only this reader is released. Actual GPU containers are terminated, so the next eight-H800 fake allocation is now permitted by the B-stage aggregate ceiling.

## Exact commands and environment

Native worker: `/data/ycfeng/tmp/megatron-qwen-native-windows-worker-1114ey.py`. Launcher: `/data/ycfeng/tmp/megatron-qwen-native-windows-launch-1114ey.py`. Exact business argv is `work_command` in `qwen_native_formal_inputs_submission_1114ey.json`; each of the six native subprocess argument arrays and cloud paths is retained in the complete business report.

```bash
timeout 60s ssh shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-native-window-identities-1115m.py > /data/ycfeng/tmp/megatron-qwen-native-window-identities-1115m.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-native-windows-terminal-1115m.py
```

Both independent commands exit0. The second prints `QWEN_NATIVE_FULL_WINDOWS_INDEPENDENT_PASS 720 rank-steps,355hashesreleased`. Report: `ended_owner_verification_1115m.json`.

Worker Python3.9.18/companyTorch2.1.2; local personal launcher Python3.10.6/StepMindPythonRJobBackend. Pinned image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. RJob requests8H800/64CPU/256000Mi, codesign, local source mount and personal cloud volume. Platform NCCL environment is preserved.

## Limits and next actions

Complete native inputs stay under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_formal_inputs_1114ew/`. They remain required consumers' inputs and must not be cleaned. All three expert-replicas windows have CPU input readiness; TP2window0 has now completed pipeline and parallel qualification, with optimizer/CLI pending. TP2window1 continues parallel qualification. TP2window2 is ready for the prepared CPU entry.

Prepared1115e full fake now has its actual native355-source/container-release prerequisite. This native result does not establish current fake state, capture compute fidelity, default simulator/overlap accuracy, target migration, B/A completion or final skill delivery. Previously recorded Dense failures remain unchanged.
