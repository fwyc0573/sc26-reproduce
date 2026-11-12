# Complete-Model Autograd Engine Attribution

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded actual four-rank engine capture and same-trace node-only comparison; retained remaining unknown activity. |

## Result and cause

Every measured fake rank has128 FP16 gradient-add launches outside Node posthooks. Official Torch2.1.2 engine.cpp calls InputBuffer::add after call_function returns, while the real autograd::engine::evaluate_function RECORD_FUNCTION spans both. Node-hook ranges alone omit that GPU work. Production native/fake standard/custom backward now uses the existing node provenance context. Diagnostic capture enables official torch.autograd.profiler.emit_nvtx after setup and exits after all samples; its boundary synchronizations are outside measured samples.

The analyzer assigns an actual enclosing same-thread engine frame only when its explicit child node labels have a unique non-null cmd_uid. It does not use adjacent time, sequence labels, kernel names or a guessed worker thread. CPU fixture reproduces an add after the Node hook and checks this exact rule. On the same measured GPU trace, all128 previously unknown adds per rank are recovered with0.415–0.418ms of active backward computation.

## Measured same-trace comparison

| Rank | Node-only unknown count | Engine-aware unknown count | Recovered compute active ms | Remaining unknown duration sum ms |
| --- | ---: | ---: | ---: | ---: |
| 0 | 140 | 12 | 0.416479 | 4.676500 |
| 1 | 140 | 12 | 0.417531 | 4.611479 |
| 2 | 176 | 48 | 0.415673 | 4.743990 |
| 3 | 176 | 48 | 0.415001 | 4.756273 |

Measured orphan CUDA correlations:0 on every rank. All4 ranks have exactly4F/4B/1finalization for each of2 complete samples and finite optimizer norms. Remaining12/48 activities are NOT QUALIFIED:4 large FP16 fill kernels and8 replay copies per rank, plus36 untagged loss activities on each last-stage rank. Actual PyTorch NVTX encloses the fills in aten::zero_; copies are aten::to/copy_. Saved unknown ranges support the next explicit scope correction; their timings alone do not establish ownership.

## Commands and environment

GPU launcher /data/ycfeng/tmp/megatron-dense-model-nvtx-1112b-launch.py ran run_old_dense_controls.py --modes nvtx --native-replay-source /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_replay_1112a --initial-loss-scale128. Exact command vectors: old_dense_model_nvtx_1112b.json and its submission JSON. One H800/codesign,8CPU/96GiB, personal local RJobBackend; fixed company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4; Python3.9.18/Torch2.1.2+cu121/Nsight2024.4.2.

RJob exp-1112-215429-462576: creator i-fengyicheng and local NFS100.96.128.195:<worktree>:<worktree> verified; platform and replica Succeeded, container exit0/restart0. Earlier original node capture exp-1112-214608-486217 also Succeeded; its results are preserved independently.

CPU command:

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/test_training_scaling_ddp_overlap_finalize_base.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
```

Result33/33 PASS2.06s after interval indexing (earlier33/33 PASS2.08s). The first bounded whole-model analysis timed out55s because it scanned all ranges per launch. Thread-specific sorted range indexing and prefix maximum ends preserve the same containment rule; the same cloud traces now complete inside the bounded command. No GPU rerun was needed.

Read-only cloud analysis uses exact analyzer AST via /data/ycfeng/tmp/megatron-model-nvtx-1112b-remote-analysis.py and its node-only variant, with ssh shai-ycfeng, timeout60s and systemd-run --user --scope -p MemoryMax=30G timeout55s. Initial systemd-run stdin was not forwarded; capture stdin into a shell variable before passing one quoted Python -c argument. All cloud paths are confined to personal /mnt/ws-jfs/ycfeng. Large SQLite/nsys traces remain at /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_model_nvtx_1112b/.

Selected: old_dense_model_nvtx_1112b_result.json, old_dense_model_nvtx_1112b_unknown.jsonl and terminal status JSON. Inspected official downloaded sources: /data/ycfeng/tmp/megatron-torch212-engine.cpp and /data/ycfeng/tmp/megatron-torch212-input_buffer.cpp.

## Verification limits

Engine ownership PASS; complete-model coverage still NOT QUALIFIED because loss/zeroing/replay ownership remains open. A one-warmup/one-measured diagnostic is not formal5/10/3 acceptance. This does not establish native/fake full-state equality, total compute<=5%, simulated step<=10%, overlap accuracy or migrated model support.
