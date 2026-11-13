# Qwen Native Reduction Operand Capture

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified optional reduced-tensor capture on CPU after all global four-member sum hypotheses failed. |
| 2026-11-13 | Consumed the native eight-H800 capture and verified all rank-step collective manifests, source hashes and terminal evidence. |
| 2026-11-13 | Recorded the observed post-DP gap, two failing capture regressions, verified fixes, real CPU collectives and prepared native/Dense formal commands. |

## Cause and change

The matched deterministic rank0step0 has55/55exact pre-DP gradients, while all55post-DP gradients and optimizer state differ. Both buffers use local scaling0.25 and fake post-DP equals its local scaled input. Capture of actual remote contributions is the next prerequisite. The existing native capture rejected the four-member dense DP group and omitted the expert-replica gradient group.

`DenseReductionCapture` now records the actual supplied native membership without a two-rank capture restriction. It still executes and returns the original collective. The existing native all-reduce hook includes `get_data_modulo_expert_parallel_group()` in its centralized gradient-group selection. `run_old_qwen_native_work.py --reduction-input-directory` selects that same native capture entry and verifies each completed collective manifest alongside the native work audit. These changes provide missing real operands for strict state verification; simulator/core timing formats are not involved. Four-member strict reconstruction still requires actual NCCL evidence.

## CPU regressions

Environment: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6, Torch2.1.0+cu121, TMPDIR `/data/ycfeng/tmp`.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_reduction_replay.py -k 'four_member or expert_dp'
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_reduction_replay.py
```

Beforefix:2FAIL,12deselected,1.60s. The real capture call rejects four members; the actual hook AST fails to select the expert-replica group. Afterfix:14PASS,1.69s, one existing TypedStoragewarning. The same tests also check local mismatch refusal, unchanged evidence, exact two-member SUM/MAX replay, remote corruption and full consumption.

## Actual CPU all-reduce execution

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 /data/ycfeng/tmp/megatron-native-reduction-cpu-1113w.py /data/ycfeng/tmp/megatron-native-reduction-cpu-evidence-1113w
```

Four real Gloo ranks each call the capture around `torch.distributed.all_reduce`; ranks0/1 also run a real two-member group. All6captures PASS: input payloads match the pre-collective operands, actual results match output identities, and original None returns are preserved. Four-member result[10,20], two-member[3,6]. Launcherexit0; no GPU. This verifies CPU capture execution and records, not NCCL floating-point reduction order or Qwen state equality.

## Native GPU command prerequisite

CPU dry-run command:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python tests/integration/megatron_fidelity/run_old_qwen_native_work.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_reduction_inputs_1113w --local-report /data/ycfeng/tmp/qwen-native-reduction-work-1113w.json --cases expert_replicas --warmup-steps 1 --measured-steps 1 --deterministic-backward --reduction-input-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_reduction_inputs_1113w/collectives --dry-run
```

PASS: one expert-replicas case,8ranks/8microbatches/two complete steps, matchedtrain/decay2, deterministicbackward, native capture entry, traceoff/overlapoff. Exact output retained at `/data/ycfeng/tmp/megatron-native-reduction-commands-1113w.json`. Actual company-image NCCL operands, group identities and complete state remain pending.

## Independent Dense formal preparation

The existing `run_old_dense_controls.py` command dry-run used `--native-replay-source /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_matched_inputs_1113a --initial-loss-scale 128 --warmup-steps 5 --measured-steps 10 --repetitions 3 --strict-reductions --ranks 0 1 2 3 --modes off on nvtx on_nvtx` and cloudoutput `old_dense_corrected_controls_1113x`. Commandcoverage PASS:48captures,24exports, complete3×4×4identities,15steps andstrictreduction/pipeline flags. Output `/data/ycfeng/tmp/megatron-dense-corrected-commands-1113x.json`. This is CPU preparation only. Cheap exact native input readiness/provenance and any source-dependent qualification still precede allocation; measurement GPUs must stay isolated under the eight-H800 total ceiling.

No compute or step-time errors have been measured for these candidates. Five-percent compute and ten-percent simulated-step acceptance remain pending, as do full Qwen state, migration, B/A and final skills.

## Actual native NCCL capture

Launcher command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-reduction-launch-1113w.py`. Consumer: `/data/ycfeng/tmp/megatron-consume-native-reduction-1113w.py`. Launcher session54302 consumed with exit0. Exact workload command, source hashes, image and personal API evidence are retained in `qwen_native_reduction_submission_1113w.json`; business outputs are in `qwen_native_reduction_work_1113w.json`.

Job `exp-1113-220245-701836` PASS: Succeeded, containerexit0/restart0, creator `i-fengyicheng`, node `gpu-h800-0320.host.platform.shaipower.com`, local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`, eight actual H800 identities. Runtime Python3.9.18/Torch2.1.2; immutable company image digest as recorded in the receipt. Container ran14:03:53Z–14:05:36Z on November13,2026. All18 frozen source/evidence hashes match; the reader has ended and its freeze is released.

Expected:8ranks ×2complete steps with8F/8B/onefinalization/oneoptimizer, successful native updates and nonempty reduction manifests. Actual:all16rank-steps meet those conditions; each contains4collectives,64records total. DenseDP4, expert-replicaDP2 and optimizer model-parallel scalar group contents still need payload/peer validation before replay. Native payloads retain original input tensors and metadata; reduced outputs are identities, not copied tensors.

Cloud operands: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_reduction_inputs_1113w/collectives/expert_replicas`. CPU qualification and exact local-plus-peer reconstruction remain pending. This capture is work/state evidence only; it does not qualify fake state or formal compute/step timing.

## Reduced-output diagnostic capture prerequisite

The completed CPU qualification excludes all15 whole-buffer binary addition trees for all four nativeDP4 reductions. Native input payloads alone cannot locate elementwise differences or chunk boundaries, so `DenseReductionCapture(..., output_directory=...)` optionally retains the actual post-collective tensor in a separate new file. The native hook and Qwen runner accept `--reduction-output-directory` through the existing capture path. The runner also records installed Torch/CUDA/NCCL versions and a fixed list of relevant NCCL environment values, without changing those values. This improves state-diagnosis evidence; strict replay still uses only original local/peer operands and output identities.

Two output-capture regressions initially **FAIL** with the absent constructor argument. After the change, the existing complete test file **PASS16**,1.76s:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_reduction_replay.py
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 /data/ycfeng/tmp/megatron-native-reduction-outputs-cpu-1113z.py /data/ycfeng/tmp/megatron-native-reduction-outputs-cpu-evidence-1113z
```

Environment Python3.10.6/Torch2.1.0+cu121, zero GPUs. All six real Gloo captures **PASS** across four-member and two-member groups: original inputs, actual output tensors, metadata/output sizes, output identities and original `None` returns agree. Launcherexit0; existing TypedStorage warnings only.

Native command dry-run and Python3.9 AST checks **PASS** for the three changed capture scripts. The prepared command is the existing expert-replicas two-step capture with both reduction directories and deterministic backward,8ranks/8microbatches/traceoff/overlapoff. Exact command report `/data/ycfeng/tmp/megatron-native-reduction-outputs-commands-1113z.json`. An initial CPU command accidentally omitted `--dry-run`, then failed at the absent local cloud mount with PermissionError before training or submission; correcting that invocation passed. No code behavior was changed to hide the error.

Actual company-runtime NCCL output capture, unchanged-work comparison with1113w and chunk arithmetic remain pending.
