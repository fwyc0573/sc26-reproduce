# Qwen Native Reduction Operand Capture

## Modification History

| Date | Change |
| --- | --- |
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
