# Qwen TP2 Mapping Replay Integration

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Verified the fake TP/EP call-site adapter on CPU and prepared the company-runtime prerequisite. |

## Scope and acceptance

P4 requires complete fake TP2 forward/backward and state equality before timing acceptance. The existing `ParallelCollectiveReplay` reconstructed qualified sends but was not connected to fake model call sites. This step adds `replay_parallel_mappings` in `tests/integration/megatron_fidelity/qwen_parallel_replay.py`. It wraps the existing profiler reductions and mappings, including the function references imported by `layers.py`. The existing TE bridge selects these mappings during model construction, so the context must cover model construction and execution.

The original fake communication functions still execute. Native peer loading and reconstruction use the caller-supplied replay I/O range. All-reduce retains its native in-place behavior; gather/scatter/exchange return separately reconstructed results. Coarse CMD ops, timing semantics and the trace schema are unchanged. This is a diagnostic adapter, not a replacement communication backend.

Passing this step requires exact current sends, independent output reconstruction, actual mapping forward/backward agreement, output-projection and TE call-site coverage, unchanged source inputs, and refusal of altered local sends. It does not establish full-model GPU state, MP4 scalar arithmetic, default algorithms or formal timing.

## Local execution

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`.
Interpreter: `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, Python3.10.6, Torch2.1.0+cu121; tensors are on CPU.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_qwen_parallel_mapping_replay.py tests/unit_tests/profiler/test_qwen_parallel_replay.py tests/unit_tests/profiler/test_scaling_column_parallel_linear.py tests/unit_tests/transformer/test_te_sequence_parallel_interception.py -q --tb=short
```

Result: **PASS, 57 tests in 5.23s**, including11new adapter checks. Log: `/data/ycfeng/tmp/qwen-parallel-mapping-cpu-1114f.log`. The new tests execute production mapping/autograd method bodies with CPU dependency fixtures; they do not run native NCCL or TE kernels. Existing Gloo replay tests are included in the57checks.

The first run produced5PASS/6FAIL. Four failures demonstrated that the new adapter wrote reconstructed reduce-scatter values into an input view, mutating caller gradients. Returning the reconstructed tensor resolved this, and the regression now asserts the supplied gradient remains unchanged. Two failures came from a missing production split function in the CPU fixture; its function and type binding were supplied. The intermediate fixture run failed on the missing `List` annotation before workload execution. Neither failure changed production Megatron behavior.

Python3.9 grammar checks pass for the adapter, new tests and both prepared launch scripts. `git diff --check` passes. No simulator prediction is made in this step, so simulated/actual timing errors are not applicable.

## Company-runtime prerequisite

Prepared worker: `/data/ycfeng/tmp/megatron-parallel-mapping-image-preflight-1114e.py`.
Launcher: `/data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114e.py`.
Dry-run: `/data/ycfeng/tmp/megatron-parallel-mapping-preflight-dry-run-1114e.json`.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114e.py --dry-run
```

SDK dry-run: **PASS**,0GPU/8CPU/64GB/codesign, pinned company image and local parent NFS; Dense node0346 is excluded. The worker runs the11new checks, then imports the actual Megatron modules and reconstructs all four primitives for each of the two logical ranks on CPU. Physical group accessors are replaced because this prerequisite allocates no GPUs; the actual mapping/profiler functions remain in use. Submitted through the local personal Python backend as `exp-1114-015218-166448`, owner47070, source1176a9d,15frozenfiles. At the latest personal API query it isStarting onnode0381, different fromDense0346. Creator, pinned image, local NFS and all15hashes match. Business, owner/container terminal state and source release are pending. Receipt: `qwen_parallel_mapping_preflight_submission_1114e.json`; selected live evidence: `qwen_parallel_mapping_preflight_live_1114e.json`; launcher log: `/data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114e.log`.

## Preserved work and limits

Dense `exp-1113-233310-179776` remains Running with11/72commands completed, all completed return codes0. Owners65086,76600,87199remain active. Dense276source hashes and the five original native-capture CPU-qualified files remain unchanged; no new GPU job is submitted. The native resource waiter has no job name and the Dense analysis waiter has jobs=[] at this checkpoint.

Next: consume this company CPU prerequisite; then consume the existing native TP2 capture after Dense resource release, qualify actual operands including four-rank model-parallel scalars, and connect the adapter to complete fake step/state execution. No full TP2,5%/10% acceptance, migration, B/A or final skill completion is claimed.

## Experience draft check

The existing repository skill reference now records the verified CPU function-binding and input-view findings with this report as evidence. `skill-creator/scripts/quick_validate.py skills/megatron-capture-migration` and every local Markdown reference target pass. No global installation or final migration-skill completion is claimed.
