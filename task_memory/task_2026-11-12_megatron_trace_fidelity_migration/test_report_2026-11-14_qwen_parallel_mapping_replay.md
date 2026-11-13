# Qwen TP2 Mapping Replay Integration

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Company runtime11tests and8actual imported-module outputs pass; owner/container/source evidence consumed. |
| 2026-11-14 | Consumed the company CPU entry failure; retained11passing tests and corrected its import order. |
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

## Company-runtime result

Final result: **PASS** for this CPU integration step. Corrected job`exp-1114-015945-087016`, owner69582, ran onnode0381 from02:00:57 to02:01:10HKT on2026-11-14, with0GPU/8CPU/64GB/codesign. Company interpreter`/opt/conda/envs/megatron_env/bin/python`: Python3.9.18/Torch2.1.2/pytest8.4.1. The worker ran11tests, then imported the actual Megatron mapping/profiler/layers modules and checked both logical ranks.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| New mapping/autograd regressions | All11pass | 11passed in1.89s; pytest subprocess2.592006501s | PASS |
| Imported runtime primitives | 4primitives x2ranks reconstruct exactly | 8/8exact local sends and outputs; scatter input retained | PASS |
| Job/container/owner | Successful termination, no restart | Succeeded, container0/restart0, owner0 | PASS |
| Creator/image/mount | Personal identity, pinned company image, current local NFS | i-fengyicheng, original digest,100.96.128.195:/data/ycfeng:/data/ycfeng | PASS |
| Measurement isolation | CPU node differs fromDense0346 | node0381, required exclusion admitted | PASS |
| Source identity | All18files unchanged | 18/18unchanged; reader released | PASS |
| Local/cloud business identity | Same report bytes | SHA256`6b7b43bc3d5d23c9fc6b750c3b69823b3ad339094ef7ea649a4e0875159dd9d3` | PASS |

The imported-module test substitutes physical process-group accessors because no GPUs are allocated; it uses the actual mapping/profiler functions and existing CMD replay I/O context. This is CPU tensor execution, not a TE-kernel or NCCL result.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114f.py --dry-run
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114f.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-parallel-mapping-dense-1114f.py
```

Worker:`/data/ycfeng/tmp/megatron-parallel-mapping-image-preflight-1114f.py`.
Launcher log:`/data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114f.log`.
Local evidence:`qwen_parallel_mapping_preflight_submission_1114f.json`, `qwen_parallel_mapping_preflight_live_1114f.json`, `qwen_parallel_mapping_image_preflight_1114f.json`.
Cloud evidence:`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_parallel_mapping_image_preflight_1114f/{preflight.json,pytest.log}`.
Cloud pytest SHA256:`0df6a460ddb0382f72db66df9198d39aa7178a7480b4478bdda386bccf7d9567`.

## Preserved work and limits

Dense `exp-1113-233310-179776` remains Running with12/72commands completed, all completed return codes0. Owners65086,76600,87199remain active. Dense276source hashes and the five original native-capture CPU-qualified files remain unchanged; no new GPU job is submitted. The native resource waiter has no job name and the Dense analysis waiter has jobs=[] at this checkpoint.

Next: consume the existing native TP2 capture after Dense resource release, qualify actual operands including four-rank model-parallel scalars, and connect the adapter to complete fake step/state execution. No full TP2,5%/10% acceptance, migration, B/A or final skill completion is claimed.

## Experience draft check

The existing repository skill reference now records the verified CPU function-binding and input-view findings with this report as evidence. `skill-creator/scripts/quick_validate.py skills/megatron-capture-migration` and every local Markdown reference target pass. No global installation or final migration-skill completion is claimed.

## First company result and import-order correction

Job`exp-1114-015218-166448` is **FAIL** overall, with owner/containerexit1 and restart0. Worker01:56:25–01:56:36HKT on2026-11-14. Its11new tests **PASS in2.10s**; the separate real-module entry then failed on `ImportError: cannot import name 'trace_decorator' from partially initialized module 'megatron.profiler'`. The entry imported profiler first, reaching profiler->communication_hooks->core->layers->profiler before initialization finished. Existing successful model entries load core first. The adapter and new CPU entry now use that order; no package/environment or production Megatron code changed.

All15source hashes are unchanged and that reader is released after consuming owner1, platformFailed and containerexit1. Selected evidence: `qwen_parallel_mapping_failure_1114e.json`. Failure collector: `/data/ycfeng/tmp/rca-qwen-parallel-mapping-1114e`, all eight queriesPASS; the incident query returned no logs. The personal exact-replica read also returned no business log. The allowed exact-replica remote read supplied the original traceback in `/data/ycfeng/tmp/megatron-parallel-mapping-worker-remote-1114e.log`. Initiating manual stop actor/reason/time remainUNKNOWN; observed launcher cleanup01:56:57HKT followed the failure.

Corrected worker/launcher: `/data/ycfeng/tmp/megatron-parallel-mapping-image-preflight-1114f.py` and `/data/ycfeng/tmp/megatron-parallel-mapping-preflight-launch-1114f.py`. Python3.9grammar and personal SDKdry-runPASS. Local affected11tests pass in2.05s after the import-order edit; the corrected company result is reported above. Log:`/data/ycfeng/tmp/qwen-parallel-mapping-import-order-1114f.log`.
