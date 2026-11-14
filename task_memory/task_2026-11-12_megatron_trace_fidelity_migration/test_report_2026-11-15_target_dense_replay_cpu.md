# Target Dense Native Initializer and Pipeline Replay CPU Prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Removed superseded successful GE/FT CPU fixtures after full native input qualification; original failures and reports retained. |
| 2026-11-15 | Qualified original checkpoint/native restore APIs, target F/B receive-object preservation and invalid-boundary refusal. |

`target_dense_replay.py` restores model, optimizer and scheduler with native APIs and fills the existing target pipeline receive tensor in place. The schedule retains that same object for backward; swapping a wrapped forward argument would leave the surrounding queue with a different leaf. RNG restoration is separate and must occur immediately before step zero, after setup/dataloader work. Existing old-version replay does not cover the target's checkpoint/native ChainedOptimizer interfaces and forward return structure.

Environment: target `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`; `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13/Torch2.11.0+cu130. Wrapper `/data/ycfeng/tmp/megatron-target-dense-replay-runtime-1115gc.sh` sets the qualified native library paths, target PYTHONPATH, worker-independent local TMPDIR and disables bytecode writes. Persistent probe: `tests/integration/megatron_fidelity/probe_target_dense_replay.py`.

Exact executions:

```bash
bash /data/ycfeng/tmp/megatron-target-dense-replay-runtime-1115gc.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/megatron-target-dense-replay-cpu-1115gc --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_replay_cpu_1115gc.json
bash /data/ycfeng/tmp/megatron-target-dense-replay-runtime-1115gc.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/megatron-target-dense-replay-cpu-1115gd --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_replay_cpu_1115gd.json
bash /data/ycfeng/tmp/megatron-target-dense-replay-runtime-1115gc.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/megatron-target-dense-replay-cpu-1115ge --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_replay_cpu_1115ge.json
```

First owner97741exit1 is retained: the probe passed `[output]` after native forward already returned `list[Tensor]`, causing backward to see `list[list[Tensor]]` and raise `AttributeError: 'list' object has no attribute 'requires_grad'`. Only the probe's extra wrapping changed. Exact original source remains `/data/ycfeng/tmp/megatron-target-dense-replay-red-source-1115gc.py`; its SHA equals the original red report. The replay implementation did not change between these runs.

Corrected owner27398exit0 passes both pipeline stages. Final owner64421exit0 includes the planned invalid-receive checks. Passing conditions and observations:

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Native initial model/optimizer/scheduler/RNG restore | Original saved values restored after deliberate perturbation; native ChainedOptimizer and FP32 APIs used | Both stages exact | PASS |
| Actual target forward/backward | Two steps × four microbatches × two stages | 16 F/B pairs complete | PASS |
| Receive buffer identity | In-place values, original data pointer retained | 16 receives retained | PASS |
| Last-stage input gradient | Actual native backward reaches original leaf, expected weight/4 and returned gradient equal | Eight last-stage gradients exact | PASS |
| Invalid inputs | Missing/wrong-dtype/unexpected-terminal receive and wrong-rank checkpoint refused | Five expected refusals | PASS |
| Native restoration | Patched step/forward/backward return to original functions | Both stages exact | PASS |

The CPU probe uses actual target schedule and native ChainedOptimizer/FP32 checkpoint APIs. Native FP32 CUDA scale allocation and CUDA RNG are CPU fixtures; inner arithmetic updates use Torch Adam. It does not qualify the actual target FP16/FusedAdam restore, CUDA RNG, CUDA arithmetic, distributed reductions, complete target fake/state or timing. Pipeline replay copies remain diagnostic work; formal timing must use existing replay exclusion. Complete native inputs and collective replay remain prerequisites before GPU fake execution.

Final source hashes and every result/refusal are in `target_dense_replay_cpu_1115ge.json`. Earlier green tiny temporary tensors were superseded and removed under existing cleanup authorization; red evidence and final green report remain; superseded GE operands were removed in cleanup1115jn after full native input qualification. No live source was edited: all2185 unique Dense/native frozen source identities matched before and after cleanup.

Cleanup1115jn retains this report and original failed CPU fixtures. Superseded successful GE/FT generated tensors and manifests were removed after complete actual native qualification. Exact paths, sizes and retained report hashes are in successful_cpu_fixture_cleanup_1115jn.json.
