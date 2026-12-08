# Ticket 10: identifying the host hook that enters gradient synchronization

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Exercised two possible arrival orders for the actual 55 names in expert bucket 0, using the pinned DDP readiness code and CPU transport. |

The observer correctly distinguished the FC2 parameter whose gradient needs EP 321 from the parameter that actually called `start_grad_sync` in each CPU fixture. The first batch entered synchronization from `finish_grad_sync` outside any parameter registration. No GPU, actual Qwen hook order, or device completion was measured. This is the host attribution part of the proposed physical observation only; it does not change existing traces, the simulator or Ticket 10's acceptance criteria.

Inputs: `qwen_ep_bucket_20261208_rank0_step5.json` (`c79d4c719e5ebdd168a3cff58f692d776a3be7b46b485a7de70c4e382f2936e1`), rank 0/step 5/microbatch 7, expert DP group `[0,2]`, expert bucket 0. Its selected EP operand pair independently matches ordinal 321. The executed `megatron/core/distributed/param_and_grad_buffer.py` had the historical native SHA `ac2b7c8a3ae6bfc307886ca0d84f72b06e47874aa0c9170c8a11662912c48ff3`. The synthetic scalar parameters preserve membership by name only; one registration per parameter is a fixture input, not a claim about hook counts on hardware.

| Fixture order | Expected entry to `start_grad_sync` | Observed | CPU transport calls (during hooks / total) |
| --- | --- | --- | ---: |
| First batch, learn counts | Outside any registration, when the fixture calls `finish_grad_sync` | PASS: no active parameter, `first_batch=true` | 0 / 1 |
| Necessary FC2 parameter first | Last of the other 54 | PASS: `decoder.layers.4.mlp.experts.linear_fc1.weight9` | 1 / 1 |
| Same FC2 parameter last | Necessary FC2 parameter | PASS: `decoder.layers.4.mlp.experts.linear_fc2.weight15` | 1 / 1 |

All 165 registration records had the expected identity and count transition (0 to 1); each of the three native finish calls waited once on the CPU transport stand-in. Complete observations: `qwen_ep_bucket_20261208_ready_hook_cpu.json`. No distributed timing prediction, matched native observation or numeric error applies.

Actual local command (`O=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-overlap-clock`, `T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0`). Host target venv CPython 3.12.13, Torch 2.11.0+cu130, no visible GPU. Use a fresh `--output` on reproduction.

```sh
cd "$O"
env TMPDIR="$S" XDG_CACHE_HOME="$S/cache" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$O/tests/integration/megatron_fidelity" OPENBLAS_NUM_THREADS=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/probe_qwen_bucket_ready_hook.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --output "$S/qwen-ready.json"
```

The first fixture reached the real target's `torch.distributed.get_rank()` with no process group; it exited 1 before producing output. The fix was to supply the selected CPU rank 0 in the transport fixture, as in the existing bucket probe. The next execution exited 0 and all three expected branches were read back. The executor diagnosed the local fixture directly. Still needed before hardware: connect the selected scope to the native execution, identify actual consumer/communication stream edges and FC2 wgrad, verify device observation and output limits on CPU as far as possible, and obtain a separate eight-GPU budget. No generic bucket ordering rule follows from these observations.
