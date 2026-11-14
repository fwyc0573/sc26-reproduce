# Dense Analytical Placement and Profile Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded independent CPU red/green profile checks, configured placement regressions and thirty-step CPU submission readiness. |

The configured old Dense TP1/PP2/DP2 workload puts all four ranks on one H800 node. The analytical selector tested TP/EP labels after normalizing the collective name; same-node collectives therefore selected `mixed_comm`. The two-member table also extrapolated beyond its retained6.509GB point rather than using the independently measured actual payloads. These are separate findings: correcting placement alone leaves the old two-member allreduce costs unchanged because the original intra/mixed two-member tables contain the same points.

The implementation uses the existing `_get_machine_distribution` and `GPUS_PER_MACHINE` configuration, inserts the three independently measured points only into the existing intra-node two-member ring table, and clears its cache after configured placement changes. Other table entries and cross-node table data remain retained. Evidence is `dense_allreduce_1114ae.json`: Python3.9.18/Torch2.1.2/NCCL2.18.6, two H800s, three repetitions with five warmup and ten measured samples each. This task uses no arbitrary scale or corrected compute values.

Commands executed from the port worktree, using Python3.12.13/Torch2.11.0+cu130 (no conda activation/GPU):

```bash
PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python \
 tests/integration/megatron_fidelity/validate_dense_allreduce_profile.py \
 --measurements task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_allreduce_1114ae.json \
 --local-size 4 --relative-tolerance 0.05 \
 --report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_allreduce_profile_cpu_1115ip.json

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/megatron-sim-engine \
 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m unittest discover \
 -s megatron-sim-engine/tests/unit -p test_nccl_comm_placement.py

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD/megatron-sim-engine \
 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest \
 megatron-sim-engine/tests/unit/test_nccl_comm_reduce_scatter.py \
 megatron-sim-engine/tests/unit/test_comm_module.py -q -p no:cacheprovider
```

| Payload bytes | Actual ms | Before ms | Before relative error | After ms | After absolute error ms | After relative error | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6881411072 | 42.245935440 | 65.47 | 54.973489% | 42.25 | 0.004064560 | 0.009621% | PASS |
| 6864650240 | 42.053262711 | 65.31 | 55.303051% | 42.05 | 0.003262711 | 0.007759% | PASS |
| 420478976 | 2.698144078 | 3.78 | 40.096299% | 2.70 | 0.001855922 | 0.068785% | PASS |

The validator independently recomputes each published median from both ranks' original samples. Green errors reflect the backend's existing0.01ms output precision. RedIO exits1 with all three >5%; greenIP exits0. Placement red fails three same-node cases; green has3passing tests, including a configured local-size cache transition. Existing reduce-scatter/communication suite has4passing tests. `git diff --check` passes; 2025unique live Dense/CPU source hashes are unchanged.

The first validator attempt1115in fails during JSON publication because an analytical NumPy result produces a NumPy boolean; its partial report is preserved. Casting the observed prediction to a Python float repairs the validator, then redIO reproduces the expected numerical failures before the core correction. No backend error is hidden.

Thirty retained old Dense step simulations are prepared through `/data/ycfeng/tmp/megatron-dense-profile-simulation-{launch,worker}-1115iq.py`. Personal SDK dry-run owner93772 exits0 with0GPU/8CPU/32000Mi/one replica; both entry imports, AST and exact worker `bash -n` pass. Submission and actual E2E values are still pending here. Large new output stays at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_profile_simulation_1115iq/`.

These checks validate three same-node two-member profile points and table placement, not actual target Torch/NCCL communication timing, unmeasured interpolation, larger topologies, compute fidelity, overlap, or B-stage completion. The retained default worst-step15.589188% and original forward7.121256% failures remain evidence. A30step E2E result is required before claiming this default-step correction passed.
