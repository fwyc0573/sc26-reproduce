# Distributed Global Gradient Norm Correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded original and corrected two-H800 production clipping results. |

The production `clip_grad_norm_fp32` omitted its model-parallel SUM reduction. The native two-rank probe used local gradients `[3,4]` and `[0,12]`; Torch's complete-vector reference is 13. Restoring the actual collective corrects both the returned norm and clipped gradients. No empirical coefficient is used.

| Rank | Reference norm | Original norm | Original absolute / relative error | Corrected norm | Corrected absolute / relative error | Clipped-gradient comparison |
| --- | ---: | ---: | --- | ---: | --- | --- |
| 0 | 13 | 5 | 8 / 61.5385% | 13 | 0 / 0% | PASS |
| 1 | 13 | 12 | 1 / 7.6923% | 13 | 0 / 0% | PASS |

Reference clipped vectors: rank0 `[0.23076921701431274,0.307692289352417]`, rank1 `[0,0.923076868057251]`. Corrected outputs match exactly in this case. The original observe-only probe intentionally reports numerical FAIL without failing the platform job.

Exact corrected worker command:

```bash
/opt/conda/envs/megatron_env/bin/python -u -m torch.distributed.run --standalone --nproc-per-node 2 /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/tests/integration/megatron_fidelity/probe_global_grad_norm.py --gradients '[[3,4],[0,12]]' --clip-grad 1 --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/global_norm_corrected_1112a
```

Original command adds `--observe-only` and uses `global_norm_original_1112a`. Both use the existing company image digest in the submission records, Python3.9.18 / Torch2.1.2, and two H800/codesign GPUs. Corrected RJob `exp-1112-213218-624360`: creator `i-fengyicheng`, local worktree NFS source, platform/replica Succeeded, container exit0/restart0 verified in `global_norm_corrected_1112a_status.json`. Original RJob: `exp-1112-212345-058213`.

Selected numerical evidence: `global_norm_original_1112a_result.json`, `global_norm_corrected_1112a_result.json`. Durable output directories are `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/global_norm_{original,corrected}_1112a/`. Local launcher: `/data/ycfeng/tmp/megatron-global-norm-corrected-1112a-launch.py`; inspection: `/data/ycfeng/tmp/megatron-inspect-global-norm-corrected.py` through `/data/ycfeng/tmp/megatron-personal-run.sh`.

Additional production backward integration regression:

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
```

29/29 PASS in 2.18s. These checks cover native/fake standard/custom backward with NVTX off/on. Full-model GPU attribution is still pending; this report does not qualify it. This is a numerical correctness probe, not the formal 5/10/3 timing acceptance, and it does not supply remote collective values to single-GPU fake execution.
