# Qwen backward observation preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified startup-error preservation and corrected the single-rank launcher environment. |

The previous exp-1113-203844-933366 failed before model startup because the direct torchrun launcher omitted CUDA_DEVICE_MAX_CONNECTIONS=1. Its receipt and RCA remain unchanged. No gradient result exists for that run.

The observation finally block now records an absent boundary as unqualified and preserves the original replay exception. It also preserves a strict local-send refusal if writing its earlier gradient evidence fails. Missing observation after a successful replay still fails. Completed observations remain separate from complete-model work qualification.

Commands:

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/performance/test_qwen_backward_observation.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-backward-observation-launch-1113o.py --dry-run
```

CPU Python3.10.6/Torch2.1.0+cu121/pytest8.3.5: 5 passed in 1.77s, no failures. Cases verify original startup-error identity, unqualified absence, missing-boundary failure after success, completed earlier evidence under strict refusal, and preservation under injected write failure. The tests invoke the actual observation entrypoint with mocked replay/native loading; they do not execute the GPU model.

Actual StepMind imports and launcher dry-run: PASS. Exact shape1H800/8CPU/32GB, company image, current local NFS mount, one torchrun process,7 source/input hashes and a new1113o output path. ResourceConfig.envs supplies CUDA_DEVICE_MAX_CONNECTIONS=1. Python3.9 grammar and git diff checks passed.

Next business command and prediction are preserved in qwen_backward_observation_preflight_1113o.json. If layer5 score/expert/backward receives match while its input gradient differs, local accumulation is implicated; earlier differences identify a different backward source. Equality and production computation remain unchanged. GPU effect is pending.
