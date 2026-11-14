# Fake TP Batch Stage Fields

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Reproduced native/fake field mismatch and restored native stage fields without changing equality checks. |

Actual rank1 diagnostic1114aw completed two corrected optimizer steps, but its raw state comparison failed only `batches`. Native first-stage non-source TP ranks return null labels/loss_mask; last-stage non-source TP ranks return null tokens/position_ids. The fake loader returned all dataset fields on every logical TP rank. All sixteen rank1 token/mask/position identities that native actually exposes were equal, and all other12 state checks passed. The real loader code, not a comparison normalization, owns this discrepancy.

The fake loader now keeps the dataset-backed active fields and applies the native non-source TP stage selection before returning the batch. Native TP0 and single-pipeline-stage values are unchanged. This fixes state/work identity qualification. It does not establish a timing improvement: the current loader still obtains dataset-backed tensors, and ordinary launch gaps remain measured.

Exact commands:

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_tp_batch.py
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_tp_batch.py tests/unit_tests/profiler/test_qwen_complete_replay.py tests/unit_tests/profiler/test_tensor_parallel_grad_norm.py
```

CPU Python3.12.13/Torch2.11.0. Before1114az:6FAIL/12PASS2.63s; failures exclusively logicalTP1first/laststage inactive fields. After1114bb:34PASS3.78s, including actual native/fake batch functions, allocator-zero/NaN mask safety, complete replay entry and actual optimizer selection. Python3.9 grammar and diff checks PASS. Original/after logs remain `/data/ycfeng/tmp/megatron-tp-batch-before-1114az.log` and `/data/ycfeng/tmp/megatron-tp-batch-after-1114bb.log`.

Dense native reader1114av ended Succeeded and its275 unchanged hashes were independently released before this core edit. Company CPU batch/import qualification and actual odd ranks1/3/5/7 remain pending. Do not rerun already exact even ranks0/2/4/6; the change is conditional on nonzero logical TP rank. Complete state/formal timing/migration remain unqualified.

Company CPU1114bb `exp-1114-170048-809762` completedSucceeded/owner51780exit0/containerexit0/restart0. All18actualbatch-stage checksPASS2.05s; fresh actual fake batch module imports from the current worktree. The immutable parallel/native publications were checked cheaply and reused; four odd-rank commands1/3/5/7 are prepared for the same two native steps. Python3.9.18; exact commands/runtime/import path in `qwen_tp2_remaining_preflight_1114bb.json`. Independent creator/image/localNFS/source verification releases38hashes (`ended_owner_verification_1114bb.json`). Actual4H800odd-rankstate1114bc remains the next gate.
