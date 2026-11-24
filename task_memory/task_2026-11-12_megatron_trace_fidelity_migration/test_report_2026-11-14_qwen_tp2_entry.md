# Qwen TP2 Entry Group Selection

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded company scalar qualification, original GPU entry failure, source release and regression correction. |

Company CPU job `exp-1114-154947-410270` completed with Python3.9.18,24tests PASS in2.57s, platform/container/owner exit0 and19unchanged hashes. Cheap checks retained15,952qualified parallel collectives,128pipeline tensors and64optimizer payloads. Fixed scalar qualification uses both captured steps; it is not held-out acceptance. Evidence: `qwen_tp2_qualification_1114s.json` and `ended_owner_verification_1114s.json`.

The next one-H800 rank0 job `exp-1114-155059-432192`, owner96329, failed before model startup. The actual business traceback reaches `replay_qwen_expert_receives.py:77` (current: `replay_qwen_expert_receives.py:77-78`), then `inspect_qwen_expert_peer_values.py:27`: `ValueError: This first-dispatch peer diagnosis requires the expert-replicas TP1 case`. The entry called this TP1-specific helper unconditionally for TP2; setup also used its groups. The existing regression replaced the helper with a TP2-compatible mock and missed the actual restriction.

The correction confines native expert-group qualification to TP1 and uses the already constructed `logical_rank.exp_groups` for TP2. No additional group implementation, arithmetic fallback, copied output or relaxed equality is introduced. The regression uses the real helper and actual native-source AST rather than replacing it, checks logical TP/EP membership after setup, and preserves incomplete-communication refusal.

## Verification

Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-tp-embedding`; host interpreter `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python3.12.13.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_complete_replay.py -k training_entry_keeps
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_complete_replay.py tests/unit_tests/profiler/test_qwen_optimizer_replay.py tests/unit_tests/profiler/test_dense_reduction_replay.py
```

Expected: reproduce the actual TP1 rejection before correction; after correction, TP2 reaches setup, memberships match logical rank, both optimizer steps finish, and incomplete native communication still fails. Actual:2regressions FAIL before correction in2.34s;44checks PASS afterward in2.97s. Python3.9grammar PASS. Log `/data/ycfeng/tmp/megatron-qwen-tp2-entry-tests-1114u.log`. Initial `/usr/bin/python3` test invocation failed with `No module named pytest`; the existing prescribed host environment was then used without installing anything.

Independent personal API check confirms creator `i-fengyicheng`, current local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`, original pinned company image, node0346, actual H800 UUID, Failed/container exit1/restart0/finish07:51:22Z and ended owner96329. All288source/input hashes unchanged; its freeze is released. CPU19freeze was already independently released. All8RCAquery categories returned successfully. Raw evidence `/data/ycfeng/tmp/megatron-qwen-tp2-failure-rca-1114u`; selected evidence `qwen_tp2_entry_failure_rca_1114u.json` and `ended_owner_verification_1114u.json`. Later platform critical-task cleanup at07:51:24Z is distinct from the business failure; missing manual-stop actor/reason/time remain UNKNOWN.

## Remaining Verification

Run the corrected entry checks on the company CPU runtime, reuse the existing qualification with cheap identity/change checks, generate a command with a new output directory, commit and execute one-H800 rank0. Complete GPU F/B/state and communication consumption remain unverified. Other ranks, independent formal/default/overlap windows, migration, B/A and final delivery remain pending.
