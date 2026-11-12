# Complete-Step Trace Slices

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Verified capture wrapper boundaries retain complete communication metadata and separate consecutive steps. |

## Cause and change

The prior actual Dense profiler has15/15/19/19 records, including an ep_allreduce per rank emitted by CMD.no_trace_update rather than CMD.__exit__. The exit-hook command list is insufficient for the formal repeated-window conversion. The capture wrapper now remembers the actual trace-list index at its first forward, copies that rank's complete slice after zero_grad, and writes each nonempty slice in the existing text format after training. Existing exit-hook data remains timing evidence. No additional synchronization enters measured scopes.

## Verification

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/performance/test_active_compute_trace.py tests/unit_tests/profiler/test_cmd_trace_controls.py
```

Python3.12.13, Torch2.11.0+cu130, pytest8.3.5. Before the correction, both off/on two-step call-site checks FAIL with missing trace_records. After correction:35/35 PASS in3.62s. Expectations verified: one sample across multiple forwards, inclusion of metadata emitted without a CMD exit, exclusion of previous/future step records, immutable first-step slice, and unchanged four boundary synchronizations across two samples. The actual wrapper functions are compiled from the production script for this CPU check; GPU capture/window precision and native-state equivalence are not claimed.

Native state job exp-1112-224742-549175 remains Starting/Unschedulable for4GPUs. The personal Python API verifies creator i-fengyicheng and source100.96.128.195:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade. Launcher62712 is alive. This capture uses unchanged different scripts; no duplicate submission or worker success is claimed. Exact status:old_dense_state_1112a_status.json.
