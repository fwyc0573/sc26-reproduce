# Native Dense CMD Measurement Prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Qualified native CMD-on capture on CPU before the four-H800 measurement. |

The existing real-distributed controls now retain the existing CMD event spans and sub-operations. `--modes on` selects CMD timing without Nsight. Defaults remain the existing off/NVTX controls. This enables a matched coarse forward/backward/optimizer comparison; an elapsed native span that includes communication must not be reported as pure compute.

Commands:

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_native_compute_scopes.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-native-cmd-cpu-launch-1114au.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-ended-owner-check-1114ay.py
```

Local result: 35 checks PASS in 2.06s, three prepared repetitions each use 5 warmup and 10 measured steps, Python 3.9 grammar PASS. Company CPU job `exp-1114-164342-392117`, owner 52613 exit0, Succeeded/container exit0/restart0. Worker Python 3.9.18, Torch 2.1.2; the compiled dataset helper and actual capture module import passed. `dense_native_cmd_cpu_1114au.json` retains the exact prepared commands. Independent personal API verification confirms creator, pinned company image, local NFS and 41 unchanged source hashes; the reader has ended.

Expected GPU outputs: three complete repetitions, four ranks each, 15 successful finite-update steps each, measured sample CMD counts 4 forward/4 backward/1 optimizer. All rank/sample elapsed values must be retained. Native compute acceptance, observer perturbation and step comparison remain pending.
