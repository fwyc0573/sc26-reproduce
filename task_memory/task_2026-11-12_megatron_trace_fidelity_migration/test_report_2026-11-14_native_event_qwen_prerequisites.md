# Native Event and Qwen Input-Window Prerequisites

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded completed business, independent terminal/hash checks, and preparation limits. |

Dense native event `exp-1114-230013-718212` completed six commands: on/on_nvtx x three repetitions, five warmup and ten measured steps, four ranks. All240 measured rank-steps and360 norms (including warmup) independently qualify; every sample has4forward/4backward/oneoptimizer, and all norms exactly equal `dense_native_mp_cmd_1114bm.json`. Expected and actual modes are global parent CMD/event suboperations. PASS for observation completeness; formal accuracy remains unverified. Python3.9.18/Torch2.1.2, four NVIDIA H800 on node0399, pinned company manifest `b7072775...e101e4`. Actual commands reside in `dense_native_event_1114eq.json`; independent results in `dense_native_event_qualification_1114ex.json`.

The recorded optimizer parent group medians are86.845–87.13ms on and89.66–89.975ms on_nvtx. Two scalar event span sums have group medians0.06–0.475ms on and0.335–1.54ms on_nvtx. Earlier global wall scalar observations have23.925–24.340ms group medians. These are observations from separate matched captures, not a correction factor or proof of GPU-active time. Existing same-capture event Nsight still requires export and analysis. Native mode step medians are308.369628ms on versus503.360102ms on_nvtx; Nsight perturbation prevents using this as unperturbed step acceptance.

Qwen CPU `exp-1114-231551-483460` passes six actual native argument parses and four invalid-plan refusals under company Python3.9.18. Each case/repetition has15iterations, trace-start6,16heads and the accepted TP/PP/EP topology. Helper import resolves to the exact native compiled Python3.9 binary. Preparation only: no GPU work or formal timing pass. Exact command and prepared native argv: `qwen_native_windows_cpu_1114ew.json`. New script: `tests/integration/megatron_fidelity/run_qwen_native_work_repetitions.py`; it reuses `run_old_qwen_native_work.py` and isolates capture/collectives/reduced/parallel directories. Deterministic backward qualifies native input/state observation and must not be represented as default-algorithm timing acceptance.

Independent verification command:

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-native-results-terminal-1114ex.py
```

Local personal Python3.10.6; expected Succeeded/containerexit0/restart0/creatori-fengyicheng/exactimage/localNFS/unchangedinputs; actual PASS for both jobs,354+352hashes unchanged. Sessions16839/91983/31387 all exit0. Receipt `ended_owner_verification_1114ex.json` records UID, node, image, mounts and container finish time; both input freezes released only after this independent check.

Existing `old_qwen_native_off_controls_1113e.json` and `old_qwen_native_nvtx_controls_1113f.json` each have six successful case/repetition commands, all8ranks with15steps. They use the retained replay-timing native source. Native source/workload matching remains required before their reuse as current references; there is no reason to repeat these completed allocations now. Plan's32 refers to experts, not attention heads; actual16heads are now explicit. Earlier native aborts remain evidence.

Raw suboperation inspection initially raised TypeError because the records are serialized strings; decoding through the existing trace parser passed the full qualification. No production behavior changed. Original invalidCPU443freeze includes the global scalar analyzer; do not edit it during event analysis. The task is still in P3/P4; Qwen formal, default/overlap accuracy, migration, B full fake, A and final skill/archive remain unfinished.
