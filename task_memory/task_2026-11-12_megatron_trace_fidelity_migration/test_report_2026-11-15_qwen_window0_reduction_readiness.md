# Qwen Window0 Reduction Readiness

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded all480 exact payloads,448 held-out comparisons and independent terminal/source release. |

## Scope and acceptance

P3/P4 on `trace-fidelity-native-mp-analysis`, HEAD `c5a33eb`. Publish input readiness for one immutable expert-replicas window only after every reduction reconstructs strictly from its own local input and recorded peers. Preserve the failed historical ring and reuse the passed960 pipeline tensors/5760 expert boundaries. Current fake work/state and formal5%/10% timing remain separate gates.

## Commands and environment

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-window-ready-launch-1115c.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-window0-terminal-1115i.py
```

The already-running launch was consumed as session21287exit0; this continuation consumed independent terminal session50570exit0. Worker commands recorded in `qwen_window_ready_1115c.json` run `inspect_qwen_fixed_ring_channels.py` at rank4/step0/ordinal0 and then `qualify_qwen_reduction_replay.py` against all15steps. Exact argv and selected cloud paths are in that business report and `qwen_window_ready_submission_1115c.json`.

Local personal launcher Python3.10.6/StepMind Python RJobBackend, `i-fengyicheng`, codesign,0GPU/8CPU/64GB. Worker Python3.9.18/Torch2.1.2. Pinned image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Expected and actual NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`.

## Observed results

| Check | Passing condition | Actual | Result |
| --- | --- | --- | --- |
| Full-buffer group4 hypothesis | All16channels admit one common cycle under unchanged chunk parameters | Unique[0,1,2,3]; zero unmatched elements | PASS |
| Reduction coverage |8ranks ×15steps ×4collectives; no missing/duplicate comparisons |120rank-steps/480payloads | PASS |
| Strict reconstruction | Every current local input and reconstructed output equal native exactly |480/480 local-input/output pairs exact | PASS |
| Held-out steps | Onlystep0 used to derive cycle;steps1–14 verified without reselection |448/448 payloads exact | PASS |
| Readiness applicability | Same native work identity;960pipeline/5760expert evidence retained | Matched immutable workSHA and report hashes | PASS |
| Independent terminal/source | Succeeded/containerexit0/restart0/exactimage/creator/localNFS,12source hashes unchanged | All matched; owner21287exit0, freeze released | PASS |

RJob `exp-1115-000512-831283` ran on node0587 and completed at `2026-11-14T16:25:07Z` (November15,2026 HKT). `ended_owner_verification_1115i.json` records independent verification at16:26:09Z. Native work SHA256 is `cfa25049e497ef9f8cbcf2634b442fa63ad83c738f7de88223403fe9c8dfe055`. Full reduction report `qwen_window0_reductions_ready_1115i.json` SHA256 `66103021ea0c3dfc8b70223ee16acbe5909de60362cb6a1149f1fb52b0942c7a`; qualified ring SHA256 `26043ea9f4d37a778995a1461de4569ec1b18113c3f984f88186e36c8a07630a`.

BothDP4groups usecycle[0,1,2,3], retaining SIMPLE/16channels/524288chunk-elements/1024minimum. Cloud originals are under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_window_ready_1115c/`; native tensors remain under `qwen_native_formal_inputs_1114ew/expert_replicas/repetition0/` in the same personal task root. Only selected small reports are retained locally.

## Limits and next gate

The rejected historical[0,1,3,2] cycle and6,355,476 mismatches remain recorded. This PASS establishes source-compatible arithmetic for these operands, not the physical NCCL algorithm or transferability to another window. Other-window CPU55775 explicitly tests this fixed hypothesis on each complete window. No production replay/schema/tolerance changes, output copies, per-step cycle selection or timing scaling were made.

Prepared full fake1115e must still check current initialization and all15 work/state steps after native8GPU actual release. Native input capture uses deterministic backward and is not the unperturbed/default timing reference. Dense forward7.121256% and default simulator15.589188% remain FAIL. Formal/default/overlap, target port, B/A and final skills remain incomplete. No new storage deletion is claimed.
