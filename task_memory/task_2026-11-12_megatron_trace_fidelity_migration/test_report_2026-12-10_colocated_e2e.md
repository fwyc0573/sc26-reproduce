# Ticket 10: independent eight-rank native/replay comparison

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Seal all commands, verify on original measurements, and submit one independent eight-H800 job. |

**Current evidence.** One personal RJob, `exp-1210-183237-642556` / `dcd0b29f-c9d3-42a4-bee5-e2204d93ff38`. At 2026-12-10T18:33:21+08:00 the admitted phase was `Pending`. Creation, an allocated board, elapsed wall time or the earlier historical control do not count as a fresh E2E result. Fresh results require the completed 17 commands, independently verified terminal and originals, then host simulation. Formal positions published remain **0/24**.

**What this tests.** In one new eight-card pod, run normal distributed native training on all eight GPUs; then replay each logical rank on its own corresponding physical card and eight CPU IDs, in fixed 0–7 order, off then on. Keep all five warmup and ten measured steps. The two sides have different concurrency. This can expose whether the earlier discrepancy persists under measured colocated placement, but cannot separate CPU, cache, wrapper and native communication effects. The original one-card qualification and thresholds are unchanged. Keep failed ordinals. No automatic replacement.

**Admission.** Manifest `e874e00714d08c2fa0eb7acae0cad7ed76a205164fe1c1911bf89ca726f74686` pins 1,972 input/source files and 9 controls. Job creator is validated as `i-fengyicheng`, using the actual local StepMind `RJobBackend`. Code source: `100.96.128.195:/data/ycfeng:/data/ycfeng`; approved 1×8 H800/codesign, 64 CPUs, 256000 MiB, non-preemptible, 45 min from Running, 1 GiB retained, attempt 0. Independent SDK interception reported zero jobs created in the preview, 19 successful historical owners, 8 initial state stat checks, 8 audit digests and three qualification files. Fresh cloud directory: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/d10qov3-all-ranks-colocated`.

**CPU verification.** Python 3.12.13, H800 training runtime and validators pinned by the original target plans; launcher uses the StepMind environment. Used 48 actual historical files (hash and length verified), 17 frozen business commands, 420 native bucket events and all 240 rank wall measurements. Across every rank and all 15 ordinals, training counts and optimizer values agree between the historical native and replay. Eight local torchrun processes used disjoint sets of eight CPUs, including their threads and children. A wrong replay mode, SHA or optimizer count was rejected. Historical `event_on` host replay reproduced the original ten predictions exactly: median 850.350 vs 667.745 ms (+182.605 ms, +27.35%); 10/10 outside tolerance. No CPU test measured the new GPU UUIDs or new timings. The new worker captures business data only. Host replays the ten steps only after terminal verification. [Controls, receipts, CPU verification and invocation details](phase_m_expert_overlap_20261210_paired_diagnostic.tar.gz).

Host commands (paths refer to the original mounted checkout). The submission command is recorded for audit; its one attempt has been consumed.

```sh
D=/data/ycfeng/tmp/t10-r4-probe-dec10
T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$D/paired-admission"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s /usr/bin/python3 -B inputs.py
./launch.sh seal
./launch.sh preflight
./launch.sh submit --approved-sha256 e874e00714d08c2fa0eb7acae0cad7ed76a205164fe1c1911bf89ca726f74686 --decision-ref "$T/requirements.md#T10-PAIR8"
```

Independent evaluation after this UID's successful terminal: `systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/paired-e2e/evaluate.py" fresh`. Per-ordinal actual is the maximum wall time across eight native ranks. Predictions use the original simulator with eight fresh event-on traces; the off observations are controls. Do not use a historical measurement to fill a missing input.
