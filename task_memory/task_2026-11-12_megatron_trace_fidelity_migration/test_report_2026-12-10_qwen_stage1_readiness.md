# Ticket 09: Stage 1 Qwen CPU readiness and diagnostic selection

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Compared the released tensor_parallel rank 6 with matched native host and GPU ordinals. |
| 2026-12-10 | Compared the released expert_replicas rank 5 with matched native host and GPU ordinals. |
| 2026-12-10 | Verified TP rank 6 strict and its separate rep0 admission. |
| 2026-12-10 | Recorded the relevant Stage 1 / overlap original allocation and verified placement. |
| 2026-12-10 | Verified expert_replicas rank 5 strict and archived the original evidence. |
| 2026-12-10 | Verified two worker placements and historical quartet costs. |
| 2026-12-10 | Reproduced the source refusal, verified the new evidence and selected separate diagnostic candidates using the matched native repetitions. |

The native references and the measured D1 profiler are unchanged. On the Dense execution checkout both Qwen rank 5 strict preparations refused the stale CPU evidence: `Dense CPU readiness: source inventory or digest differs from current checkout or target`. The observed shared registry digest differed. In a separate checkout at `902754b`, both standard Qwen cases now name the new CPU receipt; the archive reader checks its actual SHA-256. No capture, replay arithmetic, native source or gate changed.

| Check and passing condition | Observation |
| --- | --- |
| Shared CPU: every node and probe passes on the source used for preparation | PASS: 110/110 tests, 7/7 probes, 1,726 pins; no refrozen or unobserved shared sources. |
| Gloo and parallel metadata: all expected boundaries match and patch restoration succeeds | PASS: 40 native/replay boundaries including 8 mapping and 12 linear boundaries; 16 metadata cases, 88 native calls, 80 captured. |
| Published readiness and plan reconstruction | PASS: 1,710 inventory entries, SHA `0c4defb51fa70bb0d0971bae6ea00df2b9411deec57cb9be218111dc0123b1a3`. Both rank 5 plans rebuilt exactly. A local assertion initially assumed the digest consumer was absent from the inventory. In both receipts it is a static dependency outside the three measured source sets. Only that consumer was refrozen, with zero unobserved files. |
| Native operands: original business and rank audit digests, 15 ordinals and initial snapshot metadata match the released qualification | PASS for Expert rank 5 and TP ranks 5 and 6. Historical full-content verification was reused. This check reread the small original files and statted the snapshots; it did not hash the snapshots again. |

[Rank 5 plans, inputs, qualification UIDs and current native ordinals](phase_m_qwen_20261210_stage1_preparation.json). [Selected strict plans, original container costs, output vacancy and rank 4 stops](phase_m_qwen_20261210_stage1_selection.json). `strict` here means a single-GPU state replay. The planner never designates these units as formal measurements.

| Selected case/rank | Rep 0, native compute sum minus union | Same-rank historical strict container / retained bytes |
| --- | --- | --- |
| Expert 5 | Median 3.791825 ms; only ordinal 12 below 1 ms. Select for comparison with pipeline partner rank 1, not for low overlap. | 647 s / 24,231,310 B |
| TP 6 | Median 0.9038495 ms; ordinals 5, 10, 11, 13 and 14 below 1 ms. TP rank 5 had zero such steps across all three repetitions. | 612 s / 43,316,073 B |

AGY decision review: Gemini 4 Carbon Medium, read-only plan mode, 1,800 s timeout, exit 0. Inputs and full result are `$F/decision.{prompt,log,exit}`. Independently verified the selected ordinals from both native compute inventories, both case UIDs, the insufficient rank-5 comparator on TP, and the old rank-4 stop records. Adopt the two distinct selections and parallel preparation of the independent Ticket 10 Expert overlap case. The original paired TP observation is a kernel running before the partner host call, not a measured wait duration. Numerical acceptance cannot be attributed to a peer from this evidence. The old 20-minute cap was exhausted on both neighboring rank-4 strict attempts; historical elapsed values are not new upper bounds. No attempt replacement, new strict registration or rep0 submission at this checkpoint. Rep0 requires its own successful strict release, frozen prediction and separate cost/admission.

**Commands and environment.** Local CPU, Python 3.12.13 (`$PY`), PyTorch 2.11.0+cu130, CUDA hidden for fixtures. `$Q=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-qwen-stage1-current`, `$C=${Q%/*}/trace-fidelity-cp2-consolidation`, `$D=tests/integration/megatron_fidelity`, `$R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, `$F=/data/ycfeng/tmp/d10clk2-readiness/qwen-stage1`, `$T=/data/ycfeng/tmp/megatron-target-685fb8b`, `$PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python`. The two refused CLI commands are in [the preceding report](test_report_2026-12-10_dense_overlap_admission.md). The following are the invoked probe/verification entrypoints (fresh directories required for reproduction). The actual shared test/probe argument vectors and hashes are embedded in the published readiness. `publish.py` and `verify_plans.py` publish exclusively.

```bash
cd "$Q"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$Q/$D:$T:$Q" TMPDIR=/data/ycfeng/tmp
"$PY" -B "$D/dense_cpu_readiness.py" --case dense --output-directory "$F/shared"
"$PY" -B "$D/probe_target_qwen_parallel_replay.py" --target-source "$T" --output-directory "$F/gloo" --report "$F/gloo.json"
"$PY" -B "$D/probe_target_parallel_metadata.py" --target-source "$T" --output-directory "$F/meta" --report "$F/meta.json"
"$PY" -B "$F/publish.py"
A=${Q%/*}/phase-m-qwen-operand-provenance/$R
"$PY" -B "$D/prepare_phase_m_allocation_measurement.py" --case expert_replicas --marker d10s1e --rank 5 --unit strict --qualification-report "$A/target_qwen_expert_operands_20261208archive1.json" --prerequisite-records "$C/$R" --task "$C/$R"
for rank in 5 6; do "$PY" -B "$D/prepare_phase_m_allocation_measurement.py" --case tensor_parallel --marker d10s1t --rank "$rank" --unit strict --qualification-report "$A/target_qwen_tp_operands_20261208archive1.json" --prerequisite-records "$C/$R" --task "$C/$R"; done
for unit in expert-r5 tp-r5 tp-r6; do "$PY" -B "$F/$unit/replay-inputs.py"; done
"$PY" -B "$F/verify_plans.py"
"$PY" -B "$F/selection.py"
```

D1 remains at the two-repair stop. Expert rank 1 backward remains above 5% (6.184% and 6.561%). No simulated step, formal elapsed bounds, fake residual policy, or new hardware accuracy result was produced.

Expert rank 5 (`14a9a077-3a52-4cb9-82bb-345a1ffdf567`, node 0271) and TP rank 6 (`943bf2ed-b411-41d4-b3fa-6aecd8873a65`, node 0406) each started on one H800. The worker GPU UUID, platform replica, personal creator and staged reservation agree in [the original placement and individual forecasts](phase_m_qwen_20261210_stage1_strict_starts.json). The rep0 CPU check for each rank reconstructed three historical four-command repetitions from 12 rehashed rank reports. First quartet: Expert 613.883327 s / 191,488,378 bytes; TP 671.770755 s / 327,712,599 bytes. The prospective 18-group comparison covers ordinals 5–14 in both profiled modes (25 kernels and 9 copies per ordinal). No new measured profile, peer-wait verdict or formal accuracy follows.

Reproduction: `$F/sdk-env.bash $F/archive-starts.py` (run with bash); `bash $F/rep0-cpu.bash $F/expert-r5` and `bash $F/rep0-cpu.bash $F/tp-r6` produced the exclusive original forecasts under `/data/ycfeng/tmp/d10clk2-readiness/qwen-stage1`. SDK Python 3.10; worker Python 3.12.13. Placement, ownership, plan and budget hashes, and expected forecast structure: PASS. Strict terminal and timed accuracy not evaluated by this check.

Expected strict to release and replay ordinals 0–14 without replacement. PASS. Original verification command: `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/sdk-env.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/expert-r5/verify.py` (Python 3.10.6 SDK). Archive verification: `python3 /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/archive-verified.py expert-r5`; six local files matched the terminal originals byte for byte. expert_replicas rank 5 strict, `exp-1210-031635-587095` / `14a9a077-3a52-4cb9-82bb-345a1ffdf567`: verified all 15 ordinals, owner and watcher exited 0, Succeeded with zero container restarts. Container 840 s; worker 839.893863923 s; final cloud inventory 4 files / 24,229,973 bytes. No timing or peer-wait verdict. [Verification](phase_m_allocation_measurement_expert_replicas_d10s1e_rank5_strict_verified.json).

Expert rank 5 rep0, `exp-1210-034921-783342` / `d911d2fb-4e65-429d-87bc-6ffbaa988e8d`, began on node 0157 after all 15 strict steps passed. The live owner excluded 0406 and 0566. A single four-mode repetition is capped at 40 minutes / 512 MiB; diagnostic only. The original milestone review used 1800 s and inspected the strict/forecast and historical CPU records. Current strict 840 s × the observed same-case ratio (437/343) = 1,070.20 s; the neighboring slow-step projection is 1,733.80 s and the previously priced strict envelope × the same ratio is 2,293.29 s. Rounding the largest up to five minutes gives 40 minutes. Historical maximum quartet plus a whole extra profile pair: 191,593,814 + 135,360,321 = 326,954,135 bytes; the 512 MiB ceiling fits. This prices spending only. Actual registration, UID, exclusions, SDK, worker placement and budget: [phase_m_20261210_qwen_and_expert_overlap_starts.json](phase_m_20261210_qwen_and_expert_overlap_starts.json). [Read-only milestone review, exact operator scripts and readers](phase_m_20261210_qwen_and_expert_overlap_operators.tar.gz).

TP rank 6 strict `exp-1210-032136-335172` / `943bf2ed-b411-41d4-b3fa-6aecd8873a65` passed all 15 ordered steps. Owner, watcher and independent terminal check exited 0, with no container restart. Container 1719 s, worker 1718.158244108 s, 4 files / 43,314,728 bytes. Expected 15 steps, matching UID, independent release, and six byte-identical archived plan/submission/business/journal/summary/verification records: PASS. Actual Python 3.10.6 SDK command: `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/sdk-env.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/tp-r6/verify.py`; original archive command: `python3 /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/archive-verified.py tp-r6`. Only after strict release, the same rank’s single four-mode rep0 was registered for one H800, 70 minutes / 512 MiB, attempt 0. The verified strict took 1,719 s, the same-case ratio was 545/342, the adjacent-rank projection was 2,941.44 s, and the 43-minute strict envelope times that ratio was 4,111.40 s. The largest historical quartet plus an entire additional profile pair was 506,009,530 bytes. Registration excluded nodes 0157 and 0566 (9 existing + 1 requested). Original submission `exp-1210-035619-702568` / `7471dcca-f626-4123-a71d-e2a80da79b9c`; observed Running on gpu-h800-0271.host.platform.shaipower.com, worker GPU-8f7562a4-82b4-26d0-d8e2-a34f384a513e. No timed result is claimed by either check. [Verification](phase_m_allocation_measurement_tensor_parallel_d10s1t_rank6_strict_verified.json); [pricing and registration](phase_m_qwen_tensor_parallel_20261210_stage1_rank6_rep0_admission.json).

expert_replicas rank 5 rep0 `exp-1210-034921-783342` / `d911d2fb-4e65-429d-87bc-6ffbaa988e8d` released, 443 container seconds, 18 files / 188,546,813 bytes. Both modes matched 20/20 predicted activity counts across 18 groups; 0 steps had unassigned activities. 8/8 same-rank native/replay GPU medians were within 5%; largest difference 3.233% (on_nvtx, backward); 4/80 individual GPU interval comparisons exceeded 5%. Host off medians: native 691.589 ms, replay 603.134 ms (12.790% difference).

Both profiles and SQLite exports match the receipt, with all 10 corresponding ordinals 5–14 and worker UUID. Each profiled ordinal was tested against 25 kernels and 9 memory copies outside explicit commands. GPU numbers below count active time in explicit commands; the host numbers are separately measured per-rank wall time. No simulated-step result or new policy.

| Replay mode | GPU interval | Native median ms | Replay median ms | Absolute difference ms | Relative difference | Ordinals above 5% / 10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nvtx | total | 59.341891 | 60.351971 | 1.010079 | 1.702% | 0 |
| nvtx | forward | 25.061566 | 25.319698 | 0.258132 | 1.030% | 0 |
| nvtx | backward | 29.478035 | 30.338600 | 0.860565 | 2.919% | 2 |
| nvtx | optimizer | 4.686051 | 4.694754 | 0.008703 | 0.186% | 0 |
| on_nvtx | total | 59.341891 | 60.527024 | 1.185133 | 1.997% | 0 |
| on_nvtx | forward | 25.061566 | 25.398321 | 0.336755 | 1.344% | 0 |
| on_nvtx | backward | 29.478035 | 30.431109 | 0.953074 | 3.233% | 2 |
| on_nvtx | optimizer | 4.686051 | 4.693773 | 0.007722 | 0.165% | 0 |

| Mode | Native mode | Native median ms | Replay median ms | Absolute difference ms | Relative difference |
| --- | --- | ---: | ---: | ---: | ---: |
| on | off | 691.589088 | 729.781736 | 38.192648 | 5.522% |
| off | off | 691.589088 | 603.133831 | 88.455257 | 12.790% |
| nvtx | nvtx | 1156.834272 | 967.687394 | 189.146878 | 16.350% |
| on_nvtx | nvtx | 1156.834272 | 1096.579832 | 60.254439 | 5.209% |

Median of corresponding replay on−off differences: 124.993572 ms; on_nvtx−nvtx: 128.892438 ms. The executions are independent.

CPU: `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/profiles.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/expert-r5-rep0 5` and `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/host-after-release.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/expert-r5-rep0 5` (Python 3.12.13, one systemd scope per reader, 30 GiB / 60 s). Host reader also reproduced every one of the 40 prior Expert rank-one replay wall times, both paired differences and all four mode medians exactly. The native reference receipt checks and both independently rehashed original host/profile sources refer to the indicated UIDs.

[host samples](phase_m_qwen_expert_replicas_20261210_stage1_rank5_host_times.json.gz), [GPU samples and frozen-count comparison](phase_m_qwen_expert_replicas_20261210_stage1_rank5_profile_comparisons.json.gz), [terminal proof](phase_m_allocation_measurement_expert_replicas_d10s1e_rank5_rep0_verified.json)

tensor_parallel rank 6 rep0 `exp-1210-035619-702568` / `7471dcca-f626-4123-a71d-e2a80da79b9c` released, 550 container seconds, 18 files / 309,019,076 bytes. Both modes matched 20/20 predicted activity counts across 18 groups; 0 steps had unassigned activities. 8/8 same-rank native/replay GPU medians were within 5%; largest difference 0.539% (nvtx, backward); 0/80 individual GPU interval comparisons exceeded 5%. Host off medians: native 839.610 ms, replay 695.017 ms (17.221% difference).

Both profiles and SQLite exports match the receipt, with all 10 corresponding ordinals 5–14 and worker UUID. Each profiled ordinal was tested against 25 kernels and 9 memory copies outside explicit commands. GPU numbers below count active time in explicit commands; the host numbers are separately measured per-rank wall time. No simulated-step result or new policy.

| Replay mode | GPU interval | Native median ms | Replay median ms | Absolute difference ms | Relative difference | Ordinals above 5% / 10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nvtx | total | 52.435354 | 52.581024 | 0.145669 | 0.278% | 0 |
| nvtx | forward | 24.594512 | 24.594857 | 0.000345 | 0.001% | 0 |
| nvtx | backward | 25.303980 | 25.440485 | 0.136505 | 0.539% | 0 |
| nvtx | optimizer | 2.540945 | 2.547792 | 0.006848 | 0.270% | 0 |
| on_nvtx | total | 52.435354 | 52.576822 | 0.141468 | 0.270% | 0 |
| on_nvtx | forward | 24.594512 | 24.630395 | 0.035883 | 0.146% | 0 |
| on_nvtx | backward | 25.303980 | 25.399210 | 0.095230 | 0.376% | 0 |
| on_nvtx | optimizer | 2.540945 | 2.543885 | 0.002941 | 0.116% | 0 |

| Mode | Native mode | Native median ms | Replay median ms | Absolute difference ms | Relative difference |
| --- | --- | ---: | ---: | ---: | ---: |
| on | off | 839.609727 | 940.273304 | 100.663577 | 11.989% |
| off | off | 839.609727 | 695.016936 | 144.592791 | 17.221% |
| nvtx | nvtx | 1380.516637 | 1157.815183 | 222.701454 | 16.132% |
| on_nvtx | nvtx | 1380.516637 | 1363.794523 | 16.722114 | 1.211% |

Median of corresponding replay on−off differences: 238.849034 ms; on_nvtx−nvtx: 199.018931 ms. The executions are independent.

CPU: `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/profiles.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/tp-r6-rep0 6` and `bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/host-after-release.bash /data/ycfeng/tmp/d10clk2-readiness/qwen-stage1/tp-r6-rep0 6` (Python 3.12.13, one systemd scope per reader, 30 GiB / 60 s). Host reader also reproduced every one of the 40 prior Expert rank-one replay wall times, both paired differences and all four mode medians exactly. The native reference receipt checks and both independently rehashed original host/profile sources refer to the indicated UIDs.

[host samples](phase_m_qwen_tensor_parallel_20261210_stage1_rank6_host_times.json.gz), [GPU samples and frozen-count comparison](phase_m_qwen_tensor_parallel_20261210_stage1_rank6_profile_comparisons.json.gz), [terminal proof](phase_m_allocation_measurement_tensor_parallel_d10s1t_rank6_rep0_verified.json)
