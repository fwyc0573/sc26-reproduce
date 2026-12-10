# Ticket 10: why the two backward compute comparisons still miss 5%

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Check the named EP collective and first grouped backward GEMM on ranks 2 and 6. |
| 2026-12-10 | Verify one native stage separately in all three original repetitions. |
| 2026-12-10 | Compare the two measured backward misses using original native and both replay profile modes. |

**Result.** For the original eight-rank comparison, classifying activities outside CMD cannot explain either backward miss. Disabling CMD event timing in the profiled one-GPU replay did not remove either miss. On all ten ordinals at both ranks, both replay modes have less summed GPU service than native, less overlap between device intervals, and a longer union of active intervals. Each rank used the same card for its two replay modes. These are separate invocations; native used eight GPUs on another allocation. This describes the observed device scheduling, not the upstream cause. It is not an adjustment to the distributed step predictor or permission to change the metric.

| Rank / phase | Native active ms | Replay `on_nvtx` active ms | Absolute / relative error | Replay `nvtx` active ms | Absolute / relative error | Most favorable possible error after assigning all outside time to native only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 / backward | 29.772163 | 32.688891 | 2.916728 ms / +9.80% | 32.650753 | 2.878590 ms / +9.67% | ≥9.44% |
| 6 / backward | 28.662396 | 30.679266 | 2.016870 ms / +7.04% | 30.635392 | 1.972996 ms / +6.88% | ≥6.86% |
| 2 / total | 58.442977 | 61.442968 | 2.999992 ms / +5.13% | 61.394631 | 2.951654 ms / +5.05% | ≥4.96% |

**What was excluded.** We projected the native *rep0* SQLite for ranks 2 and 6 over the 20 matched measured windows; the production reader reproduced every published native phase/total used in the table. There were 436,662 measured GPU activities, zero missing and zero ambiguous issuer correlations. For each ordinal we added its entire native outside-CMD interval union to the native phase and zero to replay. This can only overstate native credit: those intervals may overlap existing compute and some have other purposes. The native outside union was 0.095101–0.097791 ms per step at rank 2 and 0.045214–0.047295 at rank 6. Even this deliberately favorable counterfactual leaves both backward errors above 5%. For rank 2 **total**, the 4.96% lower bound straddles the threshold; it proves neither that reassignment is valid nor that this comparison passes. The formal metric does not add this time. Physical attribution and qualification remain separate.

**What changed on the GPU.** For rank 6 backward, the +2.016871 ms difference of the two original active medians decomposes to −3.788610 ms summed kernel/memory service plus +5.805480 ms from lost overlap. The native middle values were ordinals 5 and 13; the replay middle values 10 and 8. Both the individual steps and the median discrepancy were checked, not obtained by subtracting independent medians of service and overlap. At rank 6 native backward overlap has a median of 6.354 ms; both replay modes have a median of zero. At rank 2 the corresponding medians were 8.944 ms native, 0.113 ms replay `on_nvtx`, and 0.117 ms replay `nvtx`. The entire native and both replay windows were kept. The same node `nvtx` controls still have the same three misses; they cannot replace the protocol's `on_nvtx`. These GPU activity times are separate from the ten-step wall and event timing results in the [E2E report](test_report_2026-12-10_rank4_host.md).

**Where the scheduling differs.** In the 24 previously identified grouped GEMM calls (rank 2, measured ordinal 5, microbatch 2), intersect each first host launch → first device kernel interval with all captured kernel, memcpy and memset intervals on that device. In native, all 24 intervals spent more than half their time running NCCL alone: median interval 5.401003 ms, NCCL-only 4.886340 ms, no recorded work 0.210590 ms. In replay, none did: median interval 0.009377 ms, median recorded work zero. The windows can overlap; adding them would double-count time. This comparison shows what the GPU was doing before those GEMMs; it does not identify a synchronization edge or name a waiting peer. It does not measure how much to add to a simulated step.

**Outside the compute markers.** Separately, source inspection and the production evaluator assigned 66/79 outside activities per measured step on replay rank 0 and 21/34 on rank 4. The two stage layouts differ: the first has eight MoE loss-scale updates per step; the last has three kernels for reporting loss. Each still has four kernels and nine copies whose source roles the matching rules cannot distinguish. In particular the same ATen stack matches two copies on opposite sides of a collective; assigning two indistinguishable rules explained neither. All 20 steps remain unqualified. The archive includes the per-row and negative-control evidence in `replay-sources/`; the candidate was not registered and was not applied to native.

**Next decision.** AGY (Gemini 4 Carbon Medium, read-only decision review, 1,800 s timeout, exit 0) reviewed the formal single-card restrictions, native launch, CPU-only topology checks and E2E report. Use one normal eight-H800 allocation, the unchanged native and replay training entries, fresh native timing, then eight fixed rank off/on pairs in order. Verify actual GPU and CPU masks in both invocations. A shared pod's 64-CPU quota is distinct from a per-process eight-CPU mask. No rank or node selection by speed, no new attempt on failure, no promotion to the original single-card contract. The reviewer suggested attributing remaining differences to the wrapper or host; neither is identifiable in this design because native and replay have different concurrent work. Use the measurements without that inference. This decision authorizes preparation; execution is recorded separately.

**Identity and execution.** Native UID `1ea85bef-f681-41c4-a56b-c581c2b82b3d`, rep0 profile SHA `2c7ca51e3f82e07d713be6182a2a5f7ad3e9bc447f58ae07653788a7c0d41197`. Replay UIDs rank 2 `070007c8-a8b7-4d63-a754-ee4e461595eb`, rank 6 `5efe1509-71be-406d-ac4c-41a8429c2cab`. Both archived `nvtx` profiles were read from the original cloud locations, SHA/size verified against the release, exported with Nsight Systems 2025.5.2 and the physical GPU UUID checked in each SQLite. The CPU analysis used Python 3.12.13, no live GPU. Results and scripts: [compact bundle](phase_m_expert_overlap_20261210_compute_misses.tar.gz). Large SQLite and profile files remain in their original storage. Reproduction commands from the host with existing input locations; creating exports is CPU work:

```sh
D=/data/ycfeng/tmp/t10-r4-probe-dec10/compute-misses
R=/data/ycfeng/tmp/t10-r4-probe-dec10/residual
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
g++ -std=c++17 -O2 -Wall "$R/index.cc" -l:libsqlite3.so.0 -o "$R/index"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/bound.py" > "$D/bound.json"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/rank6.py" > "$D/rank6.json"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/queue.py" > "$D/queue.json"
for rank in 2 6; do systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/replay_modes.py" "$rank"; done
```

**Effect on the work plan.** Do not change a timer or reassign tiny intervals to fit the 5% target. Preserve both physical backward misses and the rank 2 total miss. The next distributed diagnostic should use an independent allocation and all eight logical ranks, with verified GPU and CPU placement. The no-policy verdict, formal timing-unit bounds and need for later replay repetitions remain independent. This diagnostic neither fixes the underlying scheduling difference nor meets formal acceptance.

**Independent native rank 5.** The production native evaluator matched 21/34 outside activities per measured step, in each of 30 steps across three original native profiles (same original UID; 216,528 device activities per ten-step rank window). The resolved 21 comprise 10 token-counter kernels, eight pipeline-output replacement fills and three loss-report kernels. The other four kernels and nine copies belong to repeated ATen stacks: the current selector cannot distinguish which source issued each one. Their sequence between neighboring training commands, kind and ATen ancestry matched the frozen source hypothesis in all 30 steps. Trace row IDs, issuing process and correlations were independently checked against 1,020 native SQLite rows. Copy directions and byte counts also agree: integer rerun flag (4 B), sample count (8 B), success flag (4 B), gradient statistic (4 B, read twice). These observations support a future neighbor-aware source check; every step still failed the active evaluator. This is not a correction to backward timing, a policy registration, or evidence for another rank/stage. [Native per-row evidence and exact scripts](phase_m_expert_overlap_20261210_native_rank5_sources.tar.gz).

On the CPU host, business Python 3.12.13, same original SQLite exports as above:

```sh
D=/data/ycfeng/tmp/t10-r4-probe-dec10/native-sources
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$D/project.py"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -IB "$D/evaluate.py" > "$D/production.json"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -IB "$D/verify_rows.py" > "$D/row_check.json"
```

**Matched ordinal 5, microbatch 2, ranks 2 and 6.** Native's first EP all-to-all on the parent stream finished after the host submitted all 13/7 grouped GEMM calls. Replay's replacement transfers had finished before the host issued the first GEMM; at first device start, only one launch had entered in either replay. Both native and replay issued the same four-stream fork. On rank 6, 12 of 21 within-group compute pairs overlapped natively and zero in replay. These two concrete positions demonstrate changed queue readiness; they do not identify a removable wait or the price of distributed EP. No empirical delay or simulator fix follows. Exact source, CUPTI correlations and SQLite anchors: `backward-cause/finding.md` in the [colocated evidence archive](phase_m_expert_overlap_20261210_colocated_terminal.tar.gz).
