# Rank-one Qwen capture overhead (Ticket 09, D1)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-09 | Compared two generations of capture and tested a command-level prediction on the current profiles. |

Repetition 0, rank 1 only. Reopened all 16 original business artifacts (2 cases × 2 generations × 4 modes) with SHA checks, verified owner and matched workload parameters, forward/backward/update counts and all 160 measured ordinals. `commands=[]` in `off` and `nvtx` means no CMD serialization. The timed modes went from 26 to 28 serialized commands across generations; the per-step number of suboperations stayed at 364 (Expert) and 909 (TP). The two modes in a contrast are separate runs, not simultaneous treatment/control measurements. No rank, repetition or negative difference was discarded within this scope.

| Case | Historical on−off | Current on−off | Historical on_nvtx−nvtx | Current on_nvtx−nvtx |
| --- | ---: | ---: | ---: | ---: |
| Expert | 111.454 ms | 145.478 ms | 123.641 ms | 108.200 ms |
| TP | 316.064 ms | 323.590 ms | 331.301 ms | 315.687 ms |

Values are medians of ten differences joined by ordinal. All TP differences are positive. Expert current `on_nvtx−nvtx` is positive in 9/10 steps; all other Expert contrasts are positive throughout. Differences of unpaired column medians, all raw values, measured environment, business references and source digests are in the [evidence](phase_m_qwen_nonoverlap_20261209_rank1_capture_cost.json.gz). No between-generation causal attribution.

For four original profile/SQLite pairs we verified both digests and matched 15 ordered step windows to the business evidence. In each measured step we clipped CUDA runtime spans to its owner thread and verified no spans overlapped. Median `on_nvtx−nvtx` differences (ms):

| Case | Query API | Other event lifecycle | Explicit sync | Other recorded runtime | Outside recorded runtime | Entire window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expert | 12.313 | 3.527 | 0.778 | −0.413 | 93.552 | 108.196 |
| TP | 81.138 | 7.430 | 0.202 | 3.025 | 224.366 | 315.686 |

Each individual step decomposes exactly in nanoseconds. Column medians need not add. The residual is unclassified wall time on the main thread, not measured Python time. These exports contain no separate CUPTI driver table.

**Independent prediction and observed result.** The frozen `megatron/profiler/cmd.py` (SHA `faac77e41697224df8d5c4d9947b8dfbc0ab7aa317ee1e5f997446ceece4e5ec`) pops the command NVTX range, synchronizes, then reads the duration and all timestamp offsets. For a command with `r` completed replay intervals and `m` marker offsets, let `r_i` be the count of completed replay intervals before marker `i`. The method reads `(1+r) + m + sum(r_i)` event pairs. The installed Torch CUDAEvent implementation checks both event endpoints (`include/c10/cuda/CUDAEvent.h:203`). For each CMD, count replay ends across the actual host threads, select only communication phases with the **same command UID** (some nested wrappers have another UID), and predict twice that number of pairs. Independently count the contiguous `cudaEventQuery` burst immediately after the first `cudaDeviceSynchronize` following the end of that command on the main thread. Any mismatch fails this check.

**PASS:** 560/560 commands: 28 per step × 10 measured steps × 2 cases. Query counts below held on every measured ordinal, not just the median. TP forward/backward: 3,924/3,192 queries per CMD; Expert: 650/380. Predicted minus observed = 0 for every CMD (absolute and relative error zero). All bursts together equal the increase in main-thread queries relative to `nvtx` on each ordinal. This matches the arithmetic of the pinned implementation and the position of the calls. It does not determine what fraction of wall time a source change would recover.

| Case | Extra queries/step and observed completion total | Queries re-reading previous segments | Remaining endpoint queries if previous segment sums are reused |
| --- | ---: | ---: | ---: |
| Expert | 8,344 | 6,872 | 1,472 |
| TP | 57,048 | 53,200 | 3,848 |

The last column is a source prediction, not corrected GPU evidence. D1 round 2 hypothesis **before modifying source**: compute each completed segment once after the original synchronization; reuse the same left-to-right sums without changing the event endpoints used for the last segment. Reject the change if any duration, suboperation timestamp, DDP launch offset, validation error or serialized result changes, or if measured mock-event calls do not fall by the predicted number. Use a separate worktree; the original job's 1,845 source pins and prior measurements retain their identities. Any device comparison needs new source-bound input checks, plan, decision and admission; there is no corrected GPU result. The full Q6 thresholds and both numerical tickets remain open.

Commands run from the consolidation worktree on the local CPU (Python 3.12.13):

```sh
Q=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-budget
F=$Q/tp-fake-rank2
R=$PWD/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
T=tests/integration/megatron_fidelity
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$T/report_qwen_capture_wall.py" "$R" > "$F/rank1-capture-wall-verified.json"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$T/report_qwen_capture_runtime.py" "$F/rank1-capture-wall.json" tensor_parallel "$Q/tp-fake-rank1" > "$F/completion-tp.json"
systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s "$PY" -B "$T/report_qwen_capture_runtime.py" "$F/rank1-capture-wall.json" expert_replicas "$Q/expert-fake-rank1" > "$F/completion-expert.json"
```

All three readers exited 0. The wall report was re-read to retain the Python/Torch fields and compare work counts across generations; its sample inputs to both runtime commands were verified identical. The independent first reader's raw counts, nanoseconds and windows also agree exactly for all forty profiled steps. AGY Gemini 4 Carbon Medium, independent read-only wall-measurement milestone review: 180 s timeout, exit 124, stderr `error: interrupted`, empty report. No reviewer verdict or automatic resubmission. This is independent of the subsequent implementation decision.
