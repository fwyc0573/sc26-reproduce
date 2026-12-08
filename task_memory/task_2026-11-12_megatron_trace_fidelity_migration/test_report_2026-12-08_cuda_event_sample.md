# Physical CUDA recording sample, 2026-12-08

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Closed the milestone review and checked the revised reader against the physical export. |
| 2026-12-08 | Compared the native CUDA event and sync rows to both cloud originals. |
| 2026-12-08 | Recorded the CPU preflight, decision and acceptance criteria. |

Ticket 10. One small CUDA program, no model. Executor worktree `phase-m-overlap-clock` at `a6ad172`; `Q=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-event-sample`, `E=$Q/execution`. Personal SDK Python 3.10, CUDA runtime compile version 13000, Nsight Systems 2025.5.2.266. Preparation and command arguments: `$Q/prepare.py`, `qwen_cuda_event_sample_20261208events1_plan_proposed.json`. `bash "$E/env.bash" "$E/decision.py"` passed; independently reopened and SHA256-checked all 20 inputs. CPU profile lacked NVTX sample ranges; unrelated historical GPU export lacked the prescribed ranges. Both returned `unknown` as required. Real pre-submit SDK serialization: 1 H800 / 8 CPU / 128000 MiB, local NFS plus cloud mount, 4 active + 1 requested, 0 jobs created by rehearsal. Budget, scope and AGY timeout: `validation_2026-12-08_phase_m/20261208events1_decision.json`.

Execution commands (one permitted submission): `bash "$E/env.bash" "$E/register.py"`; `bash "$E/start.bash"`; independent verifier `bash "$E/after.bash"`. Check second-attempt rejection; job, replica, exit, restarts, exact UID, source and both cloud originals; then `nsys export --type=sqlite` and the native `read_cuda_event_sample.py`. A collector capability pass requires the flagged wait to identify its recording, the overwritten and unlinked edges to remain unknown, and the same-stream order to be witnessed. Unknown is an admissible experimental result. The profiler can perturb scheduling; no result here establishes an unprofiled model dependency.

## Physical result

`exp-1208-213344-886330` / `8e0f0fcd-ee4b-4092-b714-671b5bb51cfe`: job and replica Succeeded, restart 0, exit 0, one attempt on `gpu-h800-0235.host.platform.shaipower.com`, `NVIDIA H800, GPU-36101ada-402a-a5b7-797a-daa608bc5ac7, 570.124.06`. Live submission: 2 active + 1 requested / 8 task GPUs, attempt 1 refused. Container ran 13:33:50–13:33:54 UTC (4 s). The owner observed 2.062 s from its first Running poll; the independent directory watcher polled Pending then Succeeded with no signal. Neither poll interval measures billing. Two cloud originals: profile 69,097 B; log 1,255 B. Whole final directory 70,352 B. Exact cloud paths, SHA256, pinned SQLite digest, owner and original GPU UUID are in `qwen_cuda_event_sample_20261208events1_verified.json`.

Same-version CPU SQLite export, physical API and activity comparison (event object 1, device 0, context 1):

| Case | Native evidence | Reader result |
| --- | --- | --- |
| Flagged record/wait | correlations 133→134, recording 1 on stream 13 consumed by stream 14 | `record_wait` |
| Foreign-thread overwrite | 142 records generation 2 on stream 13; 144 records generation 3 on stream 15; 145 waits on generation 3 on stream 14 | `unknown` for original producer |
| No link | distinct streams, no matching record/wait | `unknown` |
| Same stream | both kernels on stream 13 | `same_stream_order` |

`SELECT correlationId,eventId,eventSyncId,streamId FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT ORDER BY timestamp` and the analogous `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION WHERE eventId=1 ORDER BY start` reproduced all three records/two waits directly. Positive and both negative controls behaved as specified. This establishes recording-instance visibility on this configuration and one observed profile only. No inference of Qwen device order, critical path, or unprofiled scheduling. The successful milestone has its own AGY review, separate from the spending decision.

## Reader regression and milestone review

AGY Gemini 4 Carbon Medium, exit 0. Unedited report: `validation_2026-12-08_phase_m/20261208events1_milestone_review.txt`. F1 reproduced: a known older generation 99 sorted before the correct generation 100 of event 10 and the reader incorrectly returned unknown. It now skips only pairs with different concrete generations. It still checks ambiguous claims and ownership for the matched pair. Independently, a real stream edge outside the selected `allreduce_coalesced` invocation no longer establishes that method's input handoff. Same-stream ordering alone also does not establish it. Expected and observed: record 2 → wait 3, instance 100; both DDP controls unknown. Existing missing/ambiguous controls and the unrelated historical GPU profile stayed unknown. See `validation_2026-12-08_phase_m/20261208events1_reader_fixture.json`.

`X=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-profile-4nju`; `bash "$X/reader-check.bash" reuse-green` (CPU Python 3.12, CUDA hidden); expected physical output unchanged, `cmp "$X/reuse-physical.json" "$Q/edge_result.json"` passed after reading the original SQLite with the revised consolidation `read_cuda_event_sample.py`. The two failures before the fixes are in `$X/ddp-scope-red.log` and `$X/reuse-red.log`. The original capture executor remains `phase-m-overlap-clock` at `a6ad172`. Its 10 source files and 10 temporary toolchain inputs are explicitly listed with SHA256 in the original plan. Future captures must pin their own reader version. Source hashes do not guarantee temporary binaries will remain available.

F2: the first observed Running poll at 13:33:55.091525 UTC was after container exit at 13:33:54 UTC. The stored 2.062 s is the observed tail, **not** an upper bound on container or billable time. F3: after verifying `sha256sum "$Q"/{event_sample.nsys-rep,capture.log,event_sample.sqlite}` against `originals` and `sqlite_sha256`, all three local copies were set to mode `0444`. No cloud file was modified.
