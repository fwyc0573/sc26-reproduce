# Physical CUDA recording sample, 2026-12-08

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Recorded the CPU preflight, decision and acceptance criteria. |

Ticket 10. One small CUDA program, no model. Executor worktree `phase-m-overlap-clock` at `a6ad172`; `Q=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-event-sample`, `E=$Q/execution`. Personal SDK Python 3.10, CUDA runtime compile version 13000, Nsight Systems 2025.5.2.266. Preparation and command arguments: `$Q/prepare.py`, `qwen_cuda_event_sample_20261208events1_plan_proposed.json`. `bash "$E/env.bash" "$E/decision.py"` passed; independently reopened and SHA256-checked all 20 inputs. CPU profile lacked NVTX sample ranges; unrelated historical GPU export lacked the prescribed ranges. Both returned `unknown` as required. Real pre-submit SDK serialization: 1 H800 / 8 CPU / 128000 MiB, local NFS plus cloud mount, 4 active + 1 requested, 0 jobs created by rehearsal. Budget, scope and AGY timeout: `validation_2026-12-08_phase_m/20261208events1_decision.json`.

Execution commands (one permitted submission): `bash "$E/env.bash" "$E/register.py"`; `bash "$E/start.bash"`; independent verifier `bash "$E/after.bash"`. Check second-attempt rejection; job, replica, exit, restarts, exact UID, source and both cloud originals; then `nsys export --type=sqlite` and the native `read_cuda_event_sample.py`. A collector capability pass requires the flagged wait to identify its recording, the overwritten and unlinked edges to remain unknown, and the same-stream order to be witnessed. Unknown is an admissible experimental result. The profiler can perturb scheduling; no result here establishes an unprofiled model dependency.
