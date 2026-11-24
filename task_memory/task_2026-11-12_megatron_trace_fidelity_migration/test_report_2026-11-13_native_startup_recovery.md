# Native observation startup recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the failed native run, initialization-order correction, regression checks, and recovery dry-run. |
| 2026-11-13 | Verified six corrected native runs, exact optimizer norms, and successful platform/container completion. |

## Observed failure and cause

`exp-1113-012518-000384` failed on `gpu-h800-0102.host.platform.shaipower.com`, creator `i-fengyicheng`, group `codesign`, four H800 GPUs. Its container ran from 2026-11-12T17:29:50Z to 17:30:15Z and exited 1 with zero restarts. RJob and replica reached Failed at 17:30:17Z (2026-11-13 01:30:17 HKT). The preceding mixed-precision GPU checks passed 4 tests in 5.96s; native `repetition0_off` failed before completing its first step. No native profile or formal fake comparison ran.

All four ranks reported `AttributeError: 'Namespace' object has no attribute 'simu_state'` at `megatron/training/training.py:1170` (current: `megatron/training/training.py:1173-1180`). The new initial zero-grad observation CMD read pipeline state before the schedule initialized it. Its CPU fixture had supplied the field prematurely. The correction sets `mg_state=None` for this initial gradient reset and removes the premature fixture field. This corrects observation startup; it does not change the F/B timer or demonstrate a compute accuracy improvement.

Original business log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_scoped_1113a/repetition0_off.log`.

Failure collector output: `/data/ycfeng/tmp/rca-exp-1113-012518-000384/`. Exact objects, live/historical Events, incident logs, and existing DeepScan queries succeeded; no DeepScan flow exists. Both all-operation audit queries hit a 45-second ReadTimeout, so collection was incomplete and exited 1. The container traceback establishes the application cause. `Some critical tasks failed.` and the later launcher stop describe cleanup; an audited initiating stop actor is UNKNOWN. Selected evidence is retained in `native_startup_failure_1113a.json`.

Collector command used with the personal Python environment:

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1113-012518-000384 --replica exp-1113-012518-000384-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-12T17:29:00Z --end 2026-11-12T17:31:00Z --timeout 45 --output /data/ycfeng/tmp/rca-exp-1113-012518-000384
```

## Verification

Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`. CPU interpreter: Python 3.12.13, `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`. Worker runtime: Python 3.9.18 / Torch 2.1.2+cu121 from the previously qualified company image digest ending `9e101e4`.

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/performance/test_nsys_launch_oracle.py
PYTHONPATH=/data/ycfeng/steptron PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/tmp/megatron-dense-fidelity-resume.py --dry-run > /data/ycfeng/tmp/megatron-dense-fidelity-resume-dry-run.json
```

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Real startup fixture before fix | Missing pipeline state reproduces native exception | 2 failed / 4 passed | PASS: reproduced |
| Affected CPU checks after fix | All pass, initial zero-grad CMD state is None | 62 passed in 2.07s; recovery verification 62 passed in 2.10s | PASS |
| Python 3.9 AST | Both changed files and recovery script parse | All parsed with `feature_version=(3,9)` | PASS |
| Recovery dry-run | Existing 60 rank-step / 240 collective inputs qualify; commands exist; serial GPU counts 4,0,1,0 | Expected commands and counts | PASS |
| Live corrected native/fake comparisons | Complete matched work and measured errors | Pending | NOT VERIFIED |

The recovery script records the job name immediately before calling the original `RJobWorkers.wait`, preserving its existing monitor and cleanup behavior. SDK inspection confirms `spawn_tasks()` invokes this method and blocks until completion. The script checks the failed prior job's terminated containers before submitting, preserves failed artifact directories, and reuses the already qualified native inputs. Its first new native run is `old_dense_native_scoped_1113b`; formal fake and comparison remain dependent on complete native attribution.

Local preparation encountered an unavailable generic `python` executable; reran with an explicit interpreter. An unnecessarily broad instruction-file search was stopped and replaced by exact ancestor checks. Neither changed the source or GPU work.

## Corrected GPU result

Recovery launcher session30959 uses `/data/ycfeng/tmp/megatron-dense-fidelity-resume.py`, initialized by the personal Python environment documented above. `exp-1113-014016-014021` ran on gpu-h800-0102 with four visible H800 GPUs, the pinned company image, personal creator, and the expected `100.96.128.195:<worktree>:<worktree>` mount. An initial `CreateContainerConfigError` reported a missing platform ConfigMap; it resolved without resubmission. Container start: 2026-11-12T17:41:42Z. The launcher observed Succeeded at 2026-11-13 01:46:08 HKT and verified terminal/container success before advancing.

All six runs completed: three off and three Nsight/NVTX repetitions, 15 steps per rank, four ranks. **360/360 rank-step norms exactly match the qualified native inputs; 240 rank-steps are measured.** The unperturbed distributed step median is **302.472950891 ms**; Nsight/NVTX is **488.423701376 ms**, a difference of **185.950750485 ms / 61.476819642%**. These quantify profiler wall-time perturbation. Neither value is a fake/native compute error, and the profiled wall is not the simulator accuracy denominator.

Source commit: `6028a9b77ac0a82223c251a93a665c0b007e97e1`. Exact commands, samples and GPU identity: `old_dense_native_scoped_1113b.json`; terminal receipt: `old_dense_fidelity_continuation_1113b.json`. Full cloud evidence: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_scoped_1113b/`. The continuation has created zero-GPU analysis `exp-1113-014609-660166`; complete attribution and formal fake comparisons remain pending.
