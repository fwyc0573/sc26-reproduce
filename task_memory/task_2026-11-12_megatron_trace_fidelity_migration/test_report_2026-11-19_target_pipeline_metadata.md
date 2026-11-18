# Target PP Metadata Verification — 2026-11-19

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified actual target PP2/PP8 schedules and existing simulator parser; retained failed boundary checks and independent reader releases. |

## Result and limits

PASS for actual target noninterleaved 1F1B PP schedule capture and parser admission. PP2 covers four logical ranks, 16 forwards, 16 backwards, four optimizer steps and 32 PP messages. PP8 covers all eight stages, 64 forwards, 64 backwards, eight optimizer steps and 224 PP messages. Native transport is a CPU fixture; no distributed numerical or communication timing acceptance follows. The existing simulator parser accepts every PP record with exact shape `[2, 1, 4]`, `torch.float32`, expected stage/phase/order and zero metadata duration. Complete simulator admission remains false: DP/MP metadata is still required.

The capture wraps the actual target `P2PCommunicator._communicate` once. It records separate send/receive metadata in native order, preserves the returned tensor/work-handle objects and avoids wrapping `isend`/`irecv`. Native stage-boundary no-ops produce no records. The existing CMD vocabulary and schema are unchanged. A nested loss scope restores the previous current CMD after exit.

## Environment and commands

Target source: `/data/ycfeng/tmp/megatron-target-685fb8b`, NVIDIA core_v0.20.0 `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. Portable runtime `/data/ycfeng/envs/megatron-core020-cu130/bin/python`: Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2. CPU RJobs use personal `i-fengyicheng` Python RJobBackend, 0 GPU / 2 CPU / 16 GB, exact company image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`, local NFS source and required codesign cloud mount. No GPU allocation was added for these checks.

Local eight-mode/mapped-rank capture regression:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_capture.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output /data/ycfeng/tmp/sc26-target-pipeline-capture-20261119zm.json
```

Observed `TARGET_CAPTURE_CPU_PASS 8`; selected source-bound evidence [target_pipeline_capture_verified_20261119zm.json](target_pipeline_capture_verified_20261119zm.json). All four modes preserve six native public transport calls per case; on/on_nvtx each produce eight PP metadata records. CUDA events/NVTX are mocked. Fixture-lifetime failures in earlier local 19v/19w logs were corrected before the final run; they do not establish a product failure.

CPU workers run:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_pipeline_schedule.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_pipeline_schedule_20261119zb
/data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/probe_target_pipeline_schedule.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_pipeline_schedule_20261119zk --pipeline-stages 8
```

Exact launchers: `/data/ycfeng/tmp/sc26-submit-target-pipeline-schedule-20261119zb.py`, `/data/ycfeng/tmp/sc26-submit-target-pipeline-schedule-20261119zk.py`. CPU canonical launchers: `/data/ycfeng/tmp/sc26-submit-target-pipeline-canonical-20261119zd.py`, `/data/ycfeng/tmp/sc26-submit-target-pipeline-canonical-20261119zl.py`; workers with corresponding `sc26-target-pipeline-canonical-...py` names import the actual `parse_megatron_cmd` from this worktree's simulator engine.

| Check | Job / result | Actual counts and evidence |
| --- | --- | --- |
| PP2 native schedule | exp-1119-015838-829592 / PASS | 4 ranks, 20 native transport calls, 32 PP messages, 80 total records |
| PP2 parser | exp-1119-020223-351814 / PASS | All 32 PP messages admitted; [canonical](target_pipeline_schedule_verified_20261119zd.json) |
| PP8 native schedule, final source | exp-1119-021106-775853 / PASS | 8 stages, 168 transport calls, 224 PP messages, 376 total records |
| PP8 parser | exp-1119-021412-142767 / PASS | All 224 PP messages admitted; [canonical](target_pipeline_schedule_verified_20261119zl.json) |
| Existing provenance regressions | PASS | 23 tests, 0.25 s, local Python 3.10.6 / pytest 8.3.5 |

Existing regression command:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/performance/test_nsys_launch_oracle.py tests/unit_tests/performance/test_analyze_nsys_cmd_kernel_breakdown.py
```

## Failures and corrections

1. Initial CPU parser job exp-1119-020021-864213 failed container127 because the local Python3.10 virtualenv points to `/usr/bin/python3.10`, absent in the company container. The portable Python3.12 imports the actual engine and is used by the successful parser jobs; PP2 capture was reused.
2. PP8 exp-1119-020451-089548 failed rank1 phase ordering: the first steady receive-forward inherited the preceding warmup phase. Before rerun, the hypothesis was that phase must derive from the completed forward count. The correction removes this mismatch.
3. PP8 exp-1119-020739-208188 then identified a separate boundary: final steady send-backward was marked cooldown one call early. The receive-backward condition now advances the cooldown phase. Final PP8 verifies all eight stages. Direct Kubernetes pod logs were needed because the platform log endpoint omitted the traceback; original logs are retained in the release evidence.

Independent fresh personal API checks bind creator, UID, company image, source mount, saved terminal/container status, owner exit and unchanged sources before releasing each reader. [Initial readers](target_pipeline_reader_release_20261119ze.json) cover 734+3+3 sources including container127; [first PP8 failure](target_pipeline_red_release_20261119zg.json) and [second PP8 failure](target_pipeline_second_boundary_release_20261119zj.json) each release734 sources; [final readers](target_pipeline_reader_release_20261119zn.json) release734+3 sources with owner/container0, restart0. Failed jobs are retained as failure evidence.

## Next acceptance path

Stop extending the PP fixture now that PP2/PP8 and parser criteria pass. Continue actual DP/MP collective metadata through existing CMD fields, then complete simulator admission on actual traces. Refresh the prepared 48-command timing matrix's source identities and record counts when the integrated code is adopted. The active reductions worktree remains frozen by its native four-H800 reader, so this commit stays in the port worktree until safe consolidation. The 20-rank / 300-step accepted strict-state population must not be rerun.
