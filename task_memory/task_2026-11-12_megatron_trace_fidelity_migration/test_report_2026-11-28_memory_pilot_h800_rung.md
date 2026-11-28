# Test Report: H800 Memory-Pilot Rung (`mp1128a` & `mp1128b`) and Platform RCA

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-28 | Appended §6 with completed `mp1128b` single-case CP2 H800 results (`12/12` `fit`, zero restarts, `verdict='fit'` released). |
| 2026-11-28 | Initial report covering `mp1128a` H800 results (CP1 12/12 `fit` released; CP2 8/12 `fit` released, child 21 `exp-1128-060705-243803` platform RCA), Issue I003 Cause A H800 verification across CP1 and CP2 interior stages, and preparation for single-case CP2 rerun `mp1128b`. |

## 1. Objective & Acceptance Criteria

Execute the marked default-kernel memory-pilot rung (`purpose='strict-replay-memory-pilot'`, `receipt_version=1`) for the locked four-stage geometry (`TP1/PP4/EP1`, 32 layers, hidden 4096, FFN 16384, 32 heads, BF16, seq 4096, global batch 4, microbatch 1, 2 optimizer steps) on H800 GPUs (`codesign` quota via StepMind Python `RJobBackend`, `i-fengyicheng`):

- **Control (`dense_te_cp1_s4096_pp4`)**: 4-GPU native 2-step recording with dataloader-flag capture, CPU operand qualification, and 12 measurement children (`off` × 2, `nvtx` × 2, single-GPU `memory-pilot` replay on ranks `[0, 1, 2, 3]` × 2).
- **Experiment (`dense_te_cp2_s4096_pp4`)**: 8-GPU native 2-step recording with dataloader-flag capture, CPU operand qualification, and 12 measurement children (`off` × 2, `nvtx` × 2, single-GPU `memory-pilot` replay on ranks `[0, 2, 4, 7]` × 2).
- **Passing criteria**:
  1. Every child completes 2 real optimizer steps with finite values, zero restarts (`restartCount == 0`), terminal `Succeeded` (`exitCode == 0`), and `verdict == 'fit'` below board capacity (`81,559 MiB` measured on H800).
  2. Interior pipeline stages (`rank1`, `rank2` on CP1; `rank2`, `rank4` on CP2) execute 2 full training steps in single-GPU replay, proving Issue I003 Cause A (`348c552`) is resolved on real H800 hardware.
  3. Historical `long_fit_pilot2.json` remains untouched (`unverified`, SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`).

## 2. Environment & Commands

- **Worktree**: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`HEAD=98ca42a`, source frozen during GPU execution)
- **StepMind launcher environment**: `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10), `STEPMIND_BACKEND=rjob`, creator `i-fengyicheng`, quota `codesign`, `H800`, `umask 022`
- **Cloud volume**: `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp` (all writes confined to `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`)
- **Command (`mp1128a`)**:
  ```bash
  STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python \
    tests/integration/megatron_fidelity/submit_fit_screen.py \
    --memory-pilot mp1128a --execute --validator-seconds 1800
  ```

## 3. Observed Results (`mp1128a`)

### 3.1 Control Case: `dense_te_cp1_s4096_pp4` — **PASS (12/12 `fit`, RELEASED)**

- **Published aggregate receipt**: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_s4096_pp4_fit_20261126cp1s4096pp4inputs_pilot2_memory_mp1128a.json`
- **Verdict**: `verdict='fit'`, `execution_completed=True`, `straddles=[]`, `qualified_native_operands=False`.
- **Prerequisites**: 4-GPU recording (`native_business` SHA-256 `c6c8923d...`) and CPU qualification (`qualification` SHA-256 `27f6b435...`) completed and released cleanly with dataloader flags recorded and verified across all 4 ranks.

| Mode | Rep | Rank / World | H800 Node(s) | Job ID(s) | Peak Allocated / Reserved / Board (MiB) | Card Cap (MiB) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `off` | 0, 1 | 4 GPUs (r0/r1/r2/r3) | `gpu-h800-0025` | `exp-1128-040029-*`, `exp-1128-0402*-*` | r0: `49746.0 / 50960.0 / 54169.0`; r1: `41453.2 / 42386.0 / 45101.0`; r2: `37096.7 / 38030.0 / 40745.0`; r3: `37836.5 / 38144.0 / 41481.0` | `81559.0` | **PASS (`fit`)** |
| `nvtx` | 0, 1 | 4 GPUs (r0/r1/r2/r3) | `gpu-h800-0025` | `exp-1128-040346-944391`, `exp-1128-040526-469691` | Board: r0 `54197.0`, r1 `45129–45131`, r2 `40775.0`, r3 `41509.0` | `81559.0` | **PASS (`fit`)** |
| `memory-pilot` | 0 | r0, r1, r2, r3 (1 GPU each) | `gpu-h800-0091/0108/0157` | `exp-1128-040700-470494`, `041343-550254`, `041916-535796`, `042751-158421` | r0: `49746.0 / 51760.0 / 52399.0`; r1: `41453.2 / 42386.0 / 43025.0`; r2: `37096.7 / 38030.0 / 38669.0`; r3: `37836.5 / 38144.0 / 38911.0` | `81559.0` | **PASS (`fit`)** |
| `memory-pilot` | 1 | r0, r1, r2, r3 (1 GPU each) | `gpu-h800-0091/0108/0157` | `exp-1128-043517-570410`, `044241-270276`, `045226-045541`, `045846-388917` | Identical to rep 0 across all 4 ranks (max `52399.0` MiB, `29.16 GiB` headroom) | `81559.0` | **PASS (`fit`)** |

### 3.2 Experiment Case: `dense_te_cp2_s4096_pp4` (`mp1128a`) — **INCOMPLETE (8/12 released `fit`, 1 unreleased `fit` due to platform `restartCount=1`, 3 not run)**

- **Incomplete receipt**: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_s4096_pp4_fit_20261126cp2s4096pp4inputs_pilot2_memory_mp1128a_incomplete_47d35f4adf85466da7701930e4a4e5df.json`
- **Prerequisites**: 8-GPU recording (`native_business` SHA-256 `4379e254...`) and CPU qualification (`qualification` SHA-256 `48ad09b7...`) completed and released cleanly across all 8 ranks.

| Mode | Rep | Rank / World | H800 Node | Job ID(s) | Peak Allocated / Reserved / Board (MiB) | Card Cap (MiB) | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `off` | 0, 1 | 8 GPUs (r0/r2/r4/r7) | `gpu-h800-0128` | `exp-1128-052810-328556`, `exp-1128-053001-684447` | r0: `40920.9 / 41528.0 / 44337.0`; r2: `34830.5 / 35158.0 / 37741.0`; r4: `32652.2 / 32980.0 / 35763.0`; r7: `34986.2 / 35526.0 / 39063.0` | `81559.0` | **PASS (`fit`, released)** |
| `nvtx` | 0, 1 | 8 GPUs (r0/r2/r4/r7) | `gpu-h800-0128` | `exp-1128-053145-505425`, `exp-1128-053344-416607` | Board: r0 `44365.0`, r2 `37769.0`, r4 `35791.0`, r7 `39091.0 / 38699.0` | `81559.0` | **PASS (`fit`, released)** |
| `memory-pilot` | 0 | r0, r2, r4, r7 (1 GPU each) | `gpu-h800-0091` | `exp-1128-053546-836209`, `054348-093757`, `055137-145008`, `055846-241936` | r0: `42968.9 / 50592.0 / 51301.0`; r2: `37118.5 / 43466.0 / 44175.0`; r4: `35196.2 / 41544.0 / 42253.0`; r7: `39121.8 / 44894.0 / 45731.0` | `81559.0` | **PASS (`fit`, released)** |
| `memory-pilot` | 1 | r0 (1 GPU) | `gpu-h800-0091` | `exp-1128-060705-243803` | r0: `42968.9 / 50592.0 / 51301.0` (`exitCode=0`, `verdict=fit`) | `81559.0` | **REFUSED RELEASE (`restartCount=1`; see §4)** |
| `memory-pilot` | 1 | r2, r4, r7 | — | Not submitted | — | — | Not run (`submit_fit_screen.py` halted cleanly on release refusal) |

### 3.3 Live H800 Verification of Issue I003 Cause A (`348c552`)

- **Observed**: All four interior pipeline-stage single-GPU replays (`CP1 rank1`, `CP1 rank2` across both reps; `CP2 rank2`, `CP2 rank4` in rep 0) received the recorded rank-0 dataloader broadcast flags, executed 2 full training steps (forward, backward, live local gradient reduction with qualified peer operands, optimizer update), passed all work-audit checks, and reported `verdict='fit'`.
- **Conclusion**: Issue I003 Cause A is **verified fixed on real H800 hardware** for both CP1 (world 4) and CP2 (world 8).

## 4. Platform Failure RCA: `exp-1128-060705-243803` (`CP2 memory-pilot rep1 rank0`)

Collected via `/data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py` (`COLLECTOR_RC=0`, all 8 query groups succeeded) into `/data/ycfeng/tmp/rca-exp-1128-060705-243803/`:

- **Objects**: RJob `exp-1128-060705-243803` (UID `ead7a6a0-929e-4356-8a3f-c12b36b83487`, `creator=i-fengyicheng`, `quota_group=codesign`, `preemptible=no`), Replica `exp-1128-060705-243803-cfcd2084` (UID `e9df7cf2-fd59-46e3-85fa-c28179627713`, node `gpu-h800-0091.host.platform.shaipower.com`).
- **Observed timeline (UTC)**:
  - `2026-11-27T22:07:05Z`: RJob created by `i-fengyicheng`.
  - `2026-11-27T22:07:09Z`: Replica created by `rjob-controller`.
  - `2026-11-27T22:07:10Z` & `22:07:16Z`: Two transient `FailedScheduling` events (`gpu-h800-0566` insufficient CPU; scheduler retry) before scheduling onto `gpu-h800-0091` at `22:07:16Z`.
  - `2026-11-27T22:07:23Z`: Pod `startTime` (`Initialized=True`).
  - `2026-11-27T22:07:33.262Z`: First container attempt enters `worker-init` -> `Ready to go.` -> `22:07:33 [DEBUG] packaging-url , packaging-dir /workdir/src/rjob, Starting packaging server`.
  - **`2026-11-27T22:07:34.365Z`**: `ExitCode= -1` (0.82 s after `Starting packaging server`, **before** any user Python code executed).
  - **`2026-11-27T22:07:35.258Z`**: Container restarted (`restartCount=1`, `lastState={}`); `worker-init` runs cleanly a second time and launches our workload.
  - `2026-11-27T22:07:35Z`–`22:14:27Z`: Workload runs cleanly, exits `0` (`reason=Completed`), writes valid measurement (`verdict=fit`, `42,968.9 / 50,592.0 / 51,301.0` MiB).
  - `2026-11-27T22:14:28Z`: RJob phase `Succeeded`. Local `release_measurement` refuses release with `ValueError: Timing container is not terminal with zero restarts`.
- **Audit & DeepScan**:
  - `rjob-audit.json` (12 records) and `replica-audit.json` (1 record): zero manual/external stop, cancel, or delete calls; only user `create` (`i-fengyicheng`) and system controller updates (`rjob-controller`, `queue-controller`, `sys.infra.add-on`, `sys.maintain`).
  - `existing-deepscan.json`: `total=0`.
  - `rjob-live-events.json` / `replica-live-events.json`: `count=0`.
- **Root-cause classification**:
  - **Proximate failure**: Platform `worker-init` / packaging-server startup exit (`ExitCode= -1` at `22:07:34Z`) triggering a kubelet container restart (`restartCount=1`), which caused our strict zero-restart release gate to reject the measurement.
  - **Initiating cause of packaging-server `ExitCode= -1`**: `UNKNOWN` (no kubelet/node/DeepScan event recorded for the 0.82 s startup exit).
  - **Workload / harness assessment**: Not a memory failure, not a workload bug, not preemption, and not a user/external stop. Harness release refusal worked as designed.

## 5. Remediation (`mp1128b` Single-Case CP2 Memory Pilot)

- Preserve all `mp1128a` receipts untouched (CP1 12/12 released `fit`; CP2 incomplete receipt).
- Run a fresh single-case marked memory pilot for CP2 only (`--memory-pilot mp1128b --case dense_te_cp2_s4096_pp4 --execute`) after fresh `mp1128b` CPU preparation, producing a clean 12/12 zero-restart released CP2 receipt (`long_fit_pilot2_memory_mp1128b_dense_te_cp2_s4096_pp4.json`) alongside CP1's `mp1128a` receipt. Results will be appended to §6 upon completion.

## 6. Observed Results (`mp1128b`, CP2 Single-Case Rerun) — **PASS (12/12 `fit`, RELEASED)**

- **Command**:
  ```bash
  STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python \
    tests/integration/megatron_fidelity/submit_fit_screen.py \
    --memory-pilot mp1128b --case dense_te_cp2_s4096_pp4 --execute \
    --prepare-missing-wire /data/ycfeng/tmp/mp1128b-wire --validator-seconds 1800
  ```
- **Published receipts**:
  - Rung receipt: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2_memory_mp1128b_dense_te_cp2_s4096_pp4.json`
  - Case aggregate receipt: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_s4096_pp4_fit_20261126cp2s4096pp4inputs_pilot2_memory_mp1128b.json` (SHA-256 `52f51fd7a75943a95107fccfd9296e1a1f1700410d429e96f7466b65ec5d7cdc`)
- **Verdict**: `verdict='fit'`, `execution_completed=True`, `straddles=[]`, `qualified_native_operands=False`, `purpose='strict-replay-memory-pilot'`, `receipt_version=1`, `memory_marker='mp1128b'`.
- **Prerequisites**: 8-GPU recording `exp-1128-123824-178983` (`native_business` SHA-256 `d883f6bd...`) and 0-GPU CPU qualification `exp-1128-124539-448449` (`qualification` SHA-256 `60e90ccc...`) completed `Succeeded` with zero restarts.

| Mode | Rep | Rank / World | Job ID(s) | Peak Allocated / Reserved / Board (MiB) | Card Cap (MiB) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `off` | 0 | 8 GPUs (r0/r2/r4/r7) | `exp-1128-130207-626609` | r0: `40920.9 / 41526.0 / 44335.0`; r2: `34830.5 / 35156.0 / 37739.0`; r4: `32652.2 / 32978.0 / 35561.0`; r7: `34986.2 / 35540.0 / 38677.0` | `81559.0` | **PASS (`fit`, exit 0)** |
| `off` | 1 | 8 GPUs (r0/r2/r4/r7) | `exp-1128-145243-733924` | r0: `40920.9 / 41528.0 / 44337.0`; r2: `34830.5 / 35158.0 / 37741.0`; r4: `32652.2 / 32980.0 / 35763.0`; r7: `34986.2 / 35540.0 / 38677.0` | `81559.0` | **PASS (`fit`, exit 0)** |
| `nvtx` | 0 | 8 GPUs (r0/r2/r4/r7) | `exp-1128-145842-395098` | r0: `40920.9 / 41528.0 / 44365.0`; r2: `34830.5 / 35158.0 / 37769.0`; r4: `32652.2 / 32980.0 / 35791.0`; r7: `34986.2 / 35526.0 / 38691.0` | `81559.0` | **PASS (`fit`, exit 0)** |
| `nvtx` | 1 | 8 GPUs (r0/r2/r4/r7) | `exp-1128-150130-995483` | r0: `40920.9 / 41528.0 / 44365.0`; r2: `34830.5 / 35158.0 / 37769.0`; r4: `32652.2 / 32980.0 / 35791.0`; r7: `34986.2 / 35558.0 / 38723.0` | `81559.0` | **PASS (`fit`, exit 0)** |
| `memory-pilot` | 0 | r0, r2, r4, r7 (1 GPU each) | `exp-1128-150954-226939`, `151811-264111`, `152642-328053`, `153636-270303` | r0: `42968.9 / 50592.0 / 51301.0`; r2: `37118.5 / 43466.0 / 44175.0`; r4: `35196.2 / 41544.0 / 42253.0`; r7: `39121.8 / 44894.0 / 45731.0` | `81559.0` | **PASS (`fit`, exit 0)** |
| `memory-pilot` | 1 | r0, r2, r4, r7 (1 GPU each) | `exp-1128-154719-012542`, `160039-219951`, `160759-451011`, `161512-601435` | Identical to rep 0 across all 4 ranks (worst board peak `51,301.0` MiB, **`30,258.0 MiB` = `29.55 GiB` headroom**) | `81559.0` | **PASS (`fit`, exit 0)** |

### Combined Memory-Pilot Verdict (2026-11-28)

- **CP1 (`dense_te_cp1_s4096_pp4`, `mp1128a`)**: `12/12` `fit` **RELEASED** (worst single-GPU replay board peak `52,399.0` MiB, `29,160.0 MiB` = `28.48 GiB` headroom; distributed `off`/`nvtx` peak `54,197.0` MiB).
- **CP2 (`dense_te_cp2_s4096_pp4`, `mp1128b`)**: `12/12` `fit` **RELEASED** (worst single-GPU replay board peak `51,301.0` MiB, `30,258.0 MiB` = `29.55 GiB` headroom; distributed `off`/`nvtx` peak `44,365.0` MiB).
- **Scope limit**: Both releases establish default-kernel memory feasibility only (`purpose='strict-replay-memory-pilot'`, `qualified_native_operands=False`). Numerical qualification remains gated on the separate deterministic-attention H800 rung (`dense_te_cp{1,2}_s4096_pp4_det`), and historical `long_fit_pilot2.json` remains untouched (`unverified`).
