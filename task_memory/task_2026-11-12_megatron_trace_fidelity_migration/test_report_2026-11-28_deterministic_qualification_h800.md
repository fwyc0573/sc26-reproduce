# Test Report: Deterministic Attention Qualification & Fit Screen on H800 (`dense_te_cp{1,2}_s4096_pp4_det`)

| Date | Change |
| --- | --- |
| 2026-11-28 | Initial report recording the live 29-job H800/CPU deterministic qualification rung (`dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det`), closing Issue I003 Cause A + Cause B with zero-tolerance bit-for-bit strict single-GPU replay. |

## 1. Environment & Execution Command

- **Worktree / Commit**: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`HEAD=f3b3de3`, source-frozen throughout the run)
- **Pinned Target**: `/data/ycfeng/tmp/megatron-target-685fb8b` (`core_v0.20.0`, `685fb8bd970185e9ac3283fe32a5d6667bf4b268`)
- **StepMind Launcher Python**: `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6, `brainpp 2.8.6`, `STEPMIND_BACKEND=rjob`, personal principal `i-fengyicheng`, quota `codesign`, tag `H800`)
- **Worker Python / Runtime**: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13, `torch 2.11.0+cu130`, `transformer_engine 2.20.2`, `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, `CUDA_DEVICE_MAX_CONNECTIONS=1`)
- **Launcher Log**: `/data/ycfeng/tmp/det-pp4-run/launcher.log`
- **Command**:
  ```bash
  STEPMIND_BACKEND=rjob CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 \
  PYTHONPATH="/data/ycfeng/steptron:/data/ycfeng/tmp/megatron-target-685fb8b:$H" \
  /data/ycfeng/tmp/stepmind-env/bin/python -u "$H/submit_fit_screen.py" \
    --deterministic-attention \
    --execute \
    --prepare-missing-wire /data/ycfeng/tmp/det-pp4-wire \
    --validator-seconds 1800
  ```

## 2. Passing Criteria & Overall Outcome

- **Expected**:
  1. All prerequisite recordings, structural exchange capture, and CPU operand qualifications pass (`passed=True`, `execution_completed=True`, exit code 0, zero restarts).
  2. Every fit child (`off`, `nvtx`, and exact zero-tolerance `strict` single-GPU replay across both repetitions and all 4 sampled ranks per case) finishes with `verdict="fit"`, `returncode=0`, `completed_steps=2`, `errors=[]`, `NVTE_ALLOW_NONDETERMINISTIC_ALGO="0"`, zero straddles, and zero container restarts.
  3. Published rung receipt `long_fit_pilot2_det_rung.json` and both case fit receipts report `verdict="fit"` while preserving the historical default-kernel receipt `long_fit_pilot2.json` untouched (`840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`).
- **Observed**: **PASS** (exit code `0`; **29/29 RJobs Succeeded with 0 failures and 0 restarts**; post-run StepMind `RJobClient` verified `ACTIVE_MY_RJOBS=[]`, `creator=i-fengyicheng`, `phase=Succeeded`; `long_fit_pilot2.json` SHA-256 unchanged; `/mnt/ws-jfs` 42 TiB available after completion).

## 3. Published Receipts & Digests

| Artifact | Verdict / Status | SHA-256 |
| --- | --- | --- |
| `long_fit_pilot2_det_rung.json` | `verdict="fit"`, depth 32, both cases `fit` | `7bdcafcf197d5f166c33819824f6e09c82069315d1ad1ed8feb46774d5fb5dae` |
| `target_dense_te_cp1_s4096_pp4_det_fit_20261126cp1s4096pp4detinputs_pilot2.json` | `verdict="fit"`, `execution_completed=True`, `straddles=[]` | `4ddd13a87f5363e3eb6094efab3baf964c31b1359646313abdbb9d058885aa7a` |
| `target_dense_te_cp2_s4096_pp4_det_fit_20261126cp2s4096pp4detinputs_pilot2.json` | `verdict="fit"`, `execution_completed=True`, `straddles=[]` | `5adc5a34fa06067a4bdb84eea956d1d6022c69a917df9f49dc751d8c24a24087` |
| `target_dense_te_cp2_s4096_pp4_det_exchanges_20261126cp2s4096pp4detinputs_verified.json` | `passed=True` (`exp-1128-163014-810934`, 15 steps, 8×H800, 0 restarts) | `14a99ba5d006b7be2cdc7b2a40a4085c0e3b2f0430f1e6eaff8c35c15245da38` |
| `target_dense_te_cp1_s4096_pp4_det_operands_20261126cp1s4096pp4detoperands_pilot2.json` | `passed=True`, `execution_completed=True` (`exp-1128-181926-072200`) | `1fbb8efe6ab923853dbd9a2e491305fc95c624c25198313449e494b505c456c1` |
| `target_dense_te_cp2_s4096_pp4_det_operands_20261126cp2s4096pp4detoperands_pilot2.json` | `passed=True`, `execution_completed=True` (`exp-1128-193049-445034`) | `d50e525406b380a484ccf8dae5d8662663db88722fe4e414cbaf1dd0d3d5bc4e` |
| `long_fit_pilot2.json` (historical default-kernel rung, untouched) | `unverified` (preserved) | `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3` |

## 4. Per-Child Measured Memory & Exact Strict Replay Results

Card capacity observed on all H800 workers: `81,559.0 MiB` (`85,520,809,984 bytes`). Every child ran with `NVTE_ALLOW_NONDETERMINISTIC_ALGO="0"`, `returncode=0`, `completed_steps=2`, `errors=[]`, and `restart_count=0`.

### 4.1 `dense_te_cp1_s4096_pp4_det` (world 4, TP1/PP4/CP1, 32 layers, seq 4096)

Prerequisites: native 4-GPU recording `exp-1128-172319-670737` (`passed=True`), CPU operand qualification `exp-1128-181926-072200` (`passed=True`).

| Mode | Rep | Rank | Alloc Peak (MiB) | Reserved Peak (MiB) | Board Peak (MiB) | Headroom (MiB) | RJob | Verdict |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `off` | 0 | all (4) | 50,330.4 | 51,604.0 | 54,813.0 | 26,746.0 | `exp-1128-182532-616899` | `fit` |
| `off` | 1 | all (4) | 50,330.4 | 51,604.0 | 54,813.0 | 26,746.0 | `exp-1128-182719-794691` | `fit` |
| `nvtx` | 0 | all (4) | 50,330.4 | 51,604.0 | 54,841.0 | 26,718.0 | `exp-1128-183411-693678` | `fit` |
| `nvtx` | 1 | all (4) | 50,330.4 | 51,604.0 | 54,841.0 | 26,718.0 | `exp-1128-183703-091500` | `fit` |
| `strict` | 0 | 0 | 50,330.4 | 51,604.0 | 52,243.0 | 29,316.0 | `exp-1128-183858-751773` | `fit` |
| `strict` | 0 | 1 | 42,037.7 | 43,408.0 | 44,047.0 | 37,512.0 | `exp-1128-184354-963673` | `fit` |
| `strict` | 0 | 2 | 37,681.2 | 39,052.0 | 39,691.0 | 41,868.0 | `exp-1128-184821-324680` | `fit` |
| `strict` | 0 | 3 | 37,836.5 | 39,092.0 | 39,859.0 | 41,700.0 | `exp-1128-185416-046950` | `fit` |
| `strict` | 1 | 0 | 50,330.4 | 51,604.0 | 52,243.0 | 29,316.0 | `exp-1128-190158-940475` | `fit` |
| `strict` | 1 | 1 | 42,037.7 | 43,408.0 | 44,047.0 | 37,512.0 | `exp-1128-190713-593756` | `fit` |
| `strict` | 1 | 2 | 37,681.2 | 39,052.0 | 39,691.0 | 41,868.0 | `exp-1128-191142-440416` | `fit` |
| `strict` | 1 | 3 | 37,836.5 | 39,092.0 | 39,859.0 | 41,700.0 | `exp-1128-191803-479234` | `fit` |

### 4.2 `dense_te_cp2_s4096_pp4_det` (world 8, TP1/PP4/CP2, 32 layers, seq 4096)

Prerequisites: 15-step structural capture `exp-1128-163014-810934` (`passed=True`), native 8-GPU 2-step operand recording `exp-1128-192348-816879` (`passed=True`), CPU operand qualification `exp-1128-193049-445034` (`passed=True`).

| Mode | Rep | Rank | Alloc Peak (MiB) | Reserved Peak (MiB) | Board Peak (MiB) | Headroom (MiB) | RJob | Verdict |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `off` | 0 | all (8) | 41,033.2 | 41,782.0 | 44,333.0 | 37,226.0 | `exp-1128-194214-987415` | `fit` |
| `off` | 1 | all (8) | 41,033.2 | 41,782.0 | 44,333.0 | 37,226.0 | `exp-1128-194441-620793` | `fit` |
| `nvtx` | 0 | all (8) | 41,033.2 | 41,782.0 | 44,361.0 | 37,198.0 | `exp-1128-194640-394339` | `fit` |
| `nvtx` | 1 | all (8) | 41,033.2 | 41,782.0 | 45,219.0 | 36,340.0 | `exp-1128-194904-815195` | `fit` |
| `strict` | 0 | 0 | 43,057.2 | 50,846.0 | 51,555.0 | 30,004.0 | `exp-1128-195647-492118` | `fit` |
| `strict` | 0 | 2 | 37,206.8 | 43,736.0 | 44,445.0 | 37,114.0 | `exp-1128-200322-211700` | `fit` |
| `strict` | 0 | 4 | 35,284.6 | 41,814.0 | 42,523.0 | 39,036.0 | `exp-1128-200833-391705` | `fit` |
| `strict` | 0 | 7 | 39,121.8 | 44,896.0 | 45,733.0 | 35,826.0 | `exp-1128-201339-802123` | `fit` |
| `strict` | 1 | 0 | 43,057.2 | 50,846.0 | 51,555.0 | 30,004.0 | `exp-1128-202129-322464` | `fit` |
| `strict` | 1 | 2 | 37,206.8 | 43,736.0 | 44,445.0 | 37,114.0 | `exp-1128-202809-586179` | `fit` |
| `strict` | 1 | 4 | 35,284.6 | 41,814.0 | 42,523.0 | 39,036.0 | `exp-1128-203258-839789` | `fit` |
| `strict` | 1 | 7 | 39,121.8 | 44,896.0 | 45,733.0 | 35,826.0 | `exp-1128-203739-974720` | `fit` |

## 5. Conclusions & Verification Limits

1. **Issue I003 closed**: Both Cause A (interior stages receiving recorded rank-0 dataloader broadcast flags, verified on CP1 `rank1/rank2` and CP2 `rank2/rank4`) and Cause B (exact zero-tolerance bitwise equality across multi-rank H800 native recording and single-GPU strict replay under `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, including all CP forward `kv` and backward `dkv` exchanges and all gradient bucket reductions) are verified on real H800 hardware across both repetitions with identical memory peaks.
2. **Scope boundary**: This is a 2-step deterministic numerical fit screen on sampled ranks (`[0, 1, 2, 3]` for CP1, `[0, 2, 4, 7]` for CP2) with `qualified_native_operands=False`; it does not substitute for default-kernel receipts (`dense_te_cp{1,2}_s4096_pp4`) or for Ticket 07's formal 15-step all-rank operand store.
3. **Cloud storage**: All durable operand stores and samples reside under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`; `/mnt/ws-jfs` has 42 TiB available (78% used).
