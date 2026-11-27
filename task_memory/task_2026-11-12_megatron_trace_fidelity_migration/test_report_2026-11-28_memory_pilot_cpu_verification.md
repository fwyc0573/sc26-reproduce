# Test Report: Memory Pilot CPU Verification on `cp2-memory-pilot` and Merged `trace-fidelity-cp2-consolidation` (2026-11-28)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-28 | Initial report recording independent CPU verification of `cfb3310f` (F001–F005 closure), closure review `81f8cb36` (`no_findings`), and post-merge verification on `trace-fidelity-cp2-consolidation` (`34f6253`). |

## Scope and Environment

- Feature branch/commit: `cp2-memory-pilot` at `08d80ea` (base `348c552`, prior snapshot `4d80470`).
- Merged consolidation branch/commit: `trace-fidelity-cp2-consolidation` at `34f6253` (merge of `08d80ea` onto `37651ef`).
- Pinned Megatron-Core v0.20.0 export (read-only): `/data/ycfeng/tmp/megatron-target-685fb8b` (`685fb8bd970185e9ac3283fe32a5d6667bf4b268`).
- Runtime Python (CPU suites & harness): `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:<worktree>/tests/integration/megatron_fidelity`, run from private scratch directories under `/data/ycfeng/tmp`.
- Launcher Python (StepMind): `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6, `brainpp 2.8.6`), `PYTHONPATH=/data/ycfeng/steptron:<worktree>/tests/integration/megatron_fidelity`.

## Exact Commands

### 1. Pre-merge independent verification (`cp2-memory-pilot`, `/data/ycfeng/tmp/verify-mp-1128c`)

```bash
export W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot
export T=/data/ycfeng/tmp/megatron-target-685fb8b
export H="$W/tests/integration/megatron_fidelity"
export U="$W/tests/unit_tests/profiler"
export P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export S=/data/ycfeng/tmp/verify-mp-1128c
cd "$S"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$T:$H" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --basetemp="$S/pytest" \
  "$U/test_pp4_operand_qualification.py" \
  "$U/test_dense_reduction_replay.py" \
  "$U/test_target_overlap_operands.py" \
  "$U/test_dataloader_flags.py" \
  "$U/test_fit_screen_route.py" \
  "$U/test_fit_screen_inputs.py" \
  "$U/test_context_operand_refusals.py" \
  "$U/test_target_dense_timing_matrix.py" \
  "$U/test_replay_costs.py" \
  "$H/test_native_backward_probe.py" \
  --junitxml="$S/suite.xml"
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot verify1128c > "$S/both.json"
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot verify1128c --case dense_te_cp1_s4096_pp4 > "$S/cp1.json"
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot verify1128c --case dense_te_cp2_s4096_pp4 > "$S/cp2.json"
"$P" -B /data/ycfeng/tmp/codex-implement/fbafdb70-9124-4996-8251-5013c368fe64/tmp/wire.py
"$P" -B /data/ycfeng/tmp/codex-review/88d7f273-e691-4b4a-9a70-fe5ea2489268/tmp/freeze.py
git -C "$W" diff --check 348c552
sha256sum "$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json"
```

### 2. Post-merge verification (`trace-fidelity-cp2-consolidation` at `34f6253`, `/data/ycfeng/tmp/verify-mp-merged-1128`)

Same 10-suite pytest, JUnit parity comparison against `/data/ycfeng/tmp/verify-mp-1128c/suite.xml`, 24-child `--plan-only --memory-pilot mp1128a` checks under both Python 3.12 and StepMind Python 3.10 (`/data/ycfeng/tmp/stepmind-env/bin/python`), wire gate, freeze check, and `long_fit_pilot2.json` SHA-256 check with `W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.

## Observed Results vs Expectations

| Check | Expected / Passing Condition | Actual Observed Result | Verdict |
| --- | --- | --- | --- |
| Ten-suite CPU pytest (`cp2-memory-pilot`, `verify-mp-1128c`) | All 32 new F001–F005 tests pass; exact JUnit parity on the 25 pre-existing `screen-v4` non-passing nodes vs `e6d0a737/tmp/pin.xml` (`412 / 8 / 17`) | **444 passed, 8 failed, 17 errors** (469 total, 146.52 s); `NONPASS_EXACT_MATCH=True` | **PASS** (regression parity; see Legacy Note below) |
| Final closure `codex-review` (`81f8cb36`) | Zero P0/P1 blockers; F001–F005 closed; R001–R005 and formal/marked separation intact | Verdict **`no_findings`** (0 P0, 0 P1; F001–F005 closed; Go for commit/merge; H800 Go after fresh marked preparation) | **PASS** |
| Ten-suite CPU pytest (merged `34f6253`, `verify-mp-merged-1128`) | Zero regressions vs `verify-mp-1128c` | **444 passed, 8 failed, 17 errors** (469 total, 126.33 s); `ONLY_NEW_NONPASS: []`, `RESOLVED_NONPASS: []` | **PASS** (regression parity; see Legacy Note below) |
| Paired & single-case `--plan-only` (`mp1128a`, Py3.12 & StepMind Py3.10) | `both == cp1 + cp2 == py310`; 24 children (`4 off`, `4 nvtx`, `16 memory-pilot`), `purpose='strict-replay-memory-pilot'`, `receipt_version=1` | `MERGED_PLANS_OK: 24 children, py312 == py310 == cp1 + cp2`; StepMind Python 3.10 imports all submission modules cleanly | **PASS** |
| BF16/Gloo structural & wire gate (`wire.py`) | Structural readback passes; 11,520 `irecv` timed block reads | `structural readback OK 20`; `timed_block_reads.irecv = 11520` | **PASS** |
| Source closure, permissions & historical freeze (`freeze.py`) | Marked closure includes marked helper; ordinary closure excludes it; 126 historical site hashes unchanged; worker-readable | `permissions OK; marked closure 52 ordinary helper? False marked helper? True historical site freeze 126 True` | **PASS** |
| Git whitespace & historical `long_fit_pilot2.json` preservation | Clean `git diff --check 348c552`; SHA-256 unchanged (`840f5af5...`) | `DIFF_CHECK_OK`; `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3` | **PASS** |
| Active GPU job safety before merge | Zero active/pending RJobs for `i-fengyicheng` | `NAMESPACE shai-core TOTAL_CREATOR_ITEMS 205`, `ACTIVE_ITEMS []` | **PASS** |

## Observations, Legacy Note, and Verification Limits

1. **Legacy `screen-v4` 25 non-passing nodes (observation verified in `81f8cb36` and `verify-mp-merged-1128`)**: The 8 failures and 17 setup errors in `test_fit_screen_inputs.py` and `test_fit_screen_route.py` predate this merge and persist on `trace-fidelity-cp2-consolidation` for two independent legacy reasons: (a) the historical `fit_preparation/<case>/screen-v4/generic_readiness.json` receipts freeze pre-`348c552` source hashes, so production `read_shape` rightly refuses them (`CPU argument receipt, frozen configuration or readiness sources changed`), and (b) `test_fit_screen_inputs.py:106` expects a missing CP1 historical native-business receipt that was subsequently written by the 2026-11-26 rung. Historical `screen-v4` files are preserved untouched; the new memory-pilot path uses its own isolated `screen-memory-v1/<marker>` directory and fresh CPU preparation. Review `81f8cb36` additionally ran all 17 formal-consumer refusal test bodies against a fresh offline CP2 incomplete receipt and confirmed all 17 refused it.
2. **Non-blocking sampler edge (observation from `81f8cb36`)**: In `fit_screen_memory.py:89-97`, if the sampling thread finishes a successful `nvidia-smi` read before `end_ns` but is preempted until after `stop.set()`, `stop.is_set()` discards that final sample. Treat the `nvidia-smi` peak as sampled (alongside exact CUDA `max_memory_allocated` / `max_memory_reserved`); noted for future headroom work without invalidating the approved freeze.
3. **Verification limits**: All tests above ran on CPU with `CUDA_VISIBLE_DEVICES=''` and simulated device properties where applicable. Physical H800 execution, NCCL transfers, fused optimizer updates, interior-stage training under single-GPU replay (I003 Cause A), and actual second-iteration memory peaks remain **NOT RUN** here and will be established by the fresh H800 `mp1128a` memory-pilot rung.
