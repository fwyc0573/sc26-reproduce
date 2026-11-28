| Date | Change |
| --- | --- |
| 2026-11-28 | Initial CPU verification report for Ticket 05 Slice A (`t05-p2p-32mib`) after R1–R4 implementation and independent lead checks. |

# Test Report: Ticket 05 Slice A — 32 MiB 4-Regime CP P2P Benchmark & Spending Sensitivity (CPU Verification)

## Scope

- **Worktree / Branch**: `/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib` (`t05-p2p-32mib`, base `89c89eb9219481679c18d89588839c53ef9d6bac`)
- **Ticket / Criteria**: Ticket 05 (`tickets/05-long-cp-fit-and-pilot.md`), 32 MiB real-topology 4-regime CP P2P transport benchmark (`A/B/C/D`), host-post-to-usable-release trace reader, spending evidence pin gate, and `0.39 ms` vs measured transport sensitivity evaluator.
- **Implementation & Review Lineage**:
  - R1 `1ceef131` → `codex-review` `c1030054` (`F001`–`F010`)
  - R2 `4f811a4c` → `codex-review` `35a799e6` (`F011`–`F017`, closing `F001`–`F010`)
  - R3 `59b91345` → `codex-review` `94805821` (`F018`–`F023`, closing `F011`–`F017`)
  - R4 `f8a4d93f` → Lead verification (`task-1541`) + `codex-review` `e7936991` (confirming `F001`–`F023` behavioral controls and `F020`/`F022`/`F023` closure; identifying 6 synthetic-SQLite edge items `F024`–`F029` whose real-exporter behavior requires an H800 Nsight preflight capture).

## Environment

- **Host**: `kun-workspace-vgen2` (Linux, CPU-only, `CUDA_VISIBLE_DEVICES=''`)
- **Python (target)**: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (`3.12.13`)
- **Python (StepMind)**: `/data/ycfeng/tmp/stepmind-env/bin/python` (`3.10.6`)
- **Pinned Megatron-Core target**: `/data/ycfeng/tmp/megatron-target-685fb8b` (first on `PYTHONPATH`)
- **Environment variables**: `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONDONTWRITEBYTECODE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `OMP_NUM_THREADS=1`, executed from private scratch directory `/data/ycfeng/tmp/lead-verify-slice-a-r4`
- **`PYTHONPATH`**: `/data/ycfeng/tmp/megatron-target-685fb8b:$H:$W/tests/unit_tests/performance:$U:$W/megatron-sim-engine`

## Observed Validation Results

| Check | Exact Command / Scope | Expected | Observed | Verdict |
| --- | --- | --- | --- | --- |
| Protected files & diff check | `git -C "$W" diff --check 89c89eb` and `git -C "$W" diff --exit-code 89c89eb -- megatron-sim-engine/src/core/comm_sim/nccl_comm.py task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json tests/unit_tests/profiler/test_context_readiness.py` | Exit 0, empty diff on protected files | Exit 0, no output | **PASS** |
| Focused pytest suite | `"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q --tb=short --basetemp="$S/pytest" "$U/test_cp_p2p_benchmark.py" "$U/test_context_readiness.py" "$U/test_late_peer_native.py"` | All tests pass, 0 skips | **287 passed, 0 failed, 0 skips**, 1 existing warning (`sim_parallel_state.py:29`) in 493.50 s | **PASS** |
| Plan parity (Py3.12 vs Py3.10) | `"$P" -B "$H/submit_cp_p2p_benchmark.py" --plan-only > py312.json`; `"$SM" -B "$H/submit_cp_p2p_benchmark.py" --plan-only > py310.json`; `cmp py312.json py310.json` | Byte-identical JSON plan | Byte-identical, 172,741 bytes, `SHA-256 cac88b2a27a952324310dd33f1742429ebaea11427c38771764e6886ce3791cf` (675 scheduled waves, 450 retained trials) | **PASS** |
| Production spending pins | `t05_spending_evidence.CAPTURE_RELEASES`, `BOUNDS_APPROVALS` | Empty (0, 0) until measured H800 releases exist | `(0, 0)`, criterion 9 remains `unknown` | **PASS** |
| `94805821` reproducers (F018–F023) | `closure_edges.py`, `other_waits.py`, `slot_label.py`, `warmup_scope.py`, `topo_bytes.py` | All 4 helper event overwrites refuse wave 0 & preserve wave 1; `syncType=0` orphan & `cuStreamWaitValue32` refuse across A/B/C/D; pre-fence `[12,13]` & unrelated stream admit; malformed/missing warmup roles isolate wave 0 with `complete=False`; discovery failure retains `gpu-query.log` + `failure.json` with no inventory; SGR/CRLF topology bytes survive round-trip (`equal True`) | All 5 scripts matched every expected verdict and refusal message | **PASS** |
| `35a799e6` reproducers (F011–F017) | `trace_contracts.py`, `helper_wait.py`, `partial_slots.py`, `holds.py` | Decorated NVLink topology admits; all 12 invalid trace variants and all 8 issuer/helper PG waits refuse; partial slots isolate wave 0 while foreign TID/runtime remain fatal; all 4 hold policies match expected consumer ordering and lag shifts | All 4 scripts matched every expected verdict | **PASS** |

## Verification Limits & Open Hardware Follow-Ups

- **CPU-only verification**: Real H800 32 MiB Nsight SQLite export (`nsys`), 8-H800 acquisition, live JuiceFS cloud-copy publication, and criterion-9 spending evaluation were **NOT_RUN** here. Criterion 9 remains `unknown`.
- **Deferred synthetic-SQLite items (`e7936991` `F024`–`F029`)**: After 4 CPU-only review rounds, `codex-review` `e7936991` reported 6 additional synthetic-SQLite edge cases (`F024` stale earlier-wait `eventSyncId` reuse, `F025` CUPTI `[0,0]` unavailable timestamps, `F026` `cuWaitExternalSemaphoresAsync`/host-callback wait recognition, `F027` foreign-device calibration fence context check, `F028` `syncType=0` with known unrelated stream destination, `F029` gather `api_end` scan end boundary). Per mainline `check-progress` route correction (avoiding unbounded synthetic CPU-only tooling polish while Slice B remained stalled), Slice A is checkpointed and committed on `t05-p2p-32mib` to unblock Slice B (`t05-late-peer`), and `F024`–`F029` will be resolved directly alongside the real H800 Nsight exporter preflight SQLite schema inspection **before** any 8-H800 benchmark acceptance or criterion-9 spending gate decision.
