| Date | Change |
| --- | --- |
| 2026-11-28 | Updated with R5–R7 (`51f856df`, `9087b250`, `462ab949`) and `codex-review` (`4c4daf62`, `370d1172`) closure of `F024`–`F041`, independent Lead CPU verification (482/482 passed, Py3.12/Py3.10 `h800_1128b` plan parity, immutable `h800_1128a` diagnostic replay 117/120 C + 29/29 D), and clearance for fresh 8×H800 `h800_1128b` acquisition. |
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

- **R5–R7 Closure & Independent Lead CPU Verification (`t05-p2p-32mib`, base `4d31ae697ef4138ebf3da22ed288c767c56b2f55`)**:
  - **Lineage**: H800 `h800_1128a` diagnostic capture (`exp-1128-202129-322464` / `exp-1128-202809-586179`) → R5 `51f856df` (closed `F024`–`F029` against real H800 Nsight SQLite schema) → `codex-review` `4c4daf62` (`F030`–`F036`) → R6 `9087b250` (closed `F030`–`F036`, 429/429 passed) → `codex-review` `370d1172` (0 P0, 5 P1 `F037`–`F041`; settled Q1/Q2 matched-skew policy and cleared direct launch of fresh 8×H800 `h800_1128b` upon `F037`–`F041` + final CPU gates) → R7 `462ab949` (closed `F037`–`F041`).
  - **Scope & Permissions**: 8 modified tracked files (`CP_P2P_BENCHMARK.md`, `analyze_cp_p2p_benchmark.py`, `cp_p2p_profile.py`, `cp_p2p_protocol.py`, `evaluate_t05_transport_sensitivity.py`, `late_peer_profile.py`, `submit_cp_p2p_benchmark.py`, `test_cp_p2p_benchmark.py`), all `0644`; `git diff --check 4d31ae6` exit 0; index clean; protected files (`nccl_comm.py`, `long_fit_pilot2.json`, `test_context_readiness.py`, `t05_spending_evidence.py`) unchanged; 56/56 frozen hashed sources readable; production pins `(0, 0)`.
  - **Lead Parallel Pytest (Python 3.12.13, clean scratch CWD `/data/ycfeng/tmp/verify-slice-a-r7`)**:
    - `test_cp_p2p_benchmark.py`: **409 passed**, 0 failed, 0 skips (975.88 s, 1 existing `sim_parallel_state.py:29` warning)
    - `test_late_peer_native.py`: **48 passed**, 0 failed, 0 skips (148.40 s)
    - `test_context_readiness.py`: **25 passed**, 0 failed, 0 skips (17.65 s, 1 existing warning)
    - **Total**: **482 passed, 0 failed, 0 skips**.
  - **Plan Parity (`--marker h800_1128b --plan-only`, Python 3.12.13 vs StepMind Python 3.10.6)**: Byte-identical (`172,983` bytes, `SHA-256 d70cdaf3b11ca8cf909678df1c3524cb8045d78e4aebeb10a00c292d52459d28`), containing `max_post_spread_ns=250000`, `min_simultaneous_per_cell=8`, `matched_skew_rule='joint_common_witness_v1'`, `matched_skew_ns=250000`, `matched_skew_reference_pool='all_retained_admitted_same_pair_dir_direct_across_reps'`, `min_matched_skew_per_cell=8`, 675 scheduled waves, 450 retained trials.
  - **Immutable `h800_1128a` Diagnostic Replay & Formal Refusal**: `preflight.py` + `diagnostic.py` replayed all 51 capture files with 51/51 SHA-256 digests unchanged before and after replay (`1,440/1,440` retained endpoints admitted; A `240/240`, B `54/60`, C `120/120`, D `29/30`; matched-skew C `117/120` with all 12 cells `>= 8/10`, D `29/29` with cells `10/10`, `9/10`, `10/10`; outliers `193/606/614` and acquisition simultaneity refusal `445` preserved). Formal `analyze()` refused historical `h800_1128a` (`6cff4396...`) with `foreign registration or instrument source`.
  - **F038–F041 Regression Probes**: Independent execution of `370d1172/tmp/ownership.py` and `370d1172/tmp/destinations.py` confirmed contradictory wait API/activity times, intervening different-instance consumptions, NULL/invalid-stream type-3 orphans, and foreign-device synchronization waits all refuse wave 0 while preserving all 4 directed sibling rows; valid consistent/unavailable waits and unrelated-stream orphans admit cleanly.
- **Remaining Hardware Gate**: Fresh 8×H800 `h800_1128b` acquisition, live JuiceFS cloud-copy publication, formal `analyze_cp_p2p_benchmark.py` (`complete=True`), and Ticket 05 Criterion 9 spending evaluation remain pending hardware execution (cleared to launch now). Production pins remain `(0, 0)` and Criterion 9 remains `unknown` until `h800_1128b` completes.
