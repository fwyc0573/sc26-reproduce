# F031 combined A/B/C integration verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Appended the narrowly scoped P2 manifest-assertion remediation and test-local output isolation, with two-parameter and expression-check evidence; preserved the original report. |
| 2026-12-03 | Resolved eight working-file conflicts without changing the index; reconciled the actual A/B event contracts and C historical producer checks; recorded bounded CPU and authentic-input verification. |

## Disposition and boundaries

The bounded working-tree integration is implemented. Lead owns staging, completing the pending merge, the single combined-change review, acceptance, publication and task status. No Git mutation was performed here. Git still reports the eight index conflicts until the lead stages their resolved working files.

Ticket 05 remains **5/9**; Criterion 5 remains accepted; Criteria 2/6/7/9 are not closed by this report. This work creates no clock registration, transport price, formal receipt or spending approval. `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty. The reported B calibration success is lead-provided context, not an observation or artifact produced by this CPU task.

One deliberate limit remains: the combined `analyze_cp_p2p_benchmark.py` CLI cannot reopen the historical A acquisition under its unchanged requirement that the archived plan equal a freshly generated plan with the current checkout/source pins. It refuses `foreign registration or instrument source` before extraction. No source gate, receipt or historical artifact was changed to bypass that refusal. The actual changed `cp_p2p_profile.Profile` caller was instead exercised directly on the authenticated immutable original SQLite, with all 2,160 endpoints compared against the published analysis. This is parser integration evidence, not a newly admitted historical acquisition. Any future full-CLI historical-reader admission requires a separate lead decision and is outside this change.

## Changed files and interface reasons

Paths below are relative to C, `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.

| Working file | Preserved behavior and reason for the integration change |
| --- | --- |
| `tests/integration/megatron_fidelity/capture_target_native.py` | Keeps C's recording marker, recording identity and `native_writes`; keeps B's native late-peer/calibration and clean-screen entry paths. Clean-screen arguments explicitly exclude operand/memory recording markers as well as the pre-existing incompatible purposes. |
| `tests/integration/megatron_fidelity/context_budget.py` | Resolves the hash conflict by keeping C's existing streaming `target_dense_timing_matrix.sha256` import. No duplicate digest implementation is added. C's `bind_window` provenance remains. |
| `tests/integration/megatron_fidelity/context_budget_protocol.py` | Both supported keyword contracts, `operand_pilot` and `screen_plan`, retain their separate validation. Their simultaneous use is refused instead of one branch silently winning. |
| `tests/integration/megatron_fidelity/context_operand_runtime.py` | Passes both diagnostic purposes to the validator, with the correct capture object. Keeps C's case-bound `observer_rules` only for attention elapsed observation, and B's native Work inventory, surplus-work retirement and clean exchange behavior. |
| `tests/integration/megatron_fidelity/target_dense_fake_work.py` | CLI purposes remain mutually exclusive. Both replay arguments are forwarded. Clean screens do not receive ordinary `ReplayCosts`; operand pilots retain `PilotCosts`, their recording identity and `formal_eligible=False`. |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | Keeps C's strict transitive/path-loaded source walker and allocation-v1. `ordinary_capture` refuses both clean-screen and operand-pilot artifacts. The permissive older B import walk is not restored. |
| `tests/integration/megatron_fidelity/late_peer_profile.py` | Uses B's four-field synchronization targets, `interval` wait extent and complete producer-owner tuples. Keeps `ProcessDependencies` and its process/context/stream/correlation checks. Instance claims are sets rather than lossy last-row scalar assignments, allowing both callers to reject contradictory observations. A's event/instance consumption history joins this one shared implementation. API calls retain B's table/row identity and A's optional observed target operands. `check_wait_api_use` implements A's enqueue/first-use-API ordering explicitly; B's `check_wait_use` continues to bound the wait by first dependent device start. |
| `tests/integration/megatron_fidelity/cp_p2p_profile.py` | Actual A caller now consumes the shared four-field/`interval` representation, adds full owner tuples when reconciling API evidence and checks those tuples for query ownership. It calls `check_wait_api_use(..., api_use_start=use['api_start'])` before the common event-source proof. No obsolete `prove_source(use_start=...)` shim is exported. |
| `tests/integration/megatron_fidelity/late_peer_plan.py` | Reader membership comes from the strict walker, not a literal count of 51. Explicit external origins remain checked; the existing helper-origin table now also names `src.core.megatron_trace`, which C's walker discovers as a path-loaded dependency. No arbitrary outside path is accepted. The strict walker itself refuses missing/deleted local imports; a supplied manifest cannot define its own shorter import closure. |
| `tests/integration/megatron_fidelity/operand_pilot_bounds.py` | For the existing exact sealed `op1128a/cold2` inventory only, producer completeness comes from its already-registered immutable inventory digest, rather than newly added reader imports. All other/new producers retain the live closure check; configuration, inputs, owner/release, shared runtime pins, local-path and file checks remain. See the detailed evidence below. |
| `tests/unit_tests/profiler/test_context_attention_landmarks.py` | Resolves the complete-pilot-reader mock by preserving the complete original evidence mapping and replacing only qualification/owner slots. Keeps B's surplus-wait equality test. |
| `tests/unit_tests/profiler/test_late_peer_intervals.py` | Replaces the obsolete r15 import/signature assertion with a real current A caller and the distinct API/device boundary regression. The generic wait-placement test preserves long-case elapsed-observer refusal, uses the registered short case for positive elapsed-observer evidence, and still tests the supported long clean-screen branch. Adds the direct mixed-purpose refusal assertion. |

No changes were made to `test_cp_p2p_benchmark.py`, any protected fixture, source-pin receipt, frozen-case registration, approval registry, A/B worktree, README or pre-existing untracked file. Concurrent lead-owned task-record changes are not part of this executor's deliverable.

## Historical producer completeness is not current reader membership

The first combined cold2 check failed at `verify_worker_sources`: B's imports added three files to the current pilot closure that did not exist in the frozen producer inventory: `cp_p2p_protocol.py`, `late_peer_profile.py`, `regime_acquisition.py`. Appending them to old receipts would falsely claim that the old producer used today's sources.

The existing `COLD2_SOURCE_SHA256` values already authenticate the complete key/value map, including every member and digest:

- CP1: `c722ed45d0828e582ab67c08a079047ed0d1855de9130d774b235653004f91d9`.
- CP2: `5e5a5cf50c52c1d377d27b96603bea1182fe91a80177b1ef626704985bd3e5d8`.

The exception is reachable only for `sealed_only=True`, `recording_marker='op1128a'`, `worker_marker='cold2'`, and equality to the case's existing exact digest. Removing a member, changing a hash, inventing a different producer or changing the case loses that binding and cannot use this exception. The code does not add a new registry entry, schema, allowlist or migration format. `CheckoutBinding.local_sources` still checks every path/digest and rejects unmapped sources; shared target/runtime pins, native/configuration/input bindings and all owner/release/measurement checks are still executed. Existing sealed mode does not pretend current harness bytes are historical producer bytes. Current reader import completeness is checked independently by the strict walker and reader-source verification.

`cold2_inventory.py` observed both exact digests and only the three added reader-era imports above. After the one membership correction, actual `unit_contract` again admits all **16 CP1 / 56 CP2** units. No frozen report was regenerated or rewritten.

## Long clean-screen entry remains separate and usable

The long positive clean-screen case was not replaced by the short case. In the existing entry:

1. `target_dense_fake_work.main` declares `--regime-screen-plan` in the mutually exclusive purpose group and validates its exact case/window/configuration/NVTX warmup through `declaration`.
2. `run_replay` reads the declared business/qualification/release and rank audit, checks the released configuration, native operand identity, qualification hash, rank coverage, audit hash, attention configuration and pinned target. It forwards `screen_plan` and `screen_capture`, with `attention=None`.
3. `ContextOperands.replay` validates the screen and runs ordinary `admit`; only `attention is not None` enters `observer_rules`. The long clean-screen path therefore does not borrow the short case's elapsed-observer registration. Its native one-Work-per-batch inventory remains mandatory.
4. `regime_acquisition.installed` validates the plan again, calls `workload`, and requires the replay's `(qualification_sha256, native_business_sha256, audit_sha256)` to equal the declared triple before collecting a screen.

Observed evidence: the approved clean-history node passed for both the two-step and full-window long case; the long clean-screen/native-Work placement node passed; and the lead-requested safeguard was settled with the existing narrow `test_real_pilot2_released_inventory` node. That authentic-input node passed on the real released long pilot2, checking **all eight** rank audit bindings, original wire admission and rejection of substituting the full window. Its qualification SHA-256 is `d50e525406b380a484ccf8dae5d8662663db88722fe4e414cbaf1dd0d3d5bc4e`; native business SHA-256 is `0124e8c4c00d31067610628c0e678aa4af4a77218cd47e083a182c4497788c71`.

The positive generic elapsed-observer fixture uses the short registered control because the long case still lacks its own elapsed-observer evidence; the test now explicitly checks that long refusal. CPU evidence does not establish a new full-window long recording, CUDA replay or Criterion 7 result.

## Environment and exact checks

- Q: `/data/ycfeng/tmp/stepmind-env/bin/python`, **Python 3.10.6**; existing pytest packages at `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages`.
- P: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, **Python 3.12.13**. Used only for the interpreter-sensitive bytecode/CALL-position surplus-wait node.
- Scratch/CWD/TMPDIR: `/data/ycfeng/tmp/f031_integration_20261203` (`S` below).
- No installs, conda activation, network, platform, authentication or GPU operation.

The retained runner is `$S/pytest_q.sh`:

```bash
#!/bin/bash
set -euo pipefail
C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/f031_integration_20261203
cd "$S"
export TMPDIR="$S" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages:$C/tests/integration/megatron_fidelity:$C/megatron-sim-engine:$C/tests/performance"
exec /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -q "$@"
```

Every pytest command below was run as `systemd-run --user --scope -p MemoryMax=30G timeout 60s bash "$S/pytest_q.sh" <nodes>`. The initial system-level scope request failed before running tests (`Interactive authentication required`); no authentication was attempted, and the working user scope was used thereafter. All paths in this table start at `$C/tests/unit_tests/profiler/`.

| Exact nodes passed together | Actual result | Raw log under S |
| --- | --- | --- |
| `test_cp_p2p_benchmark.py::{test_profile_chain,test_owned_work_activity_order,test_explicit_work_instance_history,test_work_api_and_activity_targets}` | 47 passed, 29.86 s | `a_run1.log` |
| `test_late_peer_intervals.py::{test_work_wait_extent_ends_before_first_use,test_unavailable_wait_time_retains_only_valid_ownership,test_modern_event_source_contradictions,test_clean_replay_matches_native_handle_inventory_and_wait_placement,test_slice_a_caller_preserves_api_start_and_device_start_contracts}` plus `test_regime_screen.py::test_clean_history_round_trip_and_formal_separation` | 15 passed, 57.74 s | `b_run3.log` |
| `test_late_peer_intervals.py::test_modern_reader_requires_transitive_sources_and_loaded_helpers` | 1 passed, 19.03 s | `b_source_run2.log` |
| `test_operand_pilot_bounds.py::{test_observed_volume_and_separate_timed_pilot_window,test_task_module_sources_checks_path_loaded_modules,test_registered_cold2_allocation}` plus `test_context_attention_landmarks.py::test_complete_pilot_reader` | 6 passed, 7.62 s | `c_run2.log` |
| `test_regime_screen.py::test_real_pilot2_released_inventory` | 1 passed, 0.39 s; no skip | `long_real_inputs.log` |

Braced notation in the table denotes separate fully qualified pytest arguments, not selection of the entire file. After making the A caller's keyword explicitly `api_use_start`, the single `test_late_peer_intervals.py::test_slice_a_caller_preserves_api_start_and_device_start_contracts` node was rerun with the same Q command: **1 passed, 1.33 s** (`final_seam.log`). The passing evidence above covers **71 distinct parametrized cases**, with that one repeated check, not 72 distinct cases.

The whole `test_late_peer_intervals.py` file was intentionally not run. Four unrun pre-existing relocation/receipt/mutation paths still contain literal reader-count `51` assertions (lines 2239, 2387, 2622, 2740 at handoff); these are stale for the expanded discovered closure. They were not rewritten into a new count or used as acceptance evidence. The authorized transitive/path-loaded closure node passed. This remaining fixture-maintenance limit was reported to the lead rather than expanding the prescribed mutation checks.

P command (same scratch CWD and no-cache/no-bytecode/no-autoload settings, with only C's H/simulator/performance directories in `PYTHONPATH`):

```bash
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -p no:cacheprovider -q \
  "$C/tests/unit_tests/profiler/test_context_attention_landmarks.py::test_elapsed_pair_has_no_surplus_wait_cmd_delta"
```

**PASS: 1 passed in 2.32 s**, `p_surplus.log`. In Q the existing bytecode registration correctly could not find Python 3.12 `CALL`/instruction-position metadata (`unregistered forward call at 136`); no production behavior was changed to conceal that interpreter limitation.

Earlier failures are retained: `c_run1.log` (two cold2 membership failures, the Q bytecode limitation, four passing cases); `b_clean.log` (the long elapsed-observer fixture lacked case-bound evidence); `b_run1.log` (combined group reached the 60-second deadline). These are not counted as passing runs. Splitting the bounded B group let its source check finish independently; no broad suite was run.

## Authentic A caller evidence and unchanged negative measurement

The unchanged full CLI command was:

```bash
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/tmp/stepmind-env/bin/python -B "$C/tests/integration/megatron_fidelity/analyze_cp_p2p_benchmark.py" \
  /data/ycfeng/tmp/t05_p2p_h800_1128f \
  --plan-sha256 f3bc25009f128ef5e5c37a7bcfe876df14d1559f15466aadf2ff791955c14252 \
  --output h800_1128f_combined.json
```

Actual exit **1**, source-plan refusal above; `authentic_a_run1.log`. No result artifact was fabricated.

The seam check used the actual combined `Profile` class, not a copied reader or patched plan. Exact command, under the Q environment above:

```bash
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/tmp/stepmind-env/bin/python -B "$S/authentic_endpoints.py"
```

The script checks the registered plan digest and all **51** inventoried original files, authenticates published analysis digest `23ff418b41bc6dbb4eca3fb44863dd0874f084f4f0194ebad6472ce5c443ba80`, opens all eight SQLite files with `immutable=1&mode=ro`, and calls the current `Profile.endpoint` on every original rank slot with its original barrier/stratum/orientation. **PASS: 2,160 attempted / 2,160 accepted endpoints, zero changed endpoint values, zero new rejections.** Logs/result: `authentic_endpoints_run1.log`, `authentic_endpoint_comparison.json`.

Comparison normalization is explicitly limited to the internal representation change `activity_ns -> interval` (`[None,None] -> None`) and added API `table`/`rowid`. It excludes the historical analyzer's outer `host_timing`/`incomplete` annotations, which are not returned by `Profile.endpoint`. No observed number, causal verdict or interval endpoint is normalized. Thus predicted-versus-prior endpoint timestamp/value differences are zero; there is no new simulated timing measurement or meaningful new relative-error estimate.

The historical acquisition remains **675 attempted waves per mode**, incomplete warmups **0 and 30**, retained A/B/C/D waves **240/54/120/29**, simultaneity **8/9**, probe qualification **7/48**, matched skew **14/15**, `complete=false`, spending `width=null`/unknown. The **0.39 ms** entry remains extrapolated. Endpoint extraction success does not turn the wave-level failures into a transport pass.

## Final protected-state verification

Read-only commands completed after the last code edit:

```bash
git -C "$C" ls-files --stage | cmp - "$S/index_before.txt"
git -C "$C" rev-parse HEAD MERGE_HEAD
git -C "$C" diff --check
grep -n -E '^(<<<<<<<|=======|>>>>>>>)' \
  "$C/tests/integration/megatron_fidelity/"{capture_target_native,context_budget,context_budget_protocol,context_operand_runtime,late_peer_profile,target_dense_fake_work,target_dense_timing_matrix}.py \
  "$C/tests/unit_tests/profiler/test_context_attention_landmarks.py"
sha256sum \
  "$C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json" \
  "$C/tests/integration/megatron_fidelity/t05_spending_evidence.py"
grep -n -E '^CAPTURE_RELEASES|^BOUNDS_APPROVALS' "$C/tests/integration/megatron_fidelity/t05_spending_approvals.py"
```

Observed: stage snapshot comparison exit 0; `HEAD=45da2edb8868c06a6ac929cb9e81d382834b24ec`, `MERGE_HEAD=dad365372c5fd7fc6591f9aa89cb11677815aa5c`; no whitespace/conflict-marker findings. Receipt hash remains `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`; spending-evidence module remains `6b2e2c44f95d4512a98a7a8b960c8faddb677b744ebbe539322f8906d834d018`; both approval sets are `frozenset()`. The unstaged code path list contains only the twelve authorized files enumerated above. The pre-existing staged B merge and concurrent lead-owned task records were left alone.

## 1. 规划完成情况

**汇总：** PASS 3｜BLOCKED/FAILED/SKIPPED 0｜TODO 1（本轮有界执行范围）

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 八个冲突与真实 A/B/C caller 合并 | PASS | 工作文件冲突标记已清除；未修改 index/refs。 |
| 限定 CPU affected checks | PASS | A47、B16、C6、真实 long 输入1、P 字节码节点1。 |
| 保留原测量并验证真实输入 seam | PASS | 2160 个真实 A endpoint 无数值/拒绝差异；cold2 精确库存不变。 |
| Lead 合并、单次 combined-change review 与验收 | TODO | 本 executor 无 Git/验收权限；Task05 仍 5/9。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 收到本轮 F031 合并任务至当前验证完成｜**当前前沿：** 合并树交给 lead 审阅和验收

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只运行指定节点及 lead 要求的真实 long 输入节点；脚本仅验证真实 seam。 |
| D2 细节反复重试 | CLEAR | 每次失败均有具体原因；source/cold2/fixture 问题各一次修正，无三次存续修复。 |
| D3 支线问题修补 | CLEAR | 所有代码变更位于授权冲突文件或列出的直接依赖。 |
| D4 可并行任务停滞 | CLEAR | CPU 检查与 lead 的 B 测量提取独立进行；未等待 calibration。 |
| D5 超范围镀金 | CLEAR | 无新 harness、兼容 wrapper、注册或通用迁移。 |
| D6 分析空转 | CLEAR | 检查直接形成代码、受限测试或明确历史 CLI 限制。 |
| D7 路线违背 | CLEAR | 无平台、Git mutation、阈值修改或冻结证据改写。 |

**文档检查：** S1–S6 在本轮授权范围均未发现需要更改 spec/ticket 的缺陷；历史 CLI source-plan 限制作为边界报告，不擅自扩展迁移范围。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：无。**

**接下去的路线：**
1. 将这组工作文件和本报告交给 lead → 完成标志：一次 combined-change review 后由 lead 决定 staging/merge/acceptance。
2. 不重复 r20/r12 历史 suites，不修改历史 A producer 以迁就当前 reader；若需要完整 CLI 历史读取，由 lead 独立决定范围。

## 4. 最值得关注的 3 点

1. API start 与 device start 已分别保留，真实 A 2160 endpoint 没有被强行调整。
2. cold2 使用已有精确 producer 库存绑定；long clean-screen 的真实 release/qualification 路径已单独验证。
3. Git index 仍保留八个冲突供 lead 完成；本报告不关闭 Task05 其余标准，也不增加任何 spending 权限。

## P2 remediation — 2026-12-03

This continuation changes only `tests/unit_tests/profiler/test_late_peer_intervals.py` and this report. The four obsolete reader-count assertions now compare complete expected path/SHA-256 maps derived from declared input pins; integration files use H-relative names and outside origins use repository-relative paths. The registered-run test additionally compares its complete module-name/path map against the current strict closure plus declared `READER_HELPERS`, and verifies the pinned file digests. The embedded subprocess pairs each action with its exact expected manifest or stored verdict. Existing explicit helper checks and corruption/refusal assertions are preserved; no generic compatibility helper or production change was made.

The independent review's sole attempted node originally failed at the legitimate `native diagnostic marker already used` guard, before reaching the count assertion. That historical refusal is unchanged. The test now uses `tmp_path` and a scoped monkeypatch of the existing `submit.timing.TASK` output-directory seam, retaining the original receipt lookup roots for recipe/exclusion inputs. Both patches are restored before reader binding validation. Marker `20261202cal01` and both asserted run UUIDs remain unchanged; the actual persisted plan/receipt and production freshness guard were not altered.

Exact verification environment and commands (Q **Python 3.10.6**, existing **pytest 8.3.5**, no installs):

```bash
C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/f031_manifest_fix_20261203
cd "$S"
export TMPDIR="$S" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages:$C/tests/integration/megatron_fidelity:$C/megatron-sim-engine:$C/tests/performance"
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -v \
  "$C/tests/unit_tests/profiler/test_late_peer_intervals.py::test_registered_run_freezes_complete_reader_manifest" \
  > "$S/registered_manifest.log" 2>&1
systemd-run --user --scope -p MemoryMax=30G timeout 60s \
  /data/ycfeng/tmp/stepmind-env/bin/python -B "$S/check_manifest_expressions.py" \
  > "$S/manifest_expressions.log" 2>&1
```

- **PASS: 2 passed in 8.76 s**, including `[True-cc26b659885e5b75801a487f89239900]` and `[False-b7dadc113f2b5f92b2e6350b530e7768]`. Both reach the exact manifest comparisons and retain the missing/aliased-module refusals.
- **PASS: 4/4 expression checks.** The scratch script parses the edited expressions, evaluates their expected mappings from current strict-closure pins against one real `reader_sources` result, checks the embedded clean stored-verdict equality, and checks unchanged other functions and corruption/refusal ASTs. It does **not** execute the relocation, stale-code or initialized-binding mutation scenarios. No synthetic SQL, whole-file suite, historical 71-case rerun, or 2,160-endpoint rerun was performed.
- **PASS: protected-state checks.** `sha256sum -c "$S/protected_before.sha256"`, stage snapshot comparison, ref comparison and the scoped `git diff --check` pass. The index bytes and eight unmerged paths remain intact; `HEAD=45da2edb8868c06a6ac929cb9e81d382834b24ec`, `MERGE_HEAD=dad365372c5fd7fc6591f9aa89cb11677815aa5c`. The protected structural receipt remains `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`; `t05_spending_evidence.py` remains `6b2e2c44f95d4512a98a7a8b960c8faddb677b744ebbe539322f8906d834d018`; persisted `20261202cal01` artifacts and both empty approval sets are unchanged.

The milestone self-check found no D1–D7 drift or in-scope S1–S6 document defect. No delegation, Git/index/ref mutation, network/authentication/platform/GPU operation, new Track A control/capture, or production edit occurred. These are remediation results for the lead's finding-closure decision, not a new review approval, merge acceptance, or Ticket 05 criterion closure. Stop after this bounded fix.
