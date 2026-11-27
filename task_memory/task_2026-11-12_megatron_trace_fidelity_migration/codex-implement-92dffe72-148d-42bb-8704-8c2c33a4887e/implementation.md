**R001–R005 are implemented.** All 25 new CPU test cases passed. Across all ten required suites, the result changed from **387 passed, 8 failed, 17 errors** to **412 passed, 8 failed, 17 errors**. The 25 pre-existing failures and errors matched the independent review by test name, outcome, and diagnostic message. The paired plan and released-mirror BF16/Gloo wire gate also passed. This completes the assigned implementation and offline checks; it does not establish an H800 fit result.

**Scope.** Working root `W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot`, HEAD `4d8047055274a3ec022a599bbe3d3d51a74228d0`, feature base `348c552`. All project edits are under `H=tests/integration/megatron_fidelity` or `U=tests/unit_tests/profiler`, relative to `W`. I read review `88d7f273-e691-4b4a-9a70-fe5ea2489268`, the applicable consolidation requirements, plan and ticket, and the prior correction material. No applicable `AGENTS.md` or `CLAUDE.md` was found. The implementation adds no tolerance, substitutes no recorded value into training, and registers no new case.

**Finding closures.** Production filenames below are relative to `H`. Unless otherwise noted, tests are in `U/test_pp4_operand_qualification.py`. Each bracketed parameter listed below is a separately executed pytest case.

| Finding | Change and enforcement point | Counterexamples and controls — observed result |
|---|---|---|
| **R001 · P1 — Actual receive bytes** | `target_work_audit.py:252,272` witnesses the PP destination before forward or backward consumes it. `memory_pilot.py:346` compares its whole identity to native, including shape, dtype, canonical SHA and raw SHA. `context_operand_runtime.py:29,54,275` hashes the actual CP destination in bounded CPU chunks after the consuming stream waits on the ready event. The callback holds a weak reference; it retains neither an extra GPU copy nor the staged replay block. `context_operands.py:348` requires one matching endpoint and raw digest per native receive; `memory_pilot.py:366,444` binds the native inventory to qualification. The send-side exceptions are unchanged. | **PASS** `test_pp_destination_signed_zero_after_copy`: CP1 rank 1 completed both steps, but `validate_child` refused the delivered FP32 `−0` despite its canonical SHA matching `+0`. **PASS** `test_cp_destination_at_consumer_wait[receiver-bit-flip]`: CP2 rank 0 completed both steps, but the child refused a one-bit change in the undefined half of rank 1’s delivered backward round-1 dKV. **PASS** `test_cp_destination_at_consumer_wait[odd-send-only]`: intact receives and a legitimate odd-sender undefined-half difference returned `fit`. |
| **R002 · P1 — Optimizer finiteness** | `target_work_audit.py:25,175,353` and `target_dense_fake_work.py:127` pass the inspection callback through `state_identities` for initial and post-update optimizer state. `memory_pilot.py:158` checks floating leaves on the CPU snapshot already used for hashing. State storage remains digest-only; a non-finite leaf records an observer error without interrupting the update. | **PASS** `test_optimizer_state_after_second_update[inf-momentum]` and `[finite-drift]`: on CP1 rank 3, both real SGD updates returned. Final `+inf` momentum yielded `unverified` and no successful finite comparison; finite changed momentum yielded `fit`. **PASS** `test_adam_and_main_parameter_snapshot_finiteness[exp_avg-inf]`, `[exp_avg_sq-nan]`, `[fp32_from_fp16_params-inf]`: each path accepted finite drift and recorded the injected non-finite value as an error. |
| **R003 · P1 — One loss witness** | `dense_reduction_replay.py:500` records two CPU values only for the fixed `[2]` loss output. `qualify_target_dense_operands.py:299` obtains native values from the operands already checked against the completed native reduction. `memory_pilot.py:255,357,438` rebuilds the tensor in its declared dtype, checks finiteness and a positive denominator, recomputes the full and protected suffix digests and native difference, and binds both returned loss fields to `val[0] / val[1]` in that dtype. No gradient payload is stored. | **PASS** `test_loss_reduction_and_return_are_one_witness[full-digest]`, `[returned-ratio]`, `[plausible-distance]`, `[numerator-only]`. The child refused the real full digest of `[79.921875, 2]` paired with the protected denominator `1`, refused two mutually consistent loss fields claiming `457.25`, and refused plausible but incorrect difference statistics. Legitimate numerator drift to `[79.921875, 1]` with the corresponding returned loss yielded `fit`. |
| **R004 · P1 — Cost failures and workload failures** | `replay_costs.py:45,57,145,186` separates optional instrumentation entry, exit, and counters from the original workload call. Marked mode meters the enclosing output check and state helpers without replacing either module’s `tensor_identity`. `target_dense_fake_work.py:175,274` passes the pilot diagnostic callback and publishes the marked verdict after optional cost accounting. `memory_pilot.py:181` carries late errors into the child receipt after the rank audit is sealed. Ordinary strict and timed callers retain their original error behavior. | **PASS** `test_cp2_cost_faults_preserve_workload_semantics[post-load-stat]`, `[identity-payload]`, `[required-read]`, `[healthy]`: on CP2 rank 7, a diagnostic `stat()` failure after the successful step-2 activation read, or a cost payload failure, allowed two SGD updates and yielded `unverified`. Failure of the required read propagated after one update. Healthy replay yielded `fit`; the test checked both module hash functions during the updates. **PASS** `test_late_cp2_cost_errors_reach_sealed_verdict[seal-stat]`, `[inventory]`, `[receipt]`, `[write-cost]`, `[healthy]` verified the published verdict. **PASS** `U/test_replay_costs.py:218::test_optional_stream_events_cannot_skip_or_swallow_work[start]`, `[end]`, `[work]` verified instrumentation faults and workload exceptions separately. |
| **R005 · P2 — Declared attention in ordinary strict replay** | `probe_target_model_constructors.py:42` checks both per-rank settings against the case and each other. `target_dense_fake_work.py:17,35` adds and checks the attention field for cases that require it; `memory_pilot.py:271` uses the same check. `run_fit_screen_child.py:149` independently checks the candidate against the hash-bound native rank audit and the qualification’s rank setting. Historical cases keep their comparison fields. | **PASS** `test_strict_deterministic_attention_binds_each_rank`: ordinary CP1, env `'0'`, qualification-bound `[True] * 8` on both sides passed `compare_work` and yielded `fit`. Changing only the candidate modules to `[False] * 8` was refused by both comparison and child validation, even with the previous exact summary. Substituting the qualification setting was also refused. |

**Files and pre-existing work.** The closure table identifies all ten production files edited. The two test files edited were `U/test_pp4_operand_qualification.py:1047` onward and `U/test_replay_costs.py:218` onward. No project file was added. `H/target_dense_replay.py:67,111` already performed the marked full-wire source and post checks; the missing PP enforcement belonged at destination observation and comparison, so that file needed no edit. At entry, 22 tracked paths already had unstaged changes and the prior implementation and review record directories were untracked. Of the 12 files edited for this assignment, only `H/replay_costs.py` and `U/test_replay_costs.py` were initially clean. Other pre-existing edits and task records were left intact.

**Ten-suite verification.** Pytest overall: **FAIL** (the expected eight failures and seventeen errors). Regression comparison: **PASS**. No baseline test was removed. The review had run nine suites; its 376 passes plus the 11 existing replay-cost tests give the ten-suite baseline of 387. The final run took 116.41 seconds.

| Suite | Passed before → after | Failed / errors before and after |
|---|---:|---:|
| `test_pp4_operand_qualification.py` | 64 → 86 | 0 / 0 |
| `test_dense_reduction_replay.py` | 29 → 29 | 0 / 0 |
| `test_target_overlap_operands.py` | 21 → 21 | 0 / 0 |
| `test_dataloader_flags.py` | 20 → 20 | 0 / 0 |
| `test_fit_screen_route.py` | 24 → 24 | 3 / 17 |
| `test_fit_screen_inputs.py` | 17 → 17 | 5 / 0 |
| `test_context_operand_refusals.py` | 8 → 8 | 0 / 0 |
| `test_target_dense_timing_matrix.py` | 189 → 189 | 0 / 0 |
| `test_replay_costs.py` | 11 → **14** | **0 / 0** |
| `test_native_backward_probe.py` | 4 → 4 | 0 / 0 |
| **Total** | **387 → 412** | **8 / 17** |

All 25 non-passing cases match the known cross-worktree `screen-v4` baseline, including the sibling `trace-fidelity-cp2-consolidation` receipt paths. The JUnit comparison verified identical class/name, failure versus error, and diagnostic message across the independent review, the before run, and the final tree.

**Executed verification commands.** Shell: zsh. The scratch `env` sets `P=/data/ycfeng/envs/megatron-core020-cu130/bin/python`, `T=/data/ycfeng/tmp/megatron-target-685fb8b`, `H` and `U` to the suite locations above, and `PYTHONPATH="$T:$H"`. CUDA was hidden, plugin autoload was disabled, and caches and test outputs went to scratch.

```zsh
W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot
S=/data/ycfeng/tmp/codex-implement/92dffe72-148d-42bb-8704-8c2c33a4887e/tmp
R=/data/ycfeng/tmp/codex-review/88d7f273-e691-4b4a-9a70-fe5ea2489268/tmp
cd "$S"
source ./env
zsh suite.zsh before
zsh suite.zsh after
zsh suite.zsh final
zsh suite.zsh verified
```

The suite invocation in `suite.zsh` was:

```zsh
"$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --basetemp="$S/$1-tmp" "$U"/test_{pp4_operand_qualification,dense_reduction_replay,target_overlap_operands,dataloader_flags,fit_screen_route,fit_screen_inputs,context_operand_refusals,target_dense_timing_matrix,replay_costs}.py "$H/test_native_backward_probe.py" --junitxml="$S/$1.xml" > "$S/$1.log" 2>&1
```

The baseline comparison, plans, wire proof, and checkout checks were:

```zsh
"$P" -B counts.py "$R/suite.xml" before.xml verified.xml
"$P" -B signatures.py "$R/suite.xml" before.xml verified.xml
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closure88 > pair.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closure88 --case dense_te_cp1_s4096_pp4 > cp1.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closure88 --case dense_te_cp2_s4096_pp4 > cp2.json
"$P" -B plans.py
"$P" -B /data/ycfeng/tmp/codex-implement/fbafdb70-9124-4996-8251-5013c368fe64/tmp/wire.py > wire.log 2>&1
"$P" -B "$R/freeze.py" > freeze.log
cd "$W"
git diff --check 348c552
git diff --name-only 348c552 -- tests | xargs stat -c '%a %n' | awk 'substr($1,3,1)!~/[4567]/ {print}'
sha256sum task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json
```

- **Plans — PASS.** `paired == CP1 + CP2`: 12 + 12 children, all marked `closure88` in the plan and command, with the required purpose and receipt version. Modes: 4 off, 4 NVTX, 16 memory-pilot singletons. Selected ranks: CP1 `[0,1,2,3]`; CP2 `[0,2,4,7]`.
- **Wire gate — PASS.** The original released structural mirror supplied 8 ranks, 1,536 endpoint rows, 768 matched transfers and 25,769,803,776 structural bytes. The BF16/Gloo gate checked 11,520 blocks, 120 rank-steps each for native/strict/timed/off, 16 each for pilot native/strict, and 40 refusal controls. `check_wire_proof` accepted the resulting gate and the four original release files plus sixteen sidecars (`structural readback OK 20`).
- **Readability and freeze — PASS.** The marked harness source set contained 52 files and included `memory_pilot_work.py`; the ordinary strict source set excluded it. Worker readability passed and all 126 historical environment hashes matched. No file needed `chmod`. `git diff --check 348c552` produced no diagnostics. `long_fit_pilot2.json` remained `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`.

**Review handoff.** No implementation blocker remains. The highest-value diff checks are the ordering of the CP digest after the consumer wait, the boundary between `ReplayCosts` diagnostics and the real call, and publication of late observer errors before the child verdict. The ten-suite command and the two JUnit comparisons above reproduce the acceptance check; `verified.xml`, `verified.log`, `wire.log`, and `freeze.log` are in `S`. GPU execution, publication of fresh worker preparations, deployment, commits, and task-record updates were **NOT_RUN**. The CPU controls establish the reader and diagnostic behavior; they do not measure H800 cross-stream execution, fused-kernel completion, or memory peaks. Those remain for a separately authorized hardware run after Claude’s review.
