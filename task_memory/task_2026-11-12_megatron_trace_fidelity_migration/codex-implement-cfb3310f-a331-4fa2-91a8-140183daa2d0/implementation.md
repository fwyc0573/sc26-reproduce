**F001–F005 are implemented and verified within CPU/source coverage.** All 32 new test cases passed. The final ten-suite run had **444 passed, 8 failed, and 17 errors**. All 25 non-passing nodes matched both independent `screen-v4` baselines by test identity, outcome, and diagnostic message. The paired plan, wire gate, source freeze, worker readability, and historical artifact checks passed.

Working root: `W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot`, HEAD `4d8047055274a3ec022a599bbe3d3d51a74228d0`, base `348c552`. Edits were confined to `H=tests/integration/megatron_fidelity` and `U=tests/unit_tests/profiler`. The implementation preserves the two-step workload, exact comparisons, replay snapshot calls, and existing cost accounting. No case or tolerance was added. I read review `e6d0a737` and its identified requirements, plan, issues, and ticket 05 sections; no applicable `AGENTS.md` or `CLAUDE.md` was found.

| Finding | Changed files and behavior | Executed counterexamples and controls |
|---|---|---|
| F001 · audited reduction input | `H/dense_reduction_replay.py:303,452,487` compares the two CPU snapshots before reconstruction and retains neither on the replay object. CPU fixtures clone the aliased input; CUDA keeps its existing two transfers. `H/qualify_target_dense_operands.py:306` and `H/context_operands.py:308` retain the two native loss-input scalars and project the participant witnesses in member order. `H/memory_pilot.py:258,280,476` rebuilds inputs in the qualified dtype, checks full and protected hashes, checks token counts and differences, and independently reconstructs native and live SUMs. | **PASS** `U/test_pp4_operand_qualification.py:1327,1584`. Adding 4 at `_live_input` on CP1 rank 3 and CP2 rank 7 allowed both optimizer updates to complete but yielded `unverified`. Substituting the digest for denominator 919, forging the input distance, or substituting a self-consistent input with the wrong sum was refused on both cases. Legitimate numerator drift returned `fit` on both. A zero-token remote input was accepted; a zero total, wrong remote digest, or wrong native sum was refused. |
| F002 · errors take precedence over OOM | `H/fit_screen_memory.py:38`, `H/memory_pilot.py:181`, and `H/target_dense_fake_work.py:181,269,473` share one marked error list through observation and publication, including failure before `pretrain`. `H/run_fit_screen_child.py:84` hashes and reads available OOM, business/native-rank, and audit files before deciding `nonfit`. | **PASS** `U/test_pp4_operand_qualification.py:1379,1544`. CP2 rank 7 propagated `torch.cuda.OutOfMemoryError`; a preceding `OSError: optional cost` appeared in the witness and business receipt and yielded `unverified`. Late, audit-only, and witness-only errors also yielded `unverified`. A clean witnessed OOM remained `nonfit`. A missing required source propagated `FileNotFoundError`, including when teardown also failed. A separate native-mode control verified that a rank-7 diagnostic overrode a rank-1 OOM and both files were hashed. |
| F003 · board sampler sealing | `H/fit_screen_memory.py:82,116,144` closes the measured window before stopping and joining the sampler, drains it for up to six seconds, and seals sampler writes under a lock. `U/test_fit_screen_route.py:99` synchronizes its existing test on the board read. | **PASS** `U/test_pp4_operand_qualification.py:1431`. A delayed in-window error reached the sealed receipt and yielded `unverified`. A delayed successful poll was discarded: one earlier sample remained, the end timestamp excluded join latency, and the child returned `fit`. A timed-out sampler recorded `TimeoutError` and could not mutate the receipt after release. |
| F004 · source accounting hooks | Both setup sites at `H/target_dense_fake_work.py:300,415` now use `costs.bracket(costs.sources)`. The existing `ReplayCosts.bracket` implementation already isolates enter/exit while allowing the required body to raise; `H/replay_costs.py` needed no edit. | **PASS** `U/test_pp4_operand_qualification.py:1496,1544` and `U/test_replay_costs.py:250`. Entry and exit faults each allowed the required read once and both optimizer updates, then published `unverified`. A missing file retained its `FileNotFoundError` despite a teardown error. Ordinary strict and timed hook setup failures still propagated. |
| F005 · recorder and child source freeze | `H/submit_target_overlap_operands.py:137` adds c10d and requires exactly one installed `transformer_engine_torch*.so`. Its resolved path goes through the recorder’s readability and hashing checks and the child’s existing manifest inheritance. | **PASS** `U/test_target_overlap_operands.py:315`. Both fresh recorder plans and both inherited child manifests contained the actual loaded c10d source and TE binary at the correct hashes. Changing a covered scratch substitute after preparation blocked the production child before device discovery. The plan tests used private readiness/release fixtures and intercepted submission. |

These are all 12 changed project files. No project file was created. Eleven already had unstaged changes when the assignment began; `U/test_target_overlap_operands.py` was previously clean. Other pre-existing tracked edits and untracked task records were left intact. The [assignment-only diff](/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks/assignment.diff) separates this work from the earlier edits.

**Ten-suite verification.** Counts are passed / failed / errors. Pytest returned 1 before and after; the required regression-parity check returned 0.

| Suite | Before | Final |
|---|---:|---:|
| `test_pp4_operand_qualification.py` | 86 / 0 / 0 | 114 / 0 / 0 |
| `test_dense_reduction_replay.py` | 29 / 0 / 0 | 29 / 0 / 0 |
| `test_target_overlap_operands.py` | 21 / 0 / 0 | 23 / 0 / 0 |
| `test_dataloader_flags.py` | 20 / 0 / 0 | 20 / 0 / 0 |
| `test_fit_screen_route.py` | 24 / 3 / 17 | 24 / 3 / 17 |
| `test_fit_screen_inputs.py` | 17 / 5 / 0 | 17 / 5 / 0 |
| `test_context_operand_refusals.py` | 8 / 0 / 0 | 8 / 0 / 0 |
| `test_target_dense_timing_matrix.py` | 189 / 0 / 0 | 189 / 0 / 0 |
| `test_replay_costs.py` | 14 / 0 / 0 | 16 / 0 / 0 |
| `test_native_backward_probe.py` | 4 / 0 / 0 | 4 / 0 / 0 |
| **Total** | **412 / 8 / 17** | **444 / 8 / 17** |

The [JUnit comparison](/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks/parity.log) verified that every baseline node remained present, every new node passed, and all 25 historical diagnostics matched the review’s `pin.xml` and `/data/ycfeng/tmp/verify-mp-1128b/suite.xml`. One initial focused test stopped at argument parsing because it used the CPU fixture’s unregistered name. It was corrected to use the registered CP2 case and passed individually and in the [final suite](/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks/final.xml).

**Other acceptance checks — PASS.** The three launch plans satisfied `paired == cp1 + cp2`: 12 children per case, 4 off, 4 NVTX, and 16 marked singletons. Selected ranks were `[0,1,2,3]` and `[0,2,4,7]`. The released-mirror BF16/Gloo gate covered 8 ranks, 1,536 endpoints, 768 matched transfers, 25,769,803,776 structural bytes, 11,520 fixture blocks, and 40 refusal controls. `check_wire_proof` accepted the four release files and sixteen sidecars. All 126 historical environment hashes matched. All 12 edited files and every non-fixture source in the tested recorder and child manifests were worker-readable and hash-correct. `git diff --check 348c552` produced no diagnostics. Both the working and base `long_fit_pilot2.json` hashed to `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`.

**Executed acceptance commands** used zsh and Python 3.12.13 from a fresh private scratch cwd. `env` set `P=/data/ycfeng/envs/megatron-core020-cu130/bin/python`, `PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$H`, `CUDA_VISIBLE_DEVICES=''`, disabled bytecode and plugin autoload, and directed caches and temporary outputs to scratch. The imported `megatron.core` resolved inside the pinned target.

```zsh
W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot
S=/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks
cd "$S"
source ./env
zsh suite.zsh before
zsh suite.zsh after
zsh suite.zsh final
zsh parity.zsh > parity.log
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closuree6 > pair.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closuree6 --case dense_te_cp1_s4096_pp4 > cp1.json
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot closuree6 --case dense_te_cp2_s4096_pp4 > cp2.json
"$P" -B plans.py
"$P" -B /data/ycfeng/tmp/codex-implement/fbafdb70-9124-4996-8251-5013c368fe64/tmp/wire.py > wire.log 2>&1
"$P" -B /data/ycfeng/tmp/codex-review/88d7f273-e691-4b4a-9a70-fe5ea2489268/tmp/freeze.py > freeze.log
"$P" -B verify_readability.py > readability.log
"$P" -B peer_controls.py
"$P" -B native_errors.py
git -C "$W" diff --check 348c552
D=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
sha256sum "$W/$D/long_fit_pilot2.json"
git -C "$W" show "348c552:$D/long_fit_pilot2.json" | sha256sum
```

[suite.zsh](/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks/suite.zsh) contains the exact pytest invocation, including `-B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider`, the ten explicit suites, separate basetemps, and JUnit output. [parity.zsh](/data/ycfeng/tmp/codex-implement/cfb3310f-a331-4fa2-91a8-140183daa2d0/checks/parity.zsh) contains both independent comparisons.

**Review handoff.** No assigned CPU/source blocker remains. Inspect the snapshot lifetime, the distinction between local and reduced token counts, and the ordering of sampler drain and error publication. For a different checkout, rerun the ten suites, manifest checks, and wire proof there before generating fresh marked recorder and qualifier evidence. Production preparation/publication, H800 measurements, commits, and task-record updates were **NOT_RUN**. The November 26 rung remains `unverified`; these checks do not establish hardware fit.
