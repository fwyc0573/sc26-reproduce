**Assignment and outcome.** The two registered 32-layer, 4,096-token PP4 cases now have a separately identified memory replay on the default kernel. On CPU fake transports, the pilot completes both optimizer iterations with a perturbed local gradient; strict replay refuses the same perturbation. The pilot uses the live reduction result for the optimizer update. It does not set any existing `exact` field, apply a tolerance, or substitute a recorded gradient, reduction result or weight.

One part of acceptance item 1 remains partial. The recorder stores values for transport operands but stores only identities for several state boundaries. The pilot reports element counts and maximum absolute and relative differences for the former. For the latter it identifies each changed tensor and both digests, but cannot determine a count or numerical distance from a digest. No receipt claims otherwise. No H800 measurement was run. The November 26 rung remains `unverified`.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/cp2-memory-pilot`, starting at `348c552`. Below, `H` is `tests/integration/megatron_fidelity/` and `U` is `tests/unit_tests/profiler/`. Those were the only project paths modified. There were no pre-existing worktree edits. The implementation follows the November 27 decision in `requirements.md`, review `c08c7635` F001, issue I003 and ticket 05. No recorder, simulator, target checkout or task record was changed; no commit, submission, GPU operation or cloud-volume access was performed.

**Receipt and checks.** Replay mode is `memory-pilot`; the receipt header is `purpose: strict-replay-memory-pilot`, integer `receipt_version: 1`, and `memory_marker`. The replay receipt binds the case, rank, two-step window, native audit and released qualification, and, for CP2, the context manifest. Its `memory_comparison` contains `completed_iterations`, `finite`, and one row per step with `ordinal`, `changed_input_weights`, `state_differences`, `reductions`, `pipeline_sends`, `context_sends` and `loss`. CP2 accounting has its own `strict-replay-memory-cost-v1` identity. These are memory receipts only.

| Boundary | Rule | Implementation |
|---|---|---|
| Initialization, RNG, batches, scheduler, flags, unchanged forward and token counts | Hard. The original dataloader broadcast delivers the recorded flags. The first forward stays exact; subsequent forward outputs are observational only when that rank's updated weights differ from native. | `target_dense_fake_work.replay_audit`, existing `replay_dataloader_flags`, `memory_pilot.compare_memory` and `MemoryPilot.note_update` |
| Collective calls and operands | Hard on ordinal, op, members, peer, shape, dtype, qualified operand bytes, schedule and exhaustion. Non-gradient lanes stay exact, including the loss denominator. For eligible gradient lanes, compare the live input and live-plus-peer output against the native values and report numeric differences. | `DenseReductionReplay.all_reduce`, `MemoryReductionReplay`, `MemoryPilot.reduction_lanes`, `read_memory` |
| Pipeline transport | Hard on qualified sender-to-receiver whole-wire bytes, receive shape/dtype and copying into the scheduled tensor/view. Outgoing input gradients and outputs after changed weights get per-send diagnostics against the qualified downstream receive. | `qualify_target_dense_operands`, `target_dense_replay.replay_pipeline_inputs`, `MemoryPilot.pipeline_send` |
| Context exchange | Hard on group, peer, pass, round, layout, whole received wire, copy-before-consume and inventory. Backward round 0 carries saved forward KV and retains its exact check before weight divergence; round 1 carries dKV. The existing odd-sender final dKV undefined-half exception applies only to the local defined-lane comparison. Corrupting even that half on the recorded wire is refused. | `context_operands`, `ContextOperands.check_local_send`, `CopyCompletion.wait`, `ContextOperands.end` |
| Per-step work and finiteness | Hard on forward/backward counts, one finalization and one successful optimizer update per step, two completed steps, and finite observed loss, gradients and parameters. Numeric optimizer statistics may differ and are reported. | `MemoryPilot.audit_observers`, `compare_memory`, `run_fit_screen_child.validate_child` |
| Named state after backward/update | Preserve field inventory, names, shapes and dtypes. Record each changed eligible digest with its path, parameter name where available, and native/observed identities. Do not invent element statistics. | `memory_pilot.compare_memory`; recorder evidence in unchanged `target_work_audit.py:54`, `:142`, `:162` and `:318` |
| Release and memory verdict | Hard on protocol, marker, case, sources, terminal qualification, device, step window and usable second-step observations. Strict release, timed matrix and the old fit reader reject the pilot. A straddling repetition pair is `unverified`; a single-case result cannot publish a two-case rung. | `memory_pilot.read_memory`, `target_dense_timing_matrix.ordinary_capture`, `run_fit_screen_child.validate_child`, `submit_fit_screen.case_receipt` and `walk` |

**Allocation path.** The real forward, backward and optimizer calls are shared. Both replay modes use the same reduction body, including its two local snapshots, qualified peer staging, tree or in-place arithmetic, and temporary device tensors. The pilot inspects existing CPU snapshots. When necessary it rereads a differing native send on CPU or reconstructs the qualified native reduction in CPU chunks. It does not stage another device operand or retain a device buffer to calculate the differences. On the CP2 fixture, `test_memory_pilot_preserves_strict_staging_and_device_copy_work` observed the same ordered calls and byte extents through all seven instrumented staging, copy and snapshot helpers with strict accounting active. This checks the path; it is not a measurement of CUDA allocator or board peaks.

**Changed files.** All files are under `H` unless prefixed with `U`.

| Files | Change and reason |
|---|---|
| `memory_pilot.py` **new** | Defines the protocol, dependency rules, finite-value observers, comparison and reader. Keeps observational evidence separate from strict equality. |
| `audit_old_dense_work.py`, `tensor_difference.py` | Expose the existing CPU hash snapshot to an optional observer and compute bounded element statistics with a first differing index. A nonzero distance against reference zero is reported as `"inf"`. |
| `dense_reduction_replay.py`, `target_dense_replay.py` | Share the original reduction and PP copy paths; add qualification-bound diagnostics and whole-wire PP checking for the pilot. |
| `context_operand_runtime.py`, `context_operands.py` | Observe only eligible CP send lanes, require the CUDA copy completion event before consumption, and reuse the qualified per-rank reduction inventory in the reader. |
| `target_dense_fake_work.py`, `qualify_target_dense_operands.py`, `target_dense_timing_matrix.py` | Run the separate comparison around real training, qualify raw PP wires and seal reduction manifests, and refuse memory evidence at the shared formal-reader entry. |
| `target_timing_cases.py`, `prepare_target_dense_overlap_timing_cpu.py`, `report_fit_screen_inputs.py` | Register the marked two-step window and source-bound `screen-memory-v1` preparation without occupying the legacy `screen-v4` slot. |
| `submit_target_overlap_operands.py`, `submit_target_dense_overlap_qualification.py` | Bind the fresh recording and subsequent CPU qualification to the marked case window. |
| `fit_wire_preparation.py`, `probe_context_operands.py` | Recheck the released full CP2 structural mirror and its business evidence, then rerun the current CPU wire gate. Old readiness alone cannot certify the new code. |
| `capture_fit_native.py`, `fit_screen_memory.py` | Propagate the marked window to the native screen children and identify the existing second-step memory observer and CUDA OOM witnesses under the new protocol. |
| `run_fit_screen_child.py`, `submit_fit_screen.py` | Build and read the new child slots, validate released dependencies, plan offline, aggregate repetitions and keep case-only results separate from rung verdicts. |
| `U/test_pp4_operand_qualification.py`, `U/test_fit_screen_route.py` | Exercise real CPU autograd and optimizer updates with fake transports, divergent values, hard refusals, staging parity, real receipt readers, offline planning and replicated verdicts. |

**Acceptance results.**

| Item | Result | Observed evidence |
|---|---|---|
| 1. Divergent replay completes; strict refuses; differences diagnosed | **PASS** for replay and raw operands; **PARTIAL** for hash-only state | CP1 and CP2 completed two updates under the pilot and refused the same fault under strict replay. The fixture changed one gradient element by `0.015625`. With a nonzero CP2 peer, maximum relative input difference was `0.125`; the native reduced result was zero, giving `"inf"` for the output. Step-two weight-dependent sends were reported. Numerical distances are unavailable for digest-only leaves. |
| 2. Structural and transport refusals | **PASS** | Wrong group, peer, round, shape, dtype, changed peer bytes, changed wire bytes in the undefined half, early consume and an unconsumed record were each refused. An altered saved-forward KV was also refused. |
| 3. Incomplete work and nonfinite values | **PASS** | Missing iteration, forward, backward or update and injected nonfinite gradient, loss or weight all failed. |
| 4. Receipt isolation and historical rung | **PASS** | The strict release, timed matrix and old fit-screen reader refused pilot evidence. The pilot reader refused wrong purpose, marker, version or missing version and an unreleased qualification. `long_fit_pilot2.json` still reads `unverified`; SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`. |
| 5. Offline plan and fit thresholds | **PASS** on CPU; **NOT RUN** on H800 | Paired output equals the concatenated per-case plans. Each case has two native-off, two native-profiled and eight singleton replay children. CP1 ranks are `[0,1,2,3]`; CP2 ranks are `[0,2,4,7]`. Verdicts are `fit`, `nonfit`, `unverified`. Fit requires every required repetition to fit; a validated capacity exceedance or CUDA OOM is nonfit evidence; missing evidence or a straddle cannot pass. |
| 6. Preserve passing tests | **PASS** for all nine exercised suites | Compared JUnit results by suite and test name: all 334 original nodes retained their original outcome, including all 83 named baseline passes. All 35 added nodes passed. Tests outside these suites were not run. |

**CPU verification.** Python 3.12.13, `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`. Tests ran from private scratch with CUDA hidden, the harness and pinned target on `PYTHONPATH`, and no worktree-first Megatron import. Counts below are passed / failed / errors.

| Suite | Before | After |
|---|---:|---:|
| `test_pp4_operand_qualification` | 11 / 0 / 0 | 40 / 0 / 0 |
| `test_dense_reduction_replay` | 27 / 0 / 0 | 27 / 0 / 0 |
| `test_target_overlap_operands` | 21 / 0 / 0 | 21 / 0 / 0 |
| `test_dataloader_flags` | 20 / 0 / 0 | 20 / 0 / 0 |
| `test_fit_screen_route` | 12 / 3 / 17 | 18 / 3 / 17 |
| `test_fit_screen_inputs` | 17 / 5 / 0 | 17 / 5 / 0 |
| `test_context_operand_refusals` | 8 / 0 / 0 | 8 / 0 / 0 |
| `test_target_dense_timing_matrix` | 189 / 0 / 0 | 189 / 0 / 0 |
| `test_native_backward_probe` | 4 / 0 / 0 | 4 / 0 / 0 |
| **Total** | **309 / 8 / 17** | **344 / 8 / 17** |

The broad pytest command exited **1** both before and after. All eight failures and 17 setup errors predate the edits: the old `screen-v4` argument receipts bind absolute paths under `trace-fidelity-cp2-consolidation`; the existing reader refuses those receipts in this checkout. Its guard was preserved. Intermediate broad runs gave 341 and 343 passes with the same eight failures and 17 errors. The first focused development run exposed a reused fixture output directory (1 passed, 24 failed); after giving each replay its own directory, focused runs gave 25, 25, 26 and 29 passes as coverage grew.

Reproduction from the worktree root in zsh (`pre` was the clean baseline, `accept` the final run; use an unused run label for a new invocation):

```sh
S=/data/ycfeng/tmp/codex-implement/8d951def-4e4c-4b6f-b6e8-030cc7d53246/tmp
source "$S/test-env"
U="$PWD/tests/unit_tests/profiler"
cd "$S"
run=accept
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --basetemp="$S/$run" "$U"/test_{pp4_operand_qualification,dense_reduction_replay,target_overlap_operands,dataloader_flags,fit_screen_route,fit_screen_inputs,context_operand_refusals,target_dense_timing_matrix}.py "$H/test_native_backward_probe.py" --junitxml="$S/$run.xml" > "$S/$run.log" 2>&1
```

The following three planner invocations exited successfully without a platform client:

```sh
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot offlineA > "$S/both.json"
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot offlineA --case dense_te_cp1_s4096_pp4 > "$S/cp1.json"
"$P" -B "$H/submit_fit_screen.py" --plan-only --memory-pilot offlineA --case dense_te_cp2_s4096_pp4 > "$S/cp2.json"
```

The CP2 structural and BF16/Gloo gate also **passed** on CPU. It checked eight historical rank sidecars, 1,536 endpoints and 768 matched transfers covering 25,769,803,776 recorded bytes. The synthetic gate completed 120 native, 120 strict, 120 timed and 120 timing-off rank-steps, 16 native and 16 strict pilot rank-steps, and 40 negative controls. Command from the same scratch environment:

```sh
"$P" -B - <<'PY' > "$S/wire-gate.log" 2>&1
import json, os
from pathlib import Path
from fit_wire_preparation import released_structural_plan, mirror_path, run_gate
from target_timing_cases import get_case
case = get_case('dense_te_cp2_s4096_pp4')
p = released_structural_plan(case)
print(json.dumps(run_gate(case, mirror_path(p), Path(os.environ['S']), p['local_report']), indent=2))
PY
```

`git diff --check` passed. No new rung was published.

**Remaining decision for Claude.** `NativeWorkAudit.gradients`, `weights`, `state_identities` and `returned_loss` retain identities; `initialize` saves the initial checkpoint, not per-step native parameter and optimizer tensors. Thus the current recording supports quantitative comparison of live transport operands, but not every named gradient, post-update weight, optimizer moment, or loss leaf. My recommendation is to accept itemized digest evidence at those boundaries **for memory only**. If element counts and distances are mandatory there too, separately authorize a recorder/storage change before spending on a run. Neither choice qualifies default-kernel numerical work or timing.

**Hardware handoff — commands for Claude, not executed.** Use the final worker-readable checkout and a fresh marker. The two-step native recordings must be made on all ranks with the `348c552` dataloader flag capture: rank 0's sent flags and each rank's effective bits. The November 26 recordings cannot supply them. The route records and CPU-qualifies fresh initial state, RNG, PP receives, reduction operands and CP2 whole wires before launching measurement children. CP2 also needs the existing released full structural host mirror. Keep the pinned runtime, current sources and released inputs available through worker completion.

```sh
# From the final worker-readable worktree, with the site's pinned runtime environment active.
umask 022
H="$PWD/tests/integration/megatron_fidelity"
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
M=mp1127a  # replace with an unused marker
for cp in 1 2; do
  CUDA_VISIBLE_DEVICES='' "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case "dense_te_cp${cp}_s4096_pp4" --fit-preparation --memory-pilot --temporary-directory "/data/ycfeng/tmp/${M}-p${cp}"
done
PYTHONPATH=/data/ycfeng/steptron STEPMIND_BACKEND=rjob /data/ycfeng/tmp/stepmind-env/bin/python -B "$H/submit_fit_screen.py" --memory-pilot "$M" --execute --validator-seconds 1800 --prepare-missing-wire "/data/ycfeng/tmp/${M}-wire"
```

The paired invocation runs both cases and uses the new `long_fit_pilot2_memory_${M}_rung.json` slot. For an individual case instead, add `--case dense_te_cp1_s4096_pp4` or `--case dense_te_cp2_s4096_pp4` to the launcher, with a fresh marker. That produces a case result only. Generic CPU preparation is source-bound and published exclusively; reuse it only if it already validates for the final checkout. The 1,800-second deadline applies to validation, not training.

| Child, one replica each | H800s | CPUs | Host RAM |
|---|---:|---:|---:|
| CP1 recorder or distributed native measurement | 4 | 32 | 256 GB |
| CP2 recorder or distributed native measurement | 8 | 64 | 256 GB |
| Singleton memory replay, either case | 1 | 8 | 256 GB |
| Operand qualifier | 0 | 16 | 64 GB |

For review, start with `MemoryPilot.reduction_lanes`, `MemoryReductionReplay._check_output` and the two-step divergent fixture; then inspect CP round-0 handling, the wire/source bindings and the real-reader refusal tests. Rerun the nine-suite command and both offline plans from the checkout that will be frozen. Only an authorized real run can establish whether these cases fit an H800.
