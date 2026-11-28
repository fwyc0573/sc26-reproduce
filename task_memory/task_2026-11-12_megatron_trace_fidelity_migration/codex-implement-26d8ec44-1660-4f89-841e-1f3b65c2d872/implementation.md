## 1. Assignment and outcome

Registered `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det` as strict numerical qualification counterparts. Their recorder, distributed native controls, CPU operand qualifier, and singleton strict replays all receive `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`. The comparisons of gradients, optimizer state, and updated weights retain their existing exactness requirements. No tolerance or recorded-gradient/updated-weight substitution was added.

The assigned CPU implementation and checks are complete. **All 469 pre-existing test nodes retained their outcome and diagnostic; all 21 new nodes passed.** The changes do not establish that either full-size H800 case fits or replays bitwise across devices.

Working root `W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-deterministic-qual`, branch `cp2-deterministic-qual`, initially clean at `34f6253e4f95d98f82d48585bb7e37fbabbb8cce`. Below, `H=$W/tests/integration/megatron_fidelity` and `U=$W/tests/unit_tests/profiler`. All 36 changed project files are in those two directories. The named requirements, I003, ticket 05, and prior review were read as constraints. No task records, released evidence, existing frozen configurations, simulator or profiler sources were edited. No commits, submissions, cloud-volume operations, or GPU runs were performed.

## 2. Changes and case identity

For `C=1` or `2`, write `N=dense_te_cp${C}_s4096_pp4_det`, `PFX=target_${N}`, and `M=20261126cp${C}s4096pp4det`. The following are the differences from the default sibling:

| Identity | Deterministic case |
|---|---|
| Registry | `name=N`, `attention_deterministic=True`, `requires_attention_readback=True`, `attention_environment='0'`, `worker_environment={'NVTE_ALLOW_NONDETERMINISTIC_ALGO':'0'}`. An ordinary default sibling has no forced environment export and accepts unset or `'1'`. |
| Native and operand evidence | `native_stem=PFX_native_inputs`, `native_marker=Minputs`, `operand_stem=PFX_operand`, `operand_marker=Moperands`. The two-step window adds `_pilot2` to the native and operand markers. Native/checkpoint directories, qualification directories, submissions, reports, and verification filenames therefore differ. |
| Timing and preparation | `timing_stem=prefix=PFX`; `marker=native_timing_marker=Mformal`. Generic preparation is under `H/fit_preparation/N/screen-v4/`. Each window follows its own argument receipt. CP2 additionally has `argument_qualification=PFX_exchange_cpu_Minputs.json` and `operand_readiness=PFX_operand_path_cpu_gates_Minputs.json`. The deterministic pair aggregate is `long_fit_pilot2_det_rung.json`; a single uses `long_fit_pilot2_det_N.json`. |
| Frozen configuration | `configuration=H/frozen_cases/N.json`. In the JSON, `case`, `provenance`, and the value of `--data-cache-path` differ. Cache: `/data/ycfeng/tmp/megatron-core020-dense-te-cp${C}-s4096-pp4-det-cache`. Provenance names the default sibling JSON and binds its SHA-256: CP1 `f6fcd6834d4a3d14dea8eea40c67b2eb424928e81782ddb6ff992adbd373a29f`; CP2 `51510be7b360d0bdc564c5b3148c4da130e3fe81a673480dfdddad54bfed7a9f`. No other training argument differs. |

Both siblings retain the same topology, 32 layers, four pipeline stages, batch configuration, selected ranks, and allocations. The deterministic cases have ordinary strict windows: no memory marker, purpose, or memory receipt version.

Changed files are grouped below by the behavior they implement. Paths are relative to `H` unless prefixed with `U/`.

| Files | Behavior and enforcement |
|---|---|
| `target_timing_cases.py`; **new** `frozen_cases/dense_te_cp1_s4096_pp4_det.json`, `frozen_cases/dense_te_cp2_s4096_pp4_det.json` | `fit_ladder()` derives the applicable cases from registry depth and attention setting. `TimingCase.worker_environment` and `worker_recipe()` supply one explicit export to the worker shell. The default ladder remains 32 then 28 layers. |
| `submit_fit_screen.py`, `run_fit_screen_child.py` | Plan the deterministic pair or a single without a platform client. Both native modes and every strict rank inherit the case environment. `validate_child()` checks the case, recorded native audit, qualification, and replay stage. The existing `capture_fit_native.py` already passes the registered window into native capture. |
| `prepare_target_overlap_cpu.py`, `prepare_target_dense_overlap_timing_cpu.py`, `report_fit_screen_inputs.py` | Carry the environment into parser/constructor preparation and bind the preparation, arguments, and released pilot inputs to the selected case. Offline planning can describe a case before preparation exists; `Workers.prepare()` still validates the actual on-disk inputs before execution. |
| `probe_target_model_constructors.py`, `target_work_audit.py` | `checked_attention()` reads the process environment and global Torch setting; model readback checks every local decoder layer's `core_attention.deterministic`. `observe_model_attention()` checks the constructed stage before the measured loop. `check_qualified_attention()` binds the qualification to the recorded rank settings. A partial rank readback cannot masquerade as historical evidence with no readbacks. |
| `submit_target_overlap_operands.py`, `run_target_overlap_operands.py`, `capture_target_native.py` | Export the setting for the recorder and structural worker. Check the actual recorder environment before launching ranks; check each training stage and publish its setting with the rank summary and audit. Release verifies the recorded settings. |
| `submit_target_dense_overlap_qualification.py`, `qualify_target_dense_operands.py` | Export `0` for the CPU worker. The existing qualification wrapper inherits it. `qualify_capture()` checks the live environment, native case, and hash-bound rank reports against the summaries, then publishes all rank settings in order. |
| `target_dense_fake_work.py` | `run_replay()` checks the live process, qualification, native business, and selected native rank. Strict comparison checks the constructed replay stage and retains the original state comparisons. Timed replay also checks its constructed stage. |
| `context_exchanges.py`, `context_operands.py`, `fit_wire_preparation.py`, `probe_context_operands.py` | Check structural sidecar identity/readback, CP dispatch determinism, and qualification/manifest case. Deterministic CP2 requires its own released structural capture and SHA-bound mirror, followed by its own BF16 wire qualification. A retry may consume its own verified structural release. The marked default pilot retains its historical structural route. |
| `memory_pilot.py` | The version-1 memory header requires default attention. Registry window creation, preparation, CLI planning, and the memory reader refuse deterministic cases. |
| `submit_target_native_timing.py`, `run_target_native_timing.py`, `capture_target_native_timing.py` | Carry case identity through the formal native worker without changing frozen training command lines; enforce the environment and check the observed rank settings. Existing default timing keeps its kernel selection. |
| `submit_target_dense_timing_matrix.py`, `run_target_dense_timing_matrix.py`, `target_dense_timing_matrix.py`, `target_timing_release.py` | Propagate the worker environment and enforce case identity on qualification, native timing references, timed captures, and strict receipts. No formal elapsed bounds or timing release were created for the new cases. |
| `replay_costs.py`, `context_readiness.py` | Bind newly produced replay costs and prices to the case. The worker cost reader refuses a sibling's cost, and a deterministic reader refuses an untagged historical cost. The price reader rejects a foreign case before using its evidence. |
| `U/test_fit_screen_inputs.py`, `U/test_fit_screen_route.py` | Exercise plans, live enforcement, memory-pilot isolation, and both directions of substitution against production readers, including actual file swaps for native business, qualification, and qualification owner. |
| `U/test_pp4_operand_qualification.py`, `U/test_target_overlap_operands.py` | Qualify and replay the scaled two-step fixture on all selected stages; mutate gradient and updated-weight identities and verify refusal. Exercise the real recorder, qualifier, and measurement plan builders and check allocations and shell exports. |
| `U/test_replay_costs.py`, `U/test_target_dense_timing_matrix.py` | Cover bidirectional cost refusal and legacy-cost handling; give the existing CP2 rank-binding fixture the case identities present in real qualified manifests. |

Historical default receipts may omit the attention field that did not exist when they were written. A supplied contradictory readback is refused. Deterministic receipts require environment `'0'`, global Torch determinism off, and `True` on every expected layer; they cannot use that compatibility path.

## 3. Verification

| Acceptance item | Result | Evidence |
|---|---|---|
| 1. Registry, offline planning, worker environment/resources | **PASS** | Python 3.12.13 and launcher Python 3.10.6 produced byte-identical default, pair, CP1-single, and CP2-single plans. Pair equals the two singles. Each case has two `off`, two `nvtx`, and eight singleton strict children. The real plan-builder tests verified `export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` and allocations. All four default cases and 48 default child descriptors matched the baseline planner when supplied the same local preparation paths. |
| 2. Runtime setting and strict replay | **PASS on CPU** | The pinned parser and real meta-device TE constructors succeeded on all 4 CP1 and 8 CP2 ranks. All eight layers per rank reported `True`; environment was `'0'` and Torch global determinism was `False`. Negative tests covered wrong environment and wrong layer readback in both directions. The scaled strict replay detected altered gradient and updated-weight identities. |
| 3. Mutual non-substitution | **PASS on CPU** | Both directions exercised native recording, qualification, preparation/readiness, structural inputs, strict/rank and cost receipts, prices, timed capture, and release readers. Valid sibling inputs were also swapped in their on-disk pilot slots. The separate price-reader suite passed **25/25**. |
| 4. Memory pilot isolation | **PASS** | Both deterministic names were refused at window creation, preparation, planning, and memory reading. No deterministic strict plan contains the memory-purpose header. |
| 5. Regression parity and historical evidence | **PASS for regression and available evidence** | Baseline **444 passed, 8 failed, 17 errors**; final **465 passed, 8 failed, 17 errors**. All 469 original JUnit nodes matched by classname/name, outcome, and failure/error message. No skips, lost nodes, or new failures. The historical nonpassing nodes were 3 failures and 17 errors in `test_fit_screen_route`, and 5 failures in `test_fit_screen_inputs`. Both released short-case native references passed the production reader. The historical CP2 structural mirror's eight JSON sidecar hashes matched release and baseline, and all 1,536 published endpoints validated. Full historical raw-text reinspection was **NOT_RUN to completion**: this worktree lacks the eight `rank*.txt` files. No historical bytes were replaced. |

`long_fit_pilot2.json` still reads `unverified`, SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`. The separate CPU CP2 wire fixture completed native Gloo recording, qualification, and strict transport replay on all eight ranks for two scaled steps. This was fixture evidence, not a substitute for a deterministic H800 structural release.

Verification directory `V=/data/ycfeng/tmp/codex-implement/26d8ec44-1660-4f89-841e-1f3b65c2d872/verification`. The [JUnit comparison](/data/ycfeng/tmp/codex-implement/26d8ec44-1660-4f89-841e-1f3b65c2d872/verification/parity.json) records all 25 historical diagnostics and all 21 new nodes. [Baseline XML](/data/ycfeng/tmp/codex-implement/26d8ec44-1660-4f89-841e-1f3b65c2d872/verification/before.xml) and [final XML](/data/ycfeng/tmp/codex-implement/26d8ec44-1660-4f89-841e-1f3b65c2d872/verification/final.xml) are available separately. Both pytest invocations exited 1 as expected for the historical failures.

The ten-suite command, from scratch with zsh brace expansion, was:

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-deterministic-qual
H=$W/tests/integration/megatron_fidelity; U=$W/tests/unit_tests/profiler
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python; T=/data/ycfeng/tmp/megatron-target-685fb8b
V=/data/ycfeng/tmp/codex-implement/26d8ec44-1660-4f89-841e-1f3b65c2d872/verification
cd "$V"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$T:$H" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TMPDIR="$V/tmp"
# label=before on the unmodified checkout; label=final on the final source
"$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --junitxml="$label.xml" "$U"/test_{pp4_operand_qualification,dense_reduction_replay,target_overlap_operands,dataloader_flags,fit_screen_route,fit_screen_inputs,context_operand_refusals,target_dense_timing_matrix,replay_costs}.py "$H/test_native_backward_probe.py" > "$label.log" 2>&1
"$P" -B parity.py final
```

Additional checks executed from `V`:

```sh
zsh plans.zsh                       # both interpreters, all four plan variants, baseline descriptor comparison
"$P" -B short_releases.py             # production released_native_reference: CP1 and CP2 both passed
SIMULATOR_HARDWARE_TYPE=H800_SXM "$P" -B -m pytest --noconftest --import-mode=importlib -q -p no:cacheprovider --junitxml=price-sxm.xml "$U/test_context_readiness.py"
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 OMP_NUM_THREADS=1 MASTER_ADDR=127.0.0.1
# Successful all-rank argument/constructor invocations (CP2 used CUDA_DEVICE_MAX_CONNECTIONS=1)
for cp in 1 2; do
  argtmp=$V/cp1-args; if [ "$cp" = 2 ]; then argtmp=$V/cp2-args2; export CUDA_DEVICE_MAX_CONNECTIONS=1; fi
  "$P" -B "$H/prepare_target_overlap_cpu.py" --case "dense_te_cp${cp}_s4096_pp4_det" --temporary-directory "$argtmp" --output "$V/cp${cp}-args.json"
  "$P" -B "$H/probe_target_model_constructors.py" --fit-readback --target-source "$T" --ready-report "$V/cp${cp}-args.json" --world-size "$((4*cp))" --temporary-directory "$V/tmp" --output "$V/cp${cp}-constructors.json"
done
"$P" -B "$H/probe_target_capture.py" --target-source "$T" --output "$V/capture-seams.json"
for cp in 1 2; do "$P" -B "$H/probe_target_dense_replay.py" --target-source "$T" --directory "$V/replay-cp$cp" --case "dense_te_cp${cp}_s4096_pp4_det" --output "$V/replay-cp$cp.json"; done
PYTHONPATH="$T:$H:$W/megatron-sim-engine" "$P" -B wire_fixture.py
```

The capture fixture passed all 16 cells; the dense state-replay probes passed stages 0–3 for each case. The first CP2 argument probe lacked `CUDA_DEVICE_MAX_CONNECTIONS=1`; it succeeded with the required setting. The additional price suite initially lacked a usable simulator hardware selection; the exact supported CPU simulator setting `H800_SXM` produced 25 passes. Use fresh scratch output names when repeating the exclusive-write probes. `git diff --check` passed; all changed files are worker-readable.

## 4. Remaining work for Claude: H800 runbook

Generate worker-readable preparation **after** review, in the checkout the workers will mount. Keep that checkout and the pinned target unchanged from preparation through release. The private verification outputs above are not production readiness receipts. The case-specific preparation, structural, recording, qualification, measurement, and aggregate slots must be available for exclusive publication. The worker environment needs the pinned image/runtime, the shared checkout and target, and the existing `/mnt/codesign-exp` mount.

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/cp2-deterministic-qual
H=$W/tests/integration/megatron_fidelity
T=/data/ycfeng/tmp/megatron-target-685fb8b
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
L=/data/ycfeng/tmp/stepmind-env/bin/python
umask 022
R=/data/ycfeng/tmp/det-pp4-$(date +%s)
mkdir -m 755 "$R"
(
  export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
  export TMPDIR="$R" OMP_NUM_THREADS=1 MASTER_ADDR=127.0.0.1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$T:$H"
  for cp in 1 2; do
    name="dense_te_cp${cp}_s4096_pp4_det"
    "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case "$name" --fit-preparation --temporary-directory "$R/prep-cp$cp" || exit 1
    "$P" -B "$H/report_fit_screen_inputs.py" --case "$name" || exit 1
  done
) || exit 1

export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/data/ycfeng/steptron:$H"
cd /data/ycfeng
"$L" -B "$H/submit_fit_screen.py" --plan-only --deterministic-attention
"$L" -B "$H/submit_fit_screen.py" --execute --deterministic-attention --prepare-missing-wire "$R/wire" --validator-seconds 1800
```

To run independently, replace `--deterministic-attention` in the last two commands with `--case dense_te_cp1_s4096_pp4_det` or `--case dense_te_cp2_s4096_pp4_det`. Choose the pair **or** the singles; they share the same per-case exclusive slots. The validator deadline applies to post-run validation, not training.

| Child | Count | CP1 GPU / CPU / GB RAM | CP2 GPU / CPU / GB RAM |
|---|---:|---:|---:|
| Upstream full structural capture, when missing | CP2 only, once | — | 8 / 64 / 256 |
| Strict-window native operand recorder | 1 per case | 4 / 32 / 256 | 8 / 64 / 256 |
| CPU operand qualifier | 1 per case | 0 / 16 / 64 | 0 / 16 / 64 |
| Native `off` and profiled `nvtx` | 2 repetitions of each per case | 4 / 32 / 256 | 8 / 64 / 256 |
| Singleton `strict` | 2 repetitions × 4 ranks per case | 1 / 8 / 256; ranks `[0,1,2,3]` | 1 / 8 / 256; ranks `[0,2,4,7]` |

`--prepare-missing-wire` obtains CP2's **own** 15-step structural capture, tracing the final step without recording a 15-step operand store. It verifies the released owner, business, and rank JSON/TXT hashes and runs the host CPU Gloo gate before allowing the two-step recorder. CP1 has no CP wire prerequisite. The historical default structural mirror must not be copied into the deterministic slots.

## 5. Review handoff

Review `target_timing_cases.worker_recipe`, `probe_target_model_constructors.check_qualified_attention`, `qualify_target_dense_operands.qualify_capture`, `target_dense_fake_work.run_replay`, and `fit_wire_preparation.check_wire_proof` together: they connect the declared case, the executable child environment, the actual observed modules, and the evidence readers. For a quick CPU review run `zsh "$V/plans.zsh"`; for full parity rerun `zsh "$V/check.zsh" final` and then `(cd "$V" && "$P" -B parity.py final)`.

**Not run:** a real deterministic CP2 structural release, full-size distributed H800 training, or full-size singleton H800 replay. The one-card `i003probe02` result supports the attention choice; it does not establish multi-rank repeatability, available device memory, CP exchange behavior on H800, or fit of the profiled children. The next decision is whether to authorize the strict screen above. Its result is numerical/fit evidence for these new case identities only, not a timing release or price for their default siblings.
