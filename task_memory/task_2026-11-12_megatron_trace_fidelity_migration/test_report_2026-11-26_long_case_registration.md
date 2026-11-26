# Long CP registration and CPU run-path check — 2026-11-26

**Partial: the two 32-layer, sequence-4096 cases are registered, CPU-constructible and isolated from all short-case evidence. Neither is cleared to run a timed matrix.** Ticket 05 criterion 1 passes. For criterion 2 the existing general-purpose paths accept the new identities or refuse the specific missing input; the public observer, recording-report and fit-window interfaces still cannot express all the requested runs. Those are category 3 decisions for Claude. A missing pilot bound is not an estimate of zero.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`W` below). Write scope used: `tests/integration/megatron_fidelity` (`H`), `tests/unit_tests/profiler` (`U`), and this new report only under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration` (`D`). Read ticket 05, the 2026-11-26 requirements decision, plan and review `d682dd8d` F005. No applicable repo AGENTS.md/CLAUDE.md was found. Intake `f07de45` was clean; during the work HEAD advanced externally to `875982c` (progress and ticket 05 only). Its fit estimate does not authorize changing the case to 28 layers. No Git mutation, task-record update, sibling checkout write, GPU run, submission, cloud-volume read, native acceptance analysis, price, or allocation bound was part of this change.

## What was verified about the shape

| Frozen case | World / TP / PP / EP / CP | Tokens per CP rank | CP sends + receives per rank, per optimizer step | Bytes per transfer |
|---|---|---:|---:|---:|
| `dense_te_cp2_s4096` | 4 / 1 / 2 / 1 / 2 | 2,048 | 192 + 192 | 33,554,432 |
| `dense_te_cp2` (control) | 4 / 1 / 2 / 1 / 2 | 128 | 192 + 192 | 2,097,152 |
| `dense_te_cp1_s4096` | 2 / 1 / 2 / 1 / 1 | 4,096 | 0 + 0 | N/A |

The two new ordered training argv lists differ from their respective parents in **three values only**: `--seq-length 256 → 4096`, `--max-position-embeddings 2048 → 4096`, and `--data-cache-path` to `/data/ycfeng/tmp/megatron-core020-dense-te-cp{1,2}-s4096-cache` respectively. Optimizer, tokenizer, vocabulary, schedule and transport are unchanged. Both retain microbatch 1, global batch 4, DP1, BF16 causal TE attention, 32 layers, hidden 4096, FFN 16384, 32 heads. The pinned parser resolved CP2 to `p2p`, 32 query groups, 128 KV channels. Meta constructors built 16 TE layers on each logical rank: stage 0 now has 3,448,569,856 parameters (short: 3,440,181,248), stage 1 still 3,431,800,832. The extra 8,388,608 are `(4096−2048) × 4096` learned position weights on the embedding stage. Meta construction is not a memory fit or backend measurement.

`context_operands.protocol(case).expected` enumerated every endpoint on all four ranks. At DP1 there are `4 / 1 = 4` microbatches and `32 / 2 = 16` layer invocations per stage. One forward KV round and two backward rounds (KV, dKV) give `4 × 16 × 3 = 192` sends and the same number of receives. Each long block is `2 (K,V) × 1 × (4096/2) × 32 × 128 × 2 (BF16)` bytes. That is **6 GiB of receives per rank-step**, separate from sends, and **768 transfers / 25,769,803,776 sent bytes / 1,536 endpoints** across the world per step. The independent reduced four-rank qualification changes layers, microbatches and payload: the real BF16 files give 3 sends + 3 receives of 32 bytes per rank-step. This distinguishes derived counts from a function that always returns 192. Geometry is not measured throughput or a device-allocation bound. CP1 retains its ordinary PP and reduction operands.

New native/operand/timing stems contain the complete case name. Markers are `20261126cp{1,2}s4096{inputs,operands,formal}`; neither case has a released timing marker. The CP2 pilot shares only its **own** base CPU arguments/readiness; its recording, qualification, owners and directories are separated by `_pilotN`. The released-short CP1 timing retry still uses the `20261125cp1formal` native inputs with replay marker `20261126cp1formal4`.

| Config file | SHA-256 |
|---|---|
| `dense_te_cp1.json` (unchanged) | `a5fb48f55ebb9b8b9f99d397ca5248fdd4df6313ab9770052f9477427e21235e` |
| `dense_te_cp1_s4096.json` (new) | `74ca4f96247a5bebf230624ff1ad02c21366e433a23ca696b2120b475476308e` |
| `dense_te_cp2.json` (unchanged) | `28a78d823f1f9dd2eeb65d8b77afaf28d06ecb78f2d789f0ca16fa9be177c0ac` |
| `dense_te_cp2_s4096.json` (new) | `c047f3a56755734993a9df98253fbefdc5b0918235548c606fea81f969075e87` |

## Paths inspected, decisions and blockers

**1** means the case already supplies the needed information: a local defect was fixed or the existing path already resolved. **2** means a specific measurement/receipt is absent; it must be collected, not copied from 256. **3** means the missing selector, interface, policy or data contract cannot be added under this assignment. Several routes cross more than one boundary.

| Route | Class | Finding and behavior |
|---|---|---|
| Registry → CPU preparation, dataset and TE constructors | 1 | `dense_te_case`, `training_arguments`, `prepare_target_overlap_cpu`, `probe_target_model_constructors` resolve both cases. CP2 requires `CUDA_DEVICE_MAX_CONNECTIONS=1` even in the pinned CPU prepare-only parser. Existing runtime/config/source and worker-readability checks still apply. |
| Structural native capture → structural readiness | 1, 2 | `submit_target_overlap_operands --exchanges`, `capture_target_native` and `context_exchanges.inspect_capture` derive the topology, invocations and payload. `probe_context_operands` now identifies the case from the rank-0 sidecar, validates every rank's JSON/raw trace and hashes against the case's structural business receipt, and checks counts/bytes against the endpoint iterator. Missing long case: the actual CP2 all-rank structural reports and raw traces from the final traced step, with matching capture receipt. Direct Gloo posts, a short capture, and structural-only operands cannot masquerade as batched TE operand evidence. CP1 has no CP structural exchange to qualify. |
| CPU readiness → native recording → operand qualification and release | 1, 2 | `submit_target_overlap_operands.prepare_plan` requires the fresh all-rank CPU preparation and the named case-bound readiness. The generic readiness producer checks capture seams, constructors and state replay; it does **not** assemble the additional `context_operand_gates` proof. The short CP2 aggregate was a separate receipt. After long structural capture, run the actual wire/replay/refusal gates and bind the matching source manifest in the existing aggregate format. Do not just set the strategy field. Automating this as a new public producer would be 3. `run_target_overlap_operands.inspect_rank`, `qualify_target_dense_operands`, and the qualification submit/worker/release use the case's signed-off input identity, directory, frozen args and rank/step coverage. Dense TE submission and matrix admission now check that each released owner names the requested case; CP1 has no CP manifest to catch a foreign release owner. A fresh native operand recording, release verification and CPU qualification are needed for each case. |
| Strict replay, timed replay, work audit, per-command cost | 1, 2 | `target_dense_fake_work`, `target_work_audit`, `ContextOperands`/`ReplayOperands`, `context_operands.binding/qualify/admit/require_release/rank_binding` use the registered protocol and qualified init, PP, reductions and rank audits. CP2 preloads the real receives before compute; CP1 does not enter that path. `run_target_dense_timing_matrix.run_commands` now requires per-command child/worker cost when `context_operands` is registered, matching its outer worker and child. A mismatched child refuses. No long blocks, released manifests or exact strict witnesses exist. Synthetic CPU dispatch is not evidence that full long preload fits. |
| Native timing, replay matrix planning, release and Q6 consumption | 1, 2 | The native off/NVTX worker gets the exact frozen argv, 3 repetitions per mode, world size from the case; the case identity is on each command row. Do not pass a structural or audit option to the formal timing worker. `source_paths`/`prerequisites` now identify missing recordings/releases/readiness. `prepare_matrix` previously supplied a native timing reference for the old CP1 retry and CP operand path, but not a new CP1; `MatrixRelease.matrix` unconditionally consumes that reference. The fresh Dense TE branch now requires its **own** released off/NVTX plan, submission, verified business digest and evidence. Old retry handling has priority. `unit_contract` separately refuses the missing **per-rank, per-unit** allocation estimate (strict and rep0/1/2): ticket 05 must observe allocation startup through publication, including cold children, input checks/preload and profile finalization. The existing 120−15 = 105 minute cap, dependency/replacement rules, 5+10 steps and 3 repetitions did not change. If a measured unit exceeds the cap, splitting it is a separate policy decision (3). Do not open formal native acceptance to produce a pilot bound. |
| Marker-free observer → landmarks/intervals | 2, 3 | Mode validation and `attention_elapsed_plan.read_plan` share the existing rules check. A long CP2 request refuses for missing resolved TE backend, layout, connection setting and rank-specific diagnostic launch ledgers. CP1 refuses because there is no CP operand protocol. `create_plan(window, ledger_receipt)` and its CLI have a single frozen `attention_elapsed_rules.json`, containing the short case, hardware, resolved layout, connection setting, rank/ordinal coverage, launch schedules and hashed ledgers. Supplying new ranks or substituting a long name does not create those measurements. Add a case-selected, measured rules/ledger registration only after defining the independent pilot; decide separately whether CP1 needs an observer of its own. The CP observer cannot be enabled for CP1 by renaming it. |
| Residual and bookkeeping attribution | 1, 2 | The old short-case name in `context_budget.read_profile` became an opt-in in the existing `residual_policies` mapping. Only the historical CP2 diagnostic selects it; native/fake formal residual policies remain `None`. Its schedule-source pins and `target_dense_residuals.diagnostic_bookkeeping` still check exact schedule gaps/launch ancestry. There are witnesses for ranks 0 and 3 only; unexplained residuals at 1/2 still refuse. Every long CP2 rank refuses for its own missing measured witness; CP1 has no CP diagnostic registration. Measure schedule-gap, thread/launch ancestry and rank/phase coverage on the independent profile before extending attribution. Synthetic fixture behavior is unchanged. |
| I/O intervals and timing-off writer inventory | 1, 2, 3 | `_report_recording(case)` reads only that case's native timing-off audited writer inventory, qualified operands and released owner. No such long recording exists. `--pilot DIR` reads its plan's case/slots then requires matching landmarks/ledgers; it is not a generic writer reader. Public `--recording` has **no case or evidence argument**. It still reports the short CP2 recording, with byte-identical output. Authorize a case or released-evidence selector (e.g. `--recording [CASE]` retaining the existing default). Missing CP1 CP-writer intervals are inapplicable, not zero-duration CP measurement. |
| Shortened fit/pilot windows | 1, 2, 3 | CP2 already isolates a shortened `operand_window`, its CPU wire qualification and strict replay. A pilot cannot occupy formal slots or authorize ordinary timing; explicitly separate report-only diagnostic modes have their own gates. CP1 lacks this CP-only facility and now says so at entry. Native formal off/NVTX also requires full windows **and already-qualified operands**, so it cannot be the cheap pre-store fit screen for either degree. Authorize a separately identified fit runner/receipt for two native iterations off and profiled and two strict iterations with real inputs, selected ranks, second-iteration allocated/reserved/board peaks; include CP1 pilot identity/qualification without weakening its 15-step formal release. Simply shortening `--train-iters` would either fail validation or silently lose separation. Actual fit and full-mode allowance are unmeasured. |
| Structural simulator → placement, late-peer screen, formal price | 1, 2, 3 | `analyze_target_dense_q6.bind_structural_sample`, the simulator context spec and `simulate_trace_step` consume case topology/arguments. Formal analysis through `submit_target_dense_q6_analysis`/`target_timing_release` still needs released, matched inputs and an independent budget. `study_cp2_placement`/`cp2_placement_inputs` are historical report-only readers, not a formal worker: ordinal 1, ranks 0/3, 12 marker-free launches per rank and 16 invocations are baked into that study. `probe_context_budget.gate` is a short diagnostic/fixture. `late_peer_plan.design` supports an explicit spec; the shipped spec is the short case. Do not extrapolate placement, rank coverage or the short peer/lane result. Ticket 05 needs measurements at 32 MiB on the actual stage pairs (isolated and simultaneous), plus independent rank/phase and controlled profiles. A 32 MiB all-reduce row is not point-to-point evidence. The current v5 GPU-active-union producer is refused by the formal elapsed reader; changing that contract is a later acceptance item, not a registration fix. No simulator price or native acceptance sample was used here. |

## Evidence paths and negative controls

- `trace-fidelity-context-parallel` is the recorded absolute source of the short CP1 argument, readiness, native and qualification owner freezes. The short CP2 exchange preparation/structural source names `trace-fidelity-cp2-exchanges`; the actual historical rank JSON/TXT mirror used read-only was `/data/ycfeng/tmp/cp2-gpu-20261125`.
- Short CP2 operand business/manifest, frozen config and readiness must use `trace-fidelity-cp2-simulator`. The new tests bind the **original** short config there when admitting it, then present those unchanged receipts in the long slots under scratch. Using the consolidation copy as the positive short source refuses despite identical bytes. There was no path rewriting, rehash-as-admission or checkout modification. The new cases' CPU preparation, if released, binds this worktree; neither sibling can supply it.
- Short CP2 actual qualification SHA `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`; sealed manifest `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`. The recorded strict reports still pass on four ranks, 15 steps, 60 PP receives per rank, 18 exact fields per step. The short CP1 operand prerequisites likewise still pass at their original path. Reusing short CPU arguments, readiness, native owner/business, or CP2 wire release/manifest under new filenames refused. `ReplayOperands.replay(..., timed=True, device='cpu')` rejected the foreign CP2 evidence on **all four** ranks before preload. Positive scaled qualification reused `test_context_operand_refusals.small_world_qualification` without allocating long blocks.
- The prior I/O report documents an additional historical-instrument pin (`033893b`) for **pilot** landmark readback. This assignment reran the actual released timing-off writer reader through the canonical imports, not the historical pilot overlay. A missing measured ledger/plan is not repaired by pointing the long case at `trace-fidelity-cp2-budgets`.
- Both ordinary long operand planners read the real scratch argument qualifications and specifically refused the missing aggregate CPU readiness. The CP2 structural planner reached worker source readability and refused `.../tmp/cp2-retry/arguments.json` because a private scratch ancestor is not traversable. Keep that guard: produce a fresh receipt at the registered worker-readable location before a real plan. The frozen long case files themselves pass `verify_readable`. No receipt was published to evade the restriction.

## Changed files

All paths below are relative to `H` unless prefixed with `U` or `D` as defined above. No published artifact, short frozen configuration or existing task record was edited by this assignment.

| File(s) | Change to review |
|---|---|
| `target_timing_cases.py`; **new** `frozen_cases/dense_te_cp1_s4096.json`, `frozen_cases/dense_te_cp2_s4096.json` | Register distinct cases/paths/markers and frozen argv with parent checksums. Use the existing CP operand strategy only for CP2. `operand_window` explains the CP1 refusal. Only short registry metadata delta is `residual_policies['diagnostic']` for the already-existing short CP2 witness. |
| `target_dense_timing_matrix.py` | `require_context_evidence`, `prerequisites`, `released_native_reference`, `unit_contract`, `_matrix_prerequisites`: case-specific missing evidence, owner check, fresh CP1 native-reference branch. No change to registered bounds or caps. |
| `submit_target_overlap_operands.py`; `submit_target_dense_overlap_qualification.py` | `prepare_plan`: reject unsupported windows and identify missing argument/readiness/native records; verify the released native owner's case. |
| `probe_context_operands.py` | `main`, `match_structural_rows`, `worker`, `host_cost`: use measured capture identity, verify raw hashes, derive expected per-endpoint inventories and report actual counts. The public CLI and output format are unchanged. |
| `context_budget.py`; `context_budget_protocol.py`; `attention_elapsed_plan.py` | `read_profile`, `validate_replay_mode`, `observer_rules`/`read_plan`: isolate the short measured witness and identify unsupported protocols or missing observer measurements. Single registered rules file and original gate validation remain. |
| `report_context_io_intervals.py`; `run_target_dense_timing_matrix.py` | `_report_recording` selects registered evidence internally; `run_commands` uses the CP capability for per-command cost. |
| **New** `U/test_long_context_cases.py` | Nine tests covering three-value argv diff, unique inputs/paths, native and per-rank command construction, geometry/real reduced blocks, released short evidence and missing prerequisites/windows. |
| `U/test_context_exchanges.py`; `U/test_replay_costs.py` | Add foreign-structural and direct-vs-batched controls to an existing host-Gloo test; add three worker cases for long CP2 good/bad child and long CP1 without a CP child. |
| **New** `D/test_report_2026-11-26_long_case_registration.md` | This handoff. |

## Verification and reproduction

Host CPU, pinned Python **3.12.13**, target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. Launched pytest from private scratch, not the checkout. `S` below contains the actual small shell wrappers/logs; the following gives their environment and command expansion so a different scratch directory can be used. For a rerun of probes that create outputs exclusively, use **fresh** output directories. Do not reuse scratch qualifiers in a worker submission.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/codex-implement/e805e8e3-ac12-4637-8b52-8c591c7fdde7/tmp
H=$W/tests/integration/megatron_fidelity
U=$W/tests/unit_tests/profiler
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
T=/data/ycfeng/tmp/megatron-target-685fb8b
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2 MASTER_ADDR=127.0.0.1
export PYTHONPATH=$T:$H:$U:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W
export XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/mpl TORCH_HOME=$S/torch TRITON_CACHE_DIR=$S/triton NUMBA_CACHE_DIR=$S/numba
# In each `check` invocation: argument 1 is a scratch label; following arguments are U-relative.
check() (
  export TMPDIR=$S/$1; shift; mkdir -p "$TMPDIR"; cd "$TMPDIR" || exit 1; umask 022
  files=(); for f in "$@"; do files+=("$U/$f"); done
  "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "${files[@]}"
)
# These `bash "$S/check"` invocations implement the function above exactly.
bash "$S/check" operands test_context_operand_refusals.py
bash "$S/check" placement test_cp2_placement.py
bash "$S/check" exchanges-confirmed test_context_exchanges.py
bash "$S/check" intervals test_context_io_intervals.py
bash "$S/check" workers-final test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/check" matrix-release test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/check" long-confirmed test_long_context_cases.py
# Combined reruns after refining the refusal diagnostics:
bash "$S/check" reviewed test_long_context_cases.py test_context_io_intervals.py test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/check" gates-final test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py test_long_context_cases.py
```

| CPU suite | Expected at intake | Observed (unique test cases) |
|---|---:|---|
| Operand refusals | 8 | PASS 8 |
| Placement | 7 | PASS 7 |
| I/O intervals | 13 | PASS 13 |
| Context exchanges including actual Gloo subprocesses on the host | 15 | PASS 15; assertions added to an existing test |
| Replay cost, optimizer/MoE/tensor identity work audit, attention landmarks | 49 | PASS 49 before the new parameters; PASS 52 after adding 3 worker cases |
| Dense timing matrix, overlap operands, registry | 406 | PASS 406 |
| New long registration/refusal suite | 0 | PASS 9 |

**510 distinct tests passed**. The combined `reviewed` rerun passed 74 (9+13+52); the final `gates-final` rerun passed 415 (406+9). Repeats are not additional coverage counts. One early test incorrectly assumed every unrelated frozen model had `--data-cache-path` (7 passed / 2 failed); it now verifies that neither long cache value occurs in any other frozen argv. One early host-Gloo assertion expected a **direct** `isend` fixture to qualify as batched (14 passed / 1 failed). The structural layer correctly accepts its 12 transfers/384 bytes; the CP operand reader correctly refuses its primitive and the long reader refuses its case. Updated the negative control, not the transport guard.

Other executed commands (same environment; `. "$S/env" LABEL` sets the exports above and `cd`s to a fresh `$S/LABEL`):

```bash
bash "$S/prepare" 1
bash "$S/prepare" 2                         # EXPECTED REFUSAL in pinned target with connection setting unset
CUDA_DEVICE_MAX_CONNECTIONS=1 bash "$S/prepare-retry" 2
# The prepare wrappers ran the following for N=1,2 (world 2*N):
# "$P" -B "$H/prepare_target_overlap_cpu.py" --case "dense_te_cp${N}_s4096" --temporary-directory "$TMPDIR/prepared" --output "$TMPDIR/arguments.json"
# "$P" -B "$H/probe_target_model_constructors.py" --target-source "$T" --ready-report "$TMPDIR/arguments.json" --world-size "$((2*N))" --temporary-directory "$TMPDIR" --output "$TMPDIR/constructors.json"
bash -c '. "$1/env" planners; "$P" -B "$S/check_planners.py" "$S"' _ "$S"
bash -c '. "$1/env" history; "$P" -B "$S/history.py"' _ "$S"
bash "$S/probe-final"   # OMP_NUM_THREADS=1; "$P" -B "$H/probe_context_operands.py" --directory "$TMPDIR/wire" --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125
# Historical writer and current writer, respectively; canonical modules bind the short manifest.
B=${W%/*}/trace-fidelity-cp2-simulator
(cd "$S/recording" && PYTHONPATH="$T:$B/tests/integration/megatron_fidelity:$B/megatron-sim-engine:$H" "$P" -B -m report_context_io_intervals --recording > writers.txt)
(cd "$S/writer-current" && PYTHONPATH="$T:$B/tests/integration/megatron_fidelity:$B/megatron-sim-engine:$H" "$P" -B -c 'import runpy,sys; script=sys.argv.pop(1); runpy.run_path(script,run_name="__main__")' "$H/report_context_io_intervals.py" --recording > writers.txt)
cmp "$S/recording/writers.txt" "$S/writer-current/writers.txt"
git -C "$W" diff --name-only f07de45 -- 'task_memory/**/*.json' 'task_memory/**/*.jsonl*' 'tests/integration/megatron_fidelity/frozen_cases/dense_te_cp?.json'
git -C "$W" diff --check
```

- **PASS:** both all-rank argument preparations and both sets of actual TE meta constructors with the required environment; no GPU used. `check_planners.py` fed each real scratch argument receipt to the ordinary planner, and the CP2 one to the structural planner; the expected missing aggregate/readability refusals occurred as described above.
- **PASS:** `history.py` loaded `target_timing_cases.py` at `f07de45` via `git show`; all short case fields except the explicit CP2 diagnostic key, frozen argv, evidence and directory identities, every ordinary per-rank command row, and all registered replay policies compared equal. The unchanged `rank_commands` and `expected_counts` function bodies were also compared to intake by AST. The published-artifact diff produced no paths. `cmp` returned 0 for all **60** historical writer rows. The strict receipt check is in `test_target_dense_timing_matrix.py::test_released_cp2_strict_content_only`.
- **PASS:** the full short structural probe on the actual JSON/raw trace mirror reproduced 4 ranks, 768 transfers, **1,610,612,736 bytes** and 1,536 endpoint rows. With scaled real BF16/Gloo it completed 60 rank-steps each of native, strict, timing-on and timing-off replay, 8 each of pilot native and strict, 11,520 stored blocks, and **40** fault refusals. Its fixture stopwatch is not a pricing or allocation input. The CPU fixture is distinct from the two new full-sized training jobs.

The complete generic readiness producer was also executed in scratch (not just inspected):

```bash
bash -c '. "$1/env" aggregate1; "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case dense_te_cp1_s4096 --target-source "$T" --temporary-directory "$TMPDIR/prep" --native-cpu-output "$TMPDIR/arguments.json" --output "$TMPDIR/readiness.json"' _ "$S"
CUDA_DEVICE_MAX_CONNECTIONS=1 bash -c '. "$1/env" aggregate2; "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case dense_te_cp2_s4096 --target-source "$T" --temporary-directory "$TMPDIR/prep" --native-cpu-output "$TMPDIR/arguments.json" --output "$TMPDIR/readiness.json"' _ "$S"
```

**PASS child checks; EXPECTED REFUSAL / no aggregate published (both exit 1).** Inspected `arguments.json`, `prep/model-constructors.json`, `prep/capture-seams.json` and `prep/dense-replay.json`: `passed` and `execution_completed` true throughout, all 2/4 constructors, 16 capture seam cases and 2 Dense replay fixture cases per job. `source_manifest → verify_readable` then refused `Worker source has a non-traversable parent: .../aggregate{1,2}/arguments.json`. No `readiness.json` exists at either output. The operational remedy is to authorize the **new** arguments at their worker-readable registered paths, not to make private scratch traversable or remove the check. CP2 additionally needs its shape-specific structural/wire proof; the generic aggregate cannot provide it.

## Acceptance and handoff for Claude

| Acceptance | Verdict |
|---|---|
| New registrations, private identities/caches, exact frozen argv, derived geometry | **PASS**, including real target all-rank CPU preparation/meta construction. |
| Historical receipts refuse the new names; short behavior and published evidence preserved | **PASS** on released operands, short reader hashes/content, registry/command comparison, 60 identical writer rows and the full matrix tests. Short CP2 bookkeeping selection was made explicit; its evidence and attribution rule did not change. |
| Every real path resolves end to end for both names | **PARTIAL / not runnable end to end.** Category 1 fixes and explicit refusal checks pass. Category 2 inputs are absent; category 3 interfaces cannot select the required new evidence or fit window. The generic CPU aggregate writer also needs a worker-readable arguments destination outside private scratch. |
| Required CPU regressions incl. host Gloo | **PASS**, 510 distinct tests, counts above. |
| GPU fit, long structural/operand recording, diagnostic ledger, operational elapsed, contention/link, price/spending or native acceptance | **NOT_RUN**, deliberately. No successful timing, budget or fit claim follows from this work. |

Review the frozen files and identity split first, then the CP1 native-reference branch, structural JSON/TXT/receipt join, diagnostic selection and early refusals. Rerun the pytest groups above on the host and the scaled structural probe against its original short capture if reviewing the structural change. Retain the short canonical checkouts for their historical positive controls. Authorize a fit-only identity and CP1 window/receipt plus a case-selectable observer/recording report before attempting the two-case pilot. Only an independent measured pilot can supply the per-rank/per-unit bounds, backend/connection/launch and topology evidence. If measured fit requires resizing, preserve the 32-layer pair and register separately named symmetric cases. The private test payloads were removed after verification; 5.8 MiB of scratch commands, logs and small preparation evidence remained. No publication, commit or task acceptance was performed.
