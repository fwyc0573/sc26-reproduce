**Outcome: partial. The chosen PP4 geometry passes all four stations on CPU fixtures.** Both the world-4 control and the world-8 CP2 case run through the native audit, operand qualifier, strict replay and simulator intake. There is no unsupported fixture operation. This does not release an eight-card run: the first missing real input is a measured CP2 structural capture for this case. A separate compatibility condition also remains open: the two-stage fallback's published CPU readiness predates the changed sources (acceptance 7).

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch `trace-fidelity-cp2-consolidation`, starting HEAD `b45628d`. Scope: `tests/`, `megatron-sim-engine/` and this report in `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. The 2026-11-26 requirements fix TP1, PP4, EP1, 32 layers, sequence 4096, CP1/CP2. The two-stage 32→28 fallback, registry mechanism and price basis are unchanged. No submit, commit, task-record edit or formal publication. The tree was clean at entry; Claude’s concurrent commit `22482ef` changed only `tickets/05-long-cp-fit-and-pilot.md`; this executor did not edit it or make a commit.

| Acceptance | Result | Evidence |
|---|---|---|
| 1. Registration and derivation | PASS | Two distinct frozen cases, cache paths and evidence identities. With four microbatches, each adjacent cut receives once per direction and microbatch: `2 × (PP−1) × CP × 4`. PP4 gives **24/48** receipts per step for CP1/CP2; PP2 stays **8/16**. One BF16 PP transfer is `(4096/CP) × 1 × 4096 × 2` bytes: **32/16 MiB**. |
| 2. Capture audit | PASS on fixtures | Pinned parser, dataset preparation and real GPT/TE meta constructors at all 4+8 ranks: eight layers per stage; interior stages own no dataset or tied embedding. The installed native work auditor records all ranks of the scaled training fixture. Removing the active CP wire interceptor refuses. Generic CP2 readiness cannot authorize operand recording. |
| 3. Operand qualification | PASS | All three cuts in each lane agree separately in both directions, across all 15 steps (360/720 total receipts). The interior FP32 norm uses four local `[1]` inputs. `[2²⁴,1,1,1]` exposes addition order: naive sequential addition loses the units. A single tree per lane must reproduce every completed output on every member across the window. Swapping activation and gradient files, changing one completed scalar or appending an unpaired interior reduction all refuse. |
| 4. Timing matrix | PASS | Four occurrences each of `recv_forward`, `send_forward`, `recv_backward`, `send_backward` per interior stage per step; two directions per endpoint. The published two-stage command bytes and receive counts are unchanged. |
| 5. Engine agreement | PASS | The pinned 1F1B schedule drives both simulations. Adjacent cuts with different but internally consistent extents pass; changing just one endpoint fails and names the conflicting ranks. The analytical backend gets adjacent rank pairs, not a four-rank pipeline group. The CP2 sample reconciles **768** CP transfers / **1,536** endpoints / **24 GiB** with no pending work. |
| 6. Strict interior consumption | PASS | For both interiors of both cases, the production strict observer restores the fixture checkpoint and `compare_work` matches every required initial and step field, including gradients, weights, optimizer, scheduler and RNG. Each interior consumes 120 PP receives over 15 steps. The CP2 strict fixture also reconciles every local send. The non-overlap timed reduction path uses the qualified FP32 tree without cloning unrelated reduction buffers. A separate pinned F/B probe checks original receive objects and autograd gradients on all four stages: `[8,16,16,8]` receives across two steps per lane. |
| 7. Existing tests | FAIL | The isolated two-stage fit suites went from 50 passed to **25 passed, 8 failed, 17 errors**. All 25 affected checks depend on the same stale `screen-v2` readiness. Source verification remains in force; none of those receipts was edited. Broad comparison below. |
| 8. First missing evidence and cost | PASS (refusal observed) | The real wire probe stops at `…/target_dense_te_cp2_s4096_pp4_exchanges_20261126cp2s4096pp4inputs_plan.structural/samples/rank0.json`. The matching structural business receipt is also absent. The structural plan built in memory asks for one node, eight H800, 15 iterations, tracing only the last; wall time is unmeasured. The subsequent two-step CP2 recording would store 48 GiB of logical CP sends alone; strict preload is 3 GiB of CP receives per rank-step. PP adds 768 MiB of logical receives per job-step. These exclude checkpoints, reduction files and filesystem overhead. |

**Changed files.** Paths below are relative to `tests/integration/megatron_fidelity/` unless otherwise specified.

- `target_timing_cases.py`, new `frozen_cases/dense_te_cp1_s4096_pp4.json` and `frozen_cases/dense_te_cp2_s4096_pp4.json`: register both cases through the existing Dense TE builder; derive pipeline neighbors, receipts and one strict sample rank per stage. Each frozen argument list differs from its SHA-bound parent only in PP and the cache path.
- `capture_target_native.py` checks the pinned dataset ownership predicate and absent splits on interiors. `target_work_audit.py` admits only matching topology and active CP recording/replay; it checks the actual tied weight against endpoint ownership. `probe_context_operands.py` uses the registered world and per-stage CP groups for the wire exercise.
- `qualify_target_dense_operands.py` separates the filesystem check (`qualify_capture`) from worker CLI admission. It verifies direction, peer, microbatch, disk tensor, reduction inventory and completed outputs; the new large-group exception is limited to an all-world int32 `[1]` SUM. Non-overlap FP32 tree admission is limited to the pipeline lane's `[1]` SUM.
- `target_dense_fake_work.py`, `target_dense_replay.py`: strict and timed replay consume the qualified tree; timed non-overlap replay retains its existing in-place behavior. `target_dense_timing_matrix.py` counts PP directions from the original stage inventory, including for historical registry objects. `target_timing_release.py` checks the strict receive total for the rank's role.
- `probe_target_dense_replay.py`, `prepare_target_dense_overlap_timing_cpu.py`, `submit_target_overlap_operands.py`: exercise every stage and bind the two-step receive counts into the PP4 CPU readiness check. `probe_target_pipeline_schedule.py` runs the pinned scheduler with registered geometry. `run_fit_screen_child.py` and `report_fit_screen_inputs.py` share the strict rank selection (CP2 PP4: 0, 2, 4, 7); no new fit rung is authorized.
- `megatron-sim-engine/src/core/context_trace.py` keys PP agreement by physical cut, phase and microbatch and rejects duplicate endpoints. `megatron-sim-engine/src/core/simu_engine.py` checks matched endpoints and passes their physical pair to the backend.
- New `tests/unit_tests/profiler/test_pp4_operand_qualification.py` and `test_pp4_simulator_intake.py` exercise the positive and negative fixtures above. New report: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_pp4_qualification.md`. Neither `context_budget.py` nor `analyze_target_dense_q6.py` was edited.

**Verification and reproduction.** Python 3.12.13, pinned target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, no visible CUDA devices. The executor used its authorized private scratch directory (not the checkout root). The worker-readability check required disposable traversable destinations under `tests/` for the aggregate's two small output files; bulk preparation, caches and pytest outputs stayed in scratch.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
TGT=/data/ycfeng/tmp/megatron-target-685fb8b
S=/data/ycfeng/tmp/codex-implement/d68e3fc0-80ae-4f62-a615-7b2e9e522dfc/tmp/pp4
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
U=$W/tests/unit_tests/profiler; H=$W/tests/integration/megatron_fidelity
export SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export TMPDIR=$S XDG_CACHE_HOME=$S/cache PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=$S/pycache
export PYTHONPATH="$TGT:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W:$U"
cd "$S"
check() { "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider "$@"; }
check -q -x "$U/test_pp4_operand_qualification.py"
check -q "$U/test_pp4_simulator_intake.py"
check -q "$U"/{test_context_attention_simulation,test_long_context_cases,test_target_dense_timing_matrix,test_target_timing_cases,test_context_operand_refusals,test_target_overlap_simulation}.py
check -q "$U/test_target_overlap_operands.py::test_overlap_off_registry_and_commands_are_byte_identical_to_head" "$U/test_dense_reduction_replay.py"
check -q "$U/test_fit_screen_inputs.py" "$U/test_fit_screen_route.py"
check -q --continue-on-collection-errors "$U" --ignore="$U/test_context_exchanges.py" --ignore="$U/test_pp4_operand_qualification.py" --ignore="$U/test_pp4_simulator_intake.py"
bash "$S/final/aggregate" 1
bash "$S/final/aggregate" 2
bash "$S/first_gate"
git -C "$W" diff --check
```

Expected: all new and previously passing checks pass; the real missing-evidence probe refuses. Observed: new suites **8 + 2 passed**, adjacent suites **491 passed**, historical registry command comparison and reduction tests **28 passed**. The aggregate commands above each ran `prepare_target_dense_overlap_timing_cpu.prepare(..., fit_preparation=True)` with fresh destinations, including the pinned argument producer, meta constructors, capture seams and Dense replay probe. Then `submit_target_overlap_operands.prepare_plan(..., exchanges=bool(case.context_operands))` returned the 4- or 8-rank plan without executing it. For a rerun, use fresh temporary directories because these CPU writers use exclusive creation. `first_gate` invokes `probe_context_operands.py` at the actual missing structural mirror and expects its nonzero exit. `git diff --check` passed.

To reproduce the aggregate/planner checks without the scratch wrappers, use the environment above. These destinations are temporary; no submission or release is performed:

```bash
PYTHONPATH="$H:$PYTHONPATH" "$P" -B - "$W" "$S" "$TGT" <<'PY'
import os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from target_timing_cases import get_case
from prepare_target_dense_overlap_timing_cpu import prepare
from submit_target_overlap_operands import prepare_plan, validate_control_readiness
w, s, tgt = map(Path, sys.argv[1:]); os.umask(0o022)
for cp in (1, 2):
    case = get_case(f'dense_te_cp{cp}_s4096_pp4')
    with TemporaryDirectory(dir=w/'tests') as output, TemporaryDirectory(dir=s) as scratch:
        root = Path(output); root.chmod(0o755); evidence = case.evidence(root)
        args = evidence['cpu_qualification']
        dest = root/'generic_readiness.json' if cp == 2 else evidence['readiness']
        ready = prepare(case.name, tgt, Path(scratch)/'probes', args, dest, fit_preparation=True)
        if cp == 2:
            try: validate_control_readiness(case, ready, args)
            except ValueError as e: assert 'formal CPU gates required' in str(e)
            else: raise AssertionError('generic readiness accepted for operand recording')
        plan = prepare_plan(case, args, task=root, exchanges=cp == 2)
        print(case.name, ready['replay']['pipeline_receives_by_stage'], plan['gpu'], plan['commands'][0]['steps'])
PY
```

**Broad profiler comparison (same pre-existing test inventory).** Baseline: 1,078 passed, 50 failed, 4 errors, 1 skipped (317.27 s). After: 1,055 passed, 56 failed, 21 errors, 1 skipped (301.94 s). Comparing pytest node IDs, all **23 newly failing/erroring nodes** are in `test_fit_screen_inputs.py` (5) and `test_fit_screen_route.py` (18). No previously failing node disappeared. The isolated fit run shows 25 regressions there because two fit tests were already failing in the mixed baseline process. All four `screen-v2/generic_readiness.json` manifests disagree with the checkout on the same eleven source hashes, including `target_timing_cases.py`, `target_work_audit.py`, `target_dense_replay.py` and `simu_engine.py`. The observed refusal is `CPU argument receipt, frozen configuration or readiness sources changed`. The broad run overlaps the final separation of the timed scalar path; both the 15-step operand suite and two complete aggregate preparations were rerun after that edit. Raw inputs/results are in `$S/{baseline,postfinal,basefit,fitfinal,normfinal,simfinal,adjacent,compat,first_gate}.log` and `$S/final/agg{1,2}.log`.

**Decision for Claude.** The CPU geometry qualifies; the operational fit and price gates remain closed. The first experiment capable of supplying the missing CP2 evidence is the case's own structural capture, followed by the full BF16/Gloo wire gate on a network-capable host. No four-stage recording, GPU fit, transport price or predicted/observed error is available. In the byte fixture, sequence and hidden width are scaled; its model, transport and CUDA RNG slot are CPU substitutes. Full-size shape/count checks use the frozen arguments and real meta constructors, not full-size training. Simulator costs here are structural placeholders. Multiprocess `test_context_exchanges.py` was **NOT_RUN** as instructed.

Before using the fallback, select a new `fit_cpu_paths` revision and publish fresh **versioned** generic CPU preparation for its four cases against the final combined sources. This publishes evidence and changes the active binding, which are reserved to Claude. Do not overwrite `screen-v2` or loosen its hash check. Separately, `fit_case` still refuses both PP4 names as unregistered memory rungs; Claude must select the PP4 fit protocol before treating either geometry as measured. Review the neighbor and scalar matching, stage counts, backend rank pairs and fixture/real gates, then rerun the two new suites and fallback checks. No GPU allocation was requested.
