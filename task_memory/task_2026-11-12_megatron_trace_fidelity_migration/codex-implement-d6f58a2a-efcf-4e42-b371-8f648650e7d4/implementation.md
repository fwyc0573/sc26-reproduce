**The formal `dense_te_cp2` recording plan is ready for review.** The unchanged submitter accepted the refreshed CPU evidence and produced a 15-step, four-H800, timing-off plan in [scratch](/data/ycfeng/tmp/codex-implement/d6f58a2a-efcf-4e42-b371-8f648650e7d4/formal-plan.json). All 12 recorded commands were rerun. The original pilot command now refuses its already-published marker; that exit is recorded separately from the successful fresh-path pilot check. No GPU, platform client, submission, cloud-volume access, or commit was used.

**Scope and changes.** The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, branch `trace-fidelity-cp2-simulator`, HEAD `701b0ee065e9e15fbd248f2aa745cce586d088ea`. The only project files I changed were:

- [cp2_operand_path_cpu_gates_20261125.json](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/cp2_operand_path_cpu_gates_20261125.json:51): regenerated in place on November 26, 2026. The command strings, check names, expectations, and source/input inventories are unchanged. I rehashed all 39 sources, 19 inputs, and 21 fixture outputs. Eight source digests changed: the seven files named in the brief and the edited probe. One input digest changed: the existing ticket 03 document. No analysis or budget file was added to the evidence inventory. I also corrected the writer-memory explanation: the merged FP32 hasher scans blocks without cloning an entire gradient for normalization; this CPU run did not measure whole-job memory. The prior evidence was not copied. Its Git version has SHA-256 `aff824fd371c4a3e58bc90feaba0fa74626e0774cdb9577431d8fe7ed1665d74`; the refreshed file has SHA-256 `f75f9fd1b17732d81c18c887f203791f7f79590614654bfe6508a45caa38f170`.
- [probe_context_copy.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/tests/integration/megatron_fidelity/probe_context_copy.py:37): `check_consumers` classifies each reader after both reads have been queued and the streams synchronized. Ordered trials require copied bytes on both readers, timed and untimed. Missing-dependency trials print the mode, `CUDA_DEVICE_MAX_CONNECTIONS`, and each reader’s observation before checking it. With `=1`, both must see copied bytes. When unset, either reader can see copied bytes, stale bytes, or a mixture of the two; unrelated bytes still fail. The probe makes no launch-order claim for other settings. The destination guard, final copy, and replay-interval checks remain. `cpu_order` is unchanged.

The untracked assignment file was present on entry. The lead’s edit to `analyze_nsys_launches.py` appeared during the run; I did not modify it. No new project code or test file was added.

**Recorded commands and results.** The runs used `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2, `CUDA_VISIBLE_DEVICES=` and `OMP_NUM_THREADS=1`. `$W`, `$H`, `$T`, `$P`, `$S`, scratch caches and `$TMPDIR` are defined in the [executed environment file](/data/ycfeng/tmp/codex-implement/d6f58a2a-efcf-4e42-b371-8f648650e7d4/env). Commands ran from `$TMPDIR`. The table follows the names in the evidence’s `commands` object.

| Command | Expectation | Observed and verdict |
|---|---|---|
| `loopbacks` | 15 pass, loopbacks execute | 15 passed, no skips. **PASS**, unchanged. |
| `engine` | Exact closure failure/error identifiers | 187 passed, 9 failed, 3 errors; pytest exit 1. **PASS against baseline**: all 12 identifiers matched. |
| `prof` | Exact closure failure/error identifiers; new tests pass | 864 passed, 21 failed, 1 skipped, 1 error; pytest exit 1. **PASS against baseline**: all 22 identifiers matched. Previously 855 passed, no skip. The pinned-import test skipped under repository conftest and passed in the pinned-target rerun below. |
| `operand` | Full native/strict/timed/off fixture, separately qualified pilot, corrupt inputs refused | **PASS**, exit 0. 60 rank-steps per formal mode; eight each for pilot native and strict; 11,520 formal blocks; all 40 prior refusals retained. Loss checks unchanged. Differences below. |
| `read_structural` | Four ranks, 768 matched transfers, 1,610,612,736 sent bytes | Exact match; 1,536 endpoint rows. **PASS**, unchanged. |
| `copy_order` | Copy and completion before both wrapped waits and consumers | `CP_COPY_WAIT_ORDER_PASS`. **PASS**, unchanged. |
| `capture` | 16 capture combinations | `TARGET_CAPTURE_CPU_PASS 16`. **PASS**; output JSON byte-identical. |
| `replay` | Two stage fixtures | `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2`. **PASS**; output JSON byte-identical. |
| `constructors` | Four BF16/causal TE stages | All four meta ranks constructed 16 layers each. **PASS**; output JSON byte-identical. |
| `pilot_plan` | Four H800, timing off, two iterations | **Original CLI: REFUSED, exit 1; previously exit 0.** `ValueError: Native operand marker already exists: …/target_dense_te_cp2_native_inputs_20261125cp2inputs_pilot2_plan.json`. With only local marker destinations directed to fresh scratch, the same production `prepare_plan` returned the expected two-step plan, exit 0. The existing pilot files were left in place. |
| `formal_plan` | Four H800, timing off, 15 iterations | **PASS**, exit 0 using the original CLI and final evidence at its registered path. `pilot_steps=null`, `--audit-work`, 256 GB requested, 24,159,191,040 CP bytes. |
| `cp1_and_capture_controls` | Loopbacks execute, CP1 unchanged | 20 passed, 191 deselected, no skips. **PASS**, unchanged. |

The operand fixture’s timed sample still covered 7,680 exchanges, 11,520 receive reads and no local-send reads. Median CPU times in µs, previous → current: pre-call `62.454 → 65.3075`; post-call `28.187 → 31.233`; exchange minus transport `90.7905 → 96.862`; two inner dispatches `0.76285546875 → 0.7137265625`. These are observations, not timing thresholds. All eight formal/pilot rank audit JSONs were equal to their predecessors after excluding only writer time, step time and peak RSS. All 11,520 formal and 1,536 pilot block files were exactly 64 bytes. The regenerated formal fixture qualification digest changed from `6a4e28e9c515411449a6495840b6d70f388064d70e7fc4222ed90d66ccb9a126` to `9c78cb29e19e71ae653db61267ad5dc84f615fd023e8ff70d07ba54e315fe2cd`.

One refusal diagnostic changed beyond scratch path substitutions. `pilot timed replay` previously returned `CP rank 1 exchange manifest binding: pilot is for strict replay only`; it now returns `A pilot is for strict replay only unless the separate NVTX budget diagnostic is requested`. The ordinary timed replay was still refused. The new diagnostic no longer names rank 1; the refreshed evidence retains the actual text.

**Reproduction.** These are the executed readiness commands. Use fresh destinations for a new fixture run. The variable aliases below abbreviate identical arguments in the evidence.

```sh
source /data/ycfeng/tmp/codex-implement/d6f58a2a-efcf-4e42-b371-8f648650e7d4/env
cd "$TMPDIR"
M=/data/ycfeng/tmp/megatron-target-685fb8b
Q=$T/target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json
$P -B -m pytest $W/tests/unit_tests/profiler/test_context_exchanges.py -q -p no:randomly -p no:cacheprovider --basetemp=$S/trace
$P -B -m pytest $W/megatron-sim-engine/tests -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp=$S/engine-final
$P -B -m pytest $W/tests/unit_tests/profiler -q -p no:randomly -p no:cacheprovider --continue-on-collection-errors --basetemp=$S/prof-final
$P -B $H/probe_context_operands.py --directory $S/accepted-gates --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125
PYTHONPATH=$H:$PYTHONPATH $P -B -c "from context_exchanges import inspect_capture; from target_timing_cases import get_case; from pathlib import Path; r,n=inspect_capture(get_case('dense_te_cp2'), Path('/data/ycfeng/tmp/cp2-gpu-20261125'));print(len(r),n);assert (len(r),n)==(4,{'matched_transfers':768,'sent_bytes':1610612736})"
PYTHONPATH=$H:$PYTHONPATH $P -B -c 'from probe_context_copy import cpu_order; cpu_order(); print("CP_COPY_WAIT_ORDER_PASS")'
$P -B $H/probe_target_capture.py --target-source $M --output $S/capture.json
$P -B $H/probe_target_dense_replay.py --target-source $M --directory $S/replay --output $S/replay.json
CUDA_DEVICE_MAX_CONNECTIONS=1 $P -B $H/probe_target_model_constructors.py --target-source $M --ready-report $Q --world-size 4 --temporary-directory $TMPDIR --output $S/constructors.json
$P -B $H/submit_target_overlap_operands.py --case dense_te_cp2 --cpu-qualification $Q --plan-only --pilot-steps 2 >$S/pilot-final.stdout 2>$S/pilot-final.stderr
$P -B $H/submit_target_overlap_operands.py --case dense_te_cp2 --cpu-qualification $Q --plan-only >$S/formal-plan.json
$P -B -m pytest $W/tests/unit_tests/profiler/test_context_exchanges.py $W/tests/unit_tests/profiler/test_target_timing_cases.py -k 'dense_te_cp1 or context_exchanges' -q -p no:randomly -p no:cacheprovider --basetemp=$S/controls
```

Supplementary checks executed:

- `PYTHONPATH=$H:$PYTHONPATH $P -B $S/copy_verdict.py` — **PASS**, 192 CPU tensor cases covering the two readers, timed/untimed, ordered/missing dependency, unset/1/8, stale/copied/mixed/unexpected bytes, and the printed observations.
- `$P -B -m pytest $W/tests/unit_tests/profiler/test_work_audit_tensor_identity.py -q -rs -p no:randomly -p no:cacheprovider --basetemp=$S/checkout-identity` — 14 passed, one skipped because `megatron.core.hyper_comm_grid` is absent from the checkout import path. `PYTHONPATH=$M:$H $P -B -m pytest $W/tests/unit_tests/profiler/test_work_audit_tensor_identity.py --noconftest --import-mode=importlib -q -rs -p no:randomly -p no:cacheprovider --basetemp=$S/target-identity` — **PASS**, all 15, no skip.
- `PYTHONPATH=$H:$PYTHONPATH $P -B $S/pilot_scratch.py >$S/pilot-plan.json` — **PASS**. The [scratch driver](/data/ycfeng/tmp/codex-implement/d6f58a2a-efcf-4e42-b371-8f648650e7d4/pilot_scratch.py) retains the registered readiness input and passes fresh local marker paths to the planner. It does not disable the collision or source checks.
- `PYTHONPATH=$H:$PYTHONPATH $P -B $S/verify_final.py` — **PASS**. The Git version reproduced `CPU readiness sources missing or changed`; the final file passed `validate_control_readiness`. Both successful scratch plans bound its exact final bytes. All 1,833 source entries in each plan, both projections, evidence inventories, and referenced check logs verified. The formal plan SHA-256 is `e5dccd8f5a0e7f3c10c7ac1bc69844f32861557196088f047caed66d8a2652af`. The submitter itself includes the merged `context_budget_protocol.py` in its normal plan dependency inventory; the readiness file does not bind it. [Verification output](/data/ycfeng/tmp/codex-implement/d6f58a2a-efcf-4e42-b371-8f648650e7d4/verify-final.log).
- `git diff --check -- "$T/cp2_operand_path_cpu_gates_20261125.json" "$H/probe_context_copy.py"` — **PASS**.

**Review handoff and limitations.** Inspect `checks.pilot_plan`, the full suite identifier arrays, and `not_run.delayed_two_consumer_cuda`. Rerun the formal `--plan-only` CLI to fresh stdout and compare `readiness_sha256` to the evidence file. The prior H800 copy probe stopped on its missing-dependency assertion before reaching an ordered trial. The subsequent stream experiment observed launch order at `CUDA_DEVICE_MAX_CONNECTIONS=1`, and interleaving when unset and there was an opportunity to overlap. A copied result without the dependency is therefore expected at `=1` and inconclusive when unset. The revised H800 half was **NOT RUN**; CPU classification and code inspection establish neither device scheduling nor an ordered H800 pass. There is no remaining CPU prerequisite from this assignment for formal planning. Any device rerun, submission, acceptance, and commit remain with Claude.
