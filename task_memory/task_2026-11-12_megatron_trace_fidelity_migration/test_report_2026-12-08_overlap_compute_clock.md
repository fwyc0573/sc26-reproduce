# Ticket 10: overlap compute clock on CPU (base `181026c`)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Implemented and exercised the timed capture and both scheduler paths in the isolated Ticket 10 worktree. |

The measured field is `compute_launch_offset_ms`, relative to the trigger's replay-excluded CUDA duration. The transport retains its original return value, futures and host observations. The producer resolves the CUDA event using the existing CMD synchronization. The consuming simulator validates against the captured parent duration, even if the current schedule represents the parent with a short command and separate children. Metadata-only PROFILE uses the same bucket launch calculation and predicted DDP bucket service as analytical replay. Actual PROFILE uses the original launch and observed completion. Old records were neither modified nor remeasured.

Dense and Qwen wrap their fake collective with replay input/output ranges; the capture wrapper is installed around that transport. Both writers serialize `capture.samples` and `capture.traces`; the simulator parser and staging path already retain the complete bucket dictionary. No second encoder or writer was added.

## Reproduction

From `/data/ycfeng/sc26-reproduce/.worktrees/phase-m-overlap-clock` on the local host (system shell zsh, no GPU visible), CPython 3.12.13, PyTorch 2.11.0+cu130. The unpacked Megatron target is `/data/ycfeng/tmp/megatron-target-685fb8b` (project target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`). Use a fresh output directory on repetition; probes create outputs exclusively. The original commands used the following environment (`.cache/ticket10/env.sh` in the local tree):

```sh
mkdir -p .cache/ticket10/{tmp,cache}
export TMPDIR="$PWD/.cache/ticket10/tmp" XDG_CACHE_HOME="$PWD/.cache/ticket10/cache" MPLCONFIGDIR="$PWD/.cache/ticket10/cache/mpl"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SIMULATOR_HARDWARE_TYPE=H800_SXM
export PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/tests/integration/megatron_fidelity:$PWD/tests/unit_tests/profiler:$PWD/megatron-sim-engine:$PWD"
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
I=tests/integration/megatron_fidelity
"$PY" -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider -q --tb=short tests/unit_tests/profiler/test_target_overlap_simulation.py tests/unit_tests/profiler/test_target_full_profile_{scheduler,offline_smoke}.py megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py tests/unit_tests/profiler/test_cmd_{trace_controls,ddp_overlap_schema}.py tests/unit_tests/profiler/test_core020_{capture_identity,backward_provenance}.py --basetemp="$TMPDIR/clock-final"
"$PY" -B "$I/probe_target_capture.py" --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output "$TMPDIR/capture-final.json"
"$PY" -B "$I/probe_target_gradient_buckets.py" --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output "$TMPDIR/buckets-final.json"
"$PY" -B "$I/probe_target_qwen_overlap_replay.py" --case expert_replicas_overlap --directory "$TMPDIR/qwen-operands-final" --output "$TMPDIR/qwen-final.json"
"$PY" -B -c 'import json,target_dense_timing_matrix as t; t.require_current_capture_sources(json.loads((t.TASK/"target_dense_operand_submission_20261207flags1.json").read_text())["source_sha256"])'  # Expected ValueError
```

| Acceptance check | Expected | Observed |
| --- | --- | --- |
| Scheduler, parser/fixtures and CMD regressions | All pass; no GPU | 186 passed in 10.59 s (`clock-final.log`), including the expanded PROFILE parent regression. One pre-existing invalid-escape warning in `sim_parallel_state.py`. |
| Pinned native capture | All modes/stages pass | `TARGET_CAPTURE_CPU_PASS 16`. |
| Pinned native gradient buckets | Two independent clocks; raw/business rows agree; only CMD synchronizes | `TARGET_GRADIENT_BUCKETS_PASS 16`. On the replay fixture the device runs at half the host rate: two launches at 0.50, 1.00 ms rather than the host gap of 1,001 ms. Reversing future completion retained raw order. Two events in one CMD caused exactly one synchronization. The two first/later host-order fixtures produced `[0.5,1.0]` (self), `[0.0,0.5]` (backward, with 1 s of host replay before and 2 s after the launches); two pipeline-bubble launches both measured 0.0. All six corresponding untimed bucket records omitted the field. Dense replay preserved both original async works and their waits. |
| Qwen operand/timed replay | All ranks, both modes, exact inputs and outputs | `TARGET_QWEN_OVERLAP_REPLAY_CPU True 32 scalar_groups 5 reductions 24`. |
| Historical source ownership | This worktree must reject the original Dense capture as current | `require_current_capture_sources` refused `cmd.py` from the original 1,848-pin submission: `Native timing capture source changed; recapture with the current source: cmd.py`. No owner or registry changed. |

The first scheduler run reported 113 pass/1 fail: the scope check rejected a 1.0 ms prefix against a 0.2 ms parent but the old fixture expected the removed host-offset diagnostic. The fixture now expects the measured-prefix refusal. When scope was limited to overlap parents, the pinned bubble fixture's backward had not entered the schedule's reduction context; the general capture fixture also lacked a CPU stream stand-in. Both fixtures were aligned with the real entry order and CUDA interface, and both pinned probes passed without a production fallback.

This milestone measures clock semantics and scheduling on controlled CPU fixtures. It does not measure hardware fidelity, distributed wall time or 5/10/3 error. Hardware comparisons (predicted, actual, absolute and relative error) remain unavailable. Integration, new source-bound captures and authorization for a physical coverage probe belong to the lead.

## Independent review and disposition

AGY design and milestone reviews used `/home/brainpp/.local/bin/agy --model gemini-4-carbon-medium --mode plan --print` in this worktree, with scope bounded to the working diff against `181026c`, the relevant producer, analytical and PROFILE paths, pinned fixtures, task requirements/plan and Ticket 10. AGY inspected sources; the execution evidence below is from the implementing agent. Raw CLI output and logs are local under `.cache/ticket10/`.

- **Design P1, host clock and split finalize: reproduced and fixed.** Fake ranks now advance by CMD durations; actual PROFILE uses the original host launch and completion. Both simulator paths assign only the compute prefix to the finalize wait, then execute the synchronous collective and trailing compute once. The new real-scheduler test uses a two-rank embedding allreduce and a 0.20 ms finalize, of which 0.18 ms is before and 0.02 ms after that collective. It checks both trigger orders, the priced child, the wait and the optimizer. Its no-gap and 57,424.56 ms-gap inputs yield identical results. Slowdown is explicitly rejected for MODE_PROFILE at configuration; it is disabled in the formal analytical path.
- **Design P1, expanded backward: formal fidelity open.** The approved launch formula uses the local trigger's measured prefix. It does not establish how much simulated multi-rank EP waiting precedes a particular Qwen bucket. A zero-duration fake exchange and a bucket can even share a rounded prefix. Moving buckets to the end of backward, introducing a guessed order, or treating simulated EP waiting as a measured CUDA prefix would change the contract. Lead integration must verify these dependencies before accepting any Qwen overlap timing result; the Qwen CPU operand probe does not verify a multi-rank backward timeline.
- **Design P1, batch rebasing: not reproduced on the supported entry.** `analyze_target_dense_q6.prepare_sample` rebases coarse commands before emitting *both* files. For the ordinal-7 fixture, `test_capture_groups_overlay_by0/step/{traces/rank0.txt,schedule/stage0_scheduling_plan.txt}` contains backward `batch_id=[0,1,2,3]` in both. The raw bucket keeps `trigger_batch_id=31` and its actual parent UID. The overlay joins by UID.
- **Design P2, stream and open replay ranges:** metadata child compute markers now use the parent stream recorder as do the start/stop, replay endpoints and bucket launches. The target wraps replay reads/writes separately around the transport. The capture observes the launch before entering it. Backward and finalize are the two supported triggers. No unrelated nested-range guard or stream selection was added outside those parents.
- **Design P2, untimed rows, dict lifetime:** native `native_commands` requests extra overlap records only for `off`/`nvtx`; formal timed fake entry points do not set that flag. Combining an explicit all-step event recording request with a timed warmup is not the formal input path; it retains pre-existing untimed rows and cannot be fed to a timed scheduler as one complete capture. Key insertion order differs between trigger types but is not a trace identity. Pinned probes compare all fields on parse, not string ordering. The `reduction_phase.attempt` exception path rolls back raw lines, business commands and bucket rows together. The shared object allows the one synchronized self-launch prefix to reach both representations before publication.
- **Design P2, source pins:** reproduced the old capture owner refusal as above. Rebind readiness and the Qwen qualification digest on the integrated source; retain the old 1,320 raw buckets and all original verdicts. No registry or receipt edits in this tree.

PROFILE reproduction (same environment/options as the suite; command suffix `tests/unit_tests/profiler/test_target_overlap_simulation.py -k metadata_profile_expanded --basetemp="$TMPDIR/agy-red"`, then `agy-green`): four failures before correction, four passes after. For expected 24.40 ms the original hook-triggered results were 1025.39 and 58449.95 ms (absolute errors 1000.99 and 58425.55 ms; relative errors 4102.42% and 239448.98%); self-triggered results were 1025.20 and 58449.76 ms (absolute errors 1000.80 and 58425.36 ms; relative errors 4101.64% and 239448.20%). The four final results were 24.40 ms (0.00 ms, 0.00% error); both trigger types launch 0.12 ms from their parent. An earlier intermediate regression correctly identified a separate 0.19 ms anchor error (0.01 vs 0.20 ms parent), but still anchored the parent to host time and was superseded by the duration-based test. A zero-valued prefix has undefined relative error.

| Rank 0, CPU fixture (ms) | Backward trigger | Self-launch in finalize |
| --- | ---: | ---: |
| Parent start | 20.40 | 24.40 |
| Predicted bucket launch / finish | 20.52 / 20.81 | 24.52 / 24.81 |
| Finalize wait starts / releases child | 24.40 / 24.58 | 24.40 / 24.81 |
| Synchronous collective starts / finishes | 24.58 / 24.87 | 24.81 / 25.10 |
| Optimizer starts | 24.89 | 25.12 |

Values are identical at both injected host gaps. These are scheduler outputs, not observed CUDA times. The separately vendored non-target `megatron/core/distributed/param_and_grad_buffer.py` still emits its historical schema; this milestone instruments the pinned `core_v0.20.0` producer, not other training stacks. An old/missing-prefix record is not admitted for ordinary analytical or metadata-only timing.

## Reproduced limit: expanded backward with an expert exchange

This **synthetic counterexample remains open** for formal scheduling. With four ranks, two pipeline stages and expert-parallel size two, place a fake zero-duration exchange at offset 0.50 ms in the 4 ms backward and the first DDP bucket at 1.00 ms. The rank-0 analytical parent starts at 41.30 ms. The 400 MB exchange is priced at 2.66 ms and finishes at 43.96 ms, while the bucket launches at 42.30 ms (the approved local offset). For a bucket that requires that synchronous exchange, this is at least **1.66 ms too early**, even before any subsequent local computation. This is a model dependency finding, not a hardware timing measurement. The smaller 40 MB exchange cost 0.29 ms and did not expose an interval overlap. Never cite the CPU clock milestone as Qwen EP scheduling acceptance; resolving the expanded child dependency and ties in its recorded prefix belongs to the open Ticket 10 criterion. The following reproduces the 400 MB case with the environment above and a new output directory:

```sh
"$PY" -B - <<'PYCODE'
import os
from pathlib import Path
import analyze_target_dense_q6 as analysis
import simulate_trace_step as sim
from test_target_overlap_simulation import synthetic_traces
lines = synthetic_traces()
for rank, rows in lines.items():
    for i, row in enumerate(rows):
        if ':backward_step(' not in row or f'cmd_uid=backward_step-r{rank}-3' not in row:
            continue
        _, _, f = analysis.trace_utils.parse_trace_line(row)
        start = f['timestamp'] - f['duration']
        group = [rank & ~1, rank | 1]
        child = (f'trace_src_func=all_to_all_single,duration=0.0,timestamp={start + .50},'
                 f'input__shape=[100000000],input__dtype=torch.float32,group=exp,'
                 f'comm_func=all_to_all,group_ranks={group}')
        rows[i] = row.replace('sub_operations=[]', f'sub_operations={[child]!r}')
trace, schedule = analysis.prepare_sample(lines, Path(os.environ['TMPDIR'])/'ep-report-400mb', 'dense_overlap')
r = sim.simulate(trace, schedule, world_size=4, local_size=4, pp_size=2, tp_size=1,
                 exp_size=2, microbatches=4, case='expert_replicas_overlap')['ranks'][0]
print([(o['name'], o['join_time'], o['finish_time']) for o in r['communication']
       if 'all_to_all' in o['name'] or 'trace_metadata' in o])
PYCODE
```

## Final AGY findings and verification

All three read-only CLI calls (design, milestone, focused PROFILE follow-up) exited 0 using Gemini 4 Carbon Medium. Exit 0 means the review ran, not that all findings passed. The follow-up confirmed removal of host replay from the metadata rank and correct finalize partitioning in the original four red/green cases. Final adjudication is by direct execution:

| Finding | Disposition and test |
| --- | --- |
| Milestone P1: unrelated communication can move the actual DDP stream clock | Reproduced an original actual bucket at 1024.40–1024.42 ms failing serialization because an unrelated collective set stream availability to 1025.15 ms. Only DDP buckets now set DDP stream availability. Actual startup/completion remain the recorded values, with no measured prefix required. |
| Milestone P1: expanded actual wait counted twice, possible negative wait | Actual and metadata overlap waits both use their inclusive source interval and split before the first synchronous child. Actual service for that child remains its observed duration. A recorded wait cannot finish before it joins. The reported `finalize_and_wait` label is not one of the admitted `DDP_OVERLAP_WAIT_SEMANTICS`; no new semantics added. Actual rank-0 fixture now has wait 1025.20–1025.32, child 1025.32–1025.38 and optimizer start 1025.40 ms. |
| Follow-up P2: nonzero timed finalize children | Reproduced on 0.06 ms children: the source timestamps these calls at entry. Reading them as return timestamps produced release 24.46 vs expected 24.52 ms (absolute 0.06 ms, relative 0.245%) and optimizer start 25.18 vs 25.12 ms (0.06 ms, 0.239%). The PROFILE parser now uses the same entry semantics as the analytical parser for overlap finalize children. Four red cases became green; actual and metadata focused checks passed 10/10 in 0.84 s. |
| Milestone P2 / follow-up P2: expanded parallel backward/forward and legacy launch-only input | The rank-local PROFILE path does not predict multi-rank TP/EP/PP waits for arbitrary forward/backward children. The concrete analytical counterexample above is also open. The pinned producer emits completed observations with the real wait UID. A launch-only record without that UID is not qualified by this milestone. No host fallback or inferred completion was added. |
| Milestone P2: other in-tree producer; design/follow-up P2/P3: open replay ranges and mixed warmup | Preserved source scope, timed/untimed boundaries and the explicit no-nested-guard decision, as detailed above. H800/NCCL timing, optional event-sync (the pinned target uses global CMD sync), and a bucket inside an unrelated open replay range are not certified. |
| Milestone P3 / follow-up P1: stale intermediate artifacts and documentation | The authoritative `clock-final`, `buckets-final`, `capture-final`, `qwen-final` run is after all source edits, 186 unit tests plus 16/16/32 probe checks. The old logs are only red/green history. Rehashed 32/32 files in `buckets-final.json`'s source map. No platform, registry or remote Git action. |

Final code SHA-256: `megatron/profiler/cmd.py` = `faac77e41697224df8d5c4d9947b8dfbc0ab7aa317ee1e5f997446ceece4e5ec`; `megatron/profiler/core020_capture.py` = `51d862adf3b7d3fb8deaa945aedf0b03dcbf9ea8d8aee151ba429c9681ef13cb`; `megatron-sim-engine/src/core/simu_engine.py` = `8852556ca339029fd86c27ab1b1bbaa65ed1ef1e23e35fb9c6cbb72b2a2d8eb3`.
