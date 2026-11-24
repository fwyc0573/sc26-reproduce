**1. Assignment and outcome**

Implemented the milestone-2b simulation and structural-comparison work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation`, based on HEAD `69168d7`. Final acceptance remains with Claude.

The harness now derives strict overlap mode from `TimingCase.overlap_grad_reduce`: overlap cases use `"on"`; existing non-overlap cases use `"off"`. There is no overlap-mode caller flag or trace-sniffing fallback. Slowdown is explicitly disabled. The simulator engine, capture implementation, registry data and markers were not changed.

The Q6 path now compares native observations against simulated overlap structure separately for every rank and measured sample. It preserves bucket asymmetry, reports numerical differences without new error thresholds, and checks exact bucket membership and simulated serialization.

Edits are confined to four integration modules and one new profiler test file. Scratch, test outputs and verification artifacts are under `/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1`. No Git mutations, GPU work, platform calls, cloud-volume access, downloads, package changes or task-record updates were performed. No applicable `AGENTS.md` or `CLAUDE.md` was found in the relevant ancestor or test directories.

Contrary to the clean-tree description, these two untracked files were already present when inspected and were preserved: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex_assignment_2026-11-24_overlap_simulation.md` and `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/design.md`.

**2. Changes**

| Changed file | Behavior and reason |
| --- | --- |
| [simulate_trace_step.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation/tests/integration/megatron_fidelity/simulate_trace_step.py:64) | `simulate(..., case="dense")` resolves the registry case and sets strict overlap mode. `SlowdownConfig(enabled=False)` keeps the assigned path independent of unavailable slowdown assets. `operation_record` at line 45 retains DDP overlay metadata, and the CLI at line 122 accepts `--case`. Existing operation records for non-overlap traces remain numerically identical. Reports add `case`, `overlap_mode` and `slowdown_enabled`. |
| [analyze_target_dense_q6.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation/tests/integration/megatron_fidelity/analyze_target_dense_q6.py:177) | Adds native bucket/profile association through `overlap_profile_ranges` and `native_overlap_timeline`; `attribute_native` at line 247 retains all native overlap samples. `capture_samples` at line 288 groups overlays by their recorded `iter`. `prepare_sample` at line 329 preserves overlays while rebasing only coarse commands and excluding overlays from scheduling plans. `simulate_sample` at line 368 passes the registry case and verifies that every source `comm_uid` appears exactly once in the simulation. `analyze_formal` at line 400 publishes overlap comparisons for formal `event_on` samples. |
| [target_dense_q6.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation/tests/integration/megatron_fidelity/target_dense_q6.py:120) | Adds interval-union arithmetic, per-rank bucket observations and `compare_overlap` at line 197. Reports missing, unexpected and duplicate identities; launch offsets; interval intersections; hidden/exposed milliseconds and shares; and signed differences. `render_markdown` at line 315 adds per-rank/per-step structural tables while retaining full bucket data in JSON. Existing compute and step error formulas are unchanged. |
| [submit_target_dense_q6_analysis.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation/tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py:33) | Routes `dense_overlap` through its own native timing receipts and evidence instead of legacy Dense evidence. Defaults overlap native timing markers from `case.marker`. Existing recursive simulator source freezing already covers the parser used by the new analysis; the new test verifies its inclusion. No submission was executed. |
| [test_target_overlap_simulation.py](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-overlap-simulation/tests/unit_tests/profiler/test_target_overlap_simulation.py:32) — **new** | Adds 27 CPU tests covering real scheduler/CLI admission, mismatch refusal, `[3,3,1,1]` bucket asymmetry, metadata retention, sample assembly, identity failures, launch offsets, compute unions, serialization intersections, zero-duration shares, native profile association, all 30 formal sample comparisons and source freezing. |

Two integration choices require particular review:

- Legacy Dense special handling is now restricted to `case.name == "dense"` where evidence selection is concerned. Thus `dense_overlap` reaches its own timing inputs, while existing `dense`, `expert_replicas` and `tensor_parallel` routing remains intact.
- Native overlap compute qualification does not inherit legacy Dense native residual allowances. Unexplained native activity prevents compute qualification. This affects only the new overlap path and avoids qualifying it using evidence from another case.

The native capture's `off`/`nvtx` timing modes retain actual bucket events but no timed coarse CMD records. Native launch offsets therefore use the bucket's NVTX launch-marker start relative to its triggering parent CMD range. Communication duration comes from the recorded actual launch/completion observations, and hidden time uses the same-rank GPU compute activity union. Each bucket retains its capture timestamps, marker timestamp and applied clock offset. This is an explicitly labelled per-bucket alignment approximation: marker push follows the capture's launch timestamp sample, and no calibrated clock-alignment error is claimed.

The structural output is under `analysis.json.overlap_structure`:

| Field | Meaning |
| --- | --- |
| `samples[]` | Formal `event_on` comparisons keyed by `mode`, `repetition` and `ordinal`; a full run contains 30 samples. |
| `complete` | Whether all three repetitions and ten measured samples have comparisons. |
| `exact_bucket_match` | Complete coverage with every native bucket represented exactly once and no unexpected simulated bucket. |
| `simulated_serialized` | Whether simulated bucket intervals have no positive same-rank intersections. |
| `thresholds` | Always `null`; no new numerical structural tolerances. |
| `native_timing_basis` | Documents native marker anchoring, observed completion duration and compute activity union. |
| `samples[].ranks[]` | Separate result for each rank; ranks are never averaged or filled in. |
| `native.bucket_count`, `simulated.bucket_count`, `bucket_count_delta` | Per-rank per-step reduction counts and simulated-minus-native count difference. |
| `missing_buckets`, `unexpected_buckets`, `duplicate_buckets`, `duplicate_comm_uids` | Exact membership/uniqueness diagnostics. |
| `matched_buckets[].identity` | Buffer/bucket identity, collective, padded/unpadded payload, dtype and participating ranks, within the enclosing rank. Native/fake capture UUIDs remain provenance and are not assumed equal across runs. |
| `matched_buckets[].native`, `.simulated` | `comm_uid`, `trigger_cmd_uid`, `trigger_name`, `trigger_start_ms`, `start_ms`, `finish_ms`, `launch_offset_ms`, `duration_ms`, `hidden_ms`, `hidden_share` and `exposed_ms`. Native records additionally preserve capture launch/completion timestamps and available marker/alignment fields. |
| `matched_buckets[].delta` | Signed simulated-minus-native differences for launch offset, duration, hidden milliseconds/share and exposed milliseconds. |
| `native.serialization_intersections`, `simulated.serialization_intersections` | Every positive bucket interval intersection, with both UIDs, boundaries and `intersection_ms`. |
| `native.totals`, `simulated.totals`, `totals_delta` | Per-rank sums of bucket duration, hidden/exposed milliseconds, duration-weighted hidden share and signed differences. Zero-duration shares are `null`. |

Hidden milliseconds use an interval union, so concurrent compute intervals are not double-counted. Simulated compute includes executed compute sub-operations and excludes DP wait envelopes. Totals sum bucket milliseconds within a rank; there is no cross-rank aggregate. Exact membership and simulated serialization checks participate in overlap Q6 qualification; the accepted 5% compute and 10% whole-step thresholds remain unchanged.

**3. Verification**

All checks ran from the working root with `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B`, `CUDA_VISIBLE_DEVICES=`, and `PYTHONDONTWRITEBYTECODE=1`. Test/cache outputs used the authorized scratch directory. No measured overlap trace was sought or accessed.

The final test command was:

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
TMPDIR=/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1 \
MPLCONFIGDIR=/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/matplotlib \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider \
--basetemp=/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/pytest-final \
tests/unit_tests/profiler/test_target_overlap_simulation.py \
tests/unit_tests/profiler/test_target_dense_q6_launcher.py \
tests/unit_tests/profiler/test_target_timing_cases.py \
tests/unit_tests/profiler/test_target_dense_timing_matrix.py \
tests/unit_tests/profiler/test_target_overlap_operands.py \
tests/unit_tests/performance/test_target_dense_q6.py \
tests/unit_tests/performance/test_target_dense_q6_pipeline.py \
tests/unit_tests/performance/test_nsys_launch_oracle.py
```

**PASS: 374 passed, 22 warnings, 30.02 seconds.** Exact selection counts, independently collected with `pytest --collect-only -q -p no:cacheprovider`:

| File | Tests |
| --- | ---: |
| `profiler/test_target_overlap_simulation.py` | 27 new |
| `profiler/test_target_dense_q6_launcher.py` | 29 existing |
| `profiler/test_target_timing_cases.py` | 191 existing |
| `profiler/test_target_dense_timing_matrix.py` | 59 existing |
| `profiler/test_target_overlap_operands.py` | 11 existing |
| `performance/test_target_dense_q6.py` | 32 existing |
| `performance/test_target_dense_q6_pipeline.py` | 3 existing |
| `performance/test_nsys_launch_oracle.py` | 22 existing |

This is 317 profiler tests, including all 27 new tests, plus 57 performance tests. Log: [final-test.log](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/final-test.log).

The real harness CLI tests establish all four required outcomes: overlap trace/overlap case succeeds; non-overlap trace/non-overlap case succeeds; overlap case without metadata refuses with `forced on`; non-overlap case with metadata refuses with `force-disabled`. The successful overlap timeline retains exactly `[3,3,1,1]` buckets with unique source UIDs and no same-rank interval intersections.

The baseline comparison command was:

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM \
TMPDIR=/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1 \
MPLCONFIGDIR=/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/matplotlib \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/verify_baseline.py
```

**PASS.** The script reads the original harness using `git show 69168d7:tests/integration/megatron_fidelity/simulate_trace_step.py` without changing Git state. On the same four-rank synthetic non-overlap topology, each existing case name selects overlap off and produces rank timeline records exactly equal to the original harness, including a **49.83 ms** distributed step. This establishes unchanged processing on that synthetic input; it does not claim a fresh real Qwen topology run. The script also executes the real overlap subprocess and produces a structural comparison.

Evidence: [verification.json](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/baseline-evidence/verification.json), [comparison.json](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/baseline-evidence/comparison.json), and [baseline-simulation.json](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/baseline-evidence/baseline-simulation.json).

**PASS:** `git diff --check` completed with exit code 0 and no output after the final edits.

An additional broader test run used the same environment and pytest options, `--basetemp=.../pytest-existing`, and the final selection's seven existing files plus `tests/unit_tests/profiler/test_target_dense_residuals.py`, without the new test file. **FAIL: 20 failed, 368 passed, 21 warnings.** All 20 failures were in the residual-policy file: four Dense and sixteen Qwen parameterizations rejected a stale committed source binding with `ValueError: Fake residual policy source changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py`. The tests reached that pre-existing cross-worktree reference; no repair or further investigation of that worktree was attempted. Read-only comparison against `69168d7` confirmed that `target_dense_residuals.py` and all three implicated policy JSON files are unchanged. These unrelated evidence failures were deferred. Log: [existing-test.log](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/existing-test.log).

Initial new-test failures were fixture issues: missing/invalid synthetic pipeline dependencies and a source-traversal check against private pytest scratch. Those fixtures were corrected; the final selection passes. No engine change was needed.

**4. Remaining work and decisions for Claude**

No implementation blocker or engine/capture scope question remains.

The following are limits, not measured acceptance claims:

- No real measured `dense_overlap` trace is available here. Actual 65/65/1/1 bucket matching, native launch offsets, hidden shares and Q6 duration accuracy remain unmeasured.
- Native offsets and hidden shares use the documented NVTX marker anchoring approximation. The delay between capture launch sampling and marker push is unmeasured. Review the first real report before assigning structural tolerances or interpreting small timing differences.
- Native GPU activity intervals and simulated coarse compute spans have different granularity. Reports disclose their bases; no equivalence beyond the observed interval arithmetic is asserted.
- Active-duration conversion continues to refuse overlap traces through its existing qualification rule. Formal event-based overlap simulation works; the active conversion refusal remains a reported diagnostic limitation.
- The optional residual-policy suite needs independently restored source-bound fixtures/evidence if Claude wants that suite green. Do not refresh accepted policy hashes merely to suppress the failures.

Claude retains real-data execution, structural threshold decisions, review, acceptance, task records and commits. No new authorization is requested.

**5. Review handoff**

Inspect strict registry mode selection and explicit slowdown disablement; overlay grouping/rebasing and source UID preservation; native profile/trigger association and clock-basis disclosure; per-rank identity/interval arithmetic; and case-specific native evidence selection/source freezing. Confirm that only exact identity and serialization conditions affect structural qualification.

Rerun the 374-test selection and `git diff --check`. When the real native/fake timing evidence is available through Claude's authorized execution path, inspect all 30 `overlap_structure.samples`, verify the expected 65/65/1/1 counts independently, and review per-bucket offset/share differences before deciding numerical structural thresholds. The baseline evidence script creates its output directory exclusively, so use a fresh output directory for a rerun.

A read-only `check-progress` checkpoint was also written to [progress-checkpoint.md](/data/ycfeng/tmp/codex-implement/ccf7eeb6-7802-465f-bfeb-3839b1923cf1/progress-checkpoint.md). The lead's task records remain unchanged.
