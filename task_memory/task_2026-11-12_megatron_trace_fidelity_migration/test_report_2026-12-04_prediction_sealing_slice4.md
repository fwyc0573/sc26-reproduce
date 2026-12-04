# Slice4 prediction sealing/opening verification — 2026-12-04

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-04 | Recorded CPU/mock verification for empirical prediction sealing, candidate coverage and acceptance opening. |

## Result and scope

**PASS:** Slice4 prediction sealing/opening implementation and its focused regression coverage passed on the resumed `trace-fidelity-cp2-consolidation` worktree. Prediction is source-bound and sealed before formal native acceptance values are read. Formal comparison requires an all-cell successful prediction manifest and preserves failed or incomplete cells for diagnosis.

The implementation covers:

- prediction release resolution through replay, qualified operands/readiness, empirical price/policy, simulator and source identity;
- explicit separation of CP1 prediction (no CP price/policy) from CP2 prediction (every declared candidate);
- disjoint candidate simulation directories;
- three repetitions and ten measured ordinals per candidate;
- sealed payload and manifest bindings for method, price/policy, replay matrix, sources, inputs, candidates, samples and output digests;
- retained `PREDICTED`, `FAILED` and `INCOMPLETE_INPUT` cells;
- formal refusal of failed/incomplete cells;
- actual orphan-correlation accounting from `summarize_steps()`;
- acceptance-opening SHA-256 and binding rechecks.

The existing compute and step comparison arithmetic was preserved. No native acceptance values were used to choose or adjust a prediction candidate.

## Environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- Branch: `trace-fidelity-cp2-consolidation`
- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`
- Python: `3.12.13`
- Verification mode: CPU/mock tests; no StepMind submission and no GPU allocation.

## Exact verification commands and outcomes

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/performance/test_target_dense_q6_pipeline.py \
  tests/unit_tests/performance/test_target_dense_q6.py \
  tests/unit_tests/profiler/test_target_dense_q6_launcher.py
```

Expected: the focused Slice4 tests and existing target dense Q6 regressions pass, including candidate directory isolation, complete candidate/sample inventory, orphan-count qualification, source-closure rules and acceptance-opening digest checks.

Observed on the resumed verification: **60 passed in 3.89s**. The prior recorded Slice4 acceptance run was **60 passed in 3.83s**; both runs used the same command and interpreter.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m py_compile \
  tests/integration/megatron_fidelity/target_timing_release.py \
  tests/integration/megatron_fidelity/analyze_target_dense_q6.py \
  tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py \
  tests/integration/megatron_fidelity/simulate_trace_step.py
```

Expected: all four changed integration modules compile. Observed: command exited `0`. PASS.

```bash
git diff --check
```

Expected: no whitespace errors in the working diff. Observed: command exited `0`. PASS.

## Acceptance evidence

- Prediction does not read native acceptance timing. The formal plan adds native acceptance sources only after prediction and checks that the prediction source digest remains unchanged.
- CP2 candidate policies are all enumerated, and each candidate/sample cell is retained. A failed or incomplete cell is never silently removed or averaged away.
- The manifest reopens its own payload and output files, checks their digests, verifies exact candidate/sample inventory, and checks the execution and success flags.
- A nonzero orphan-correlation count makes the corresponding compute unqualified.
- Acceptance opening bytes and all four binding digests are checked after writing.

## Limits

This report establishes CPU/mock software behavior and source-binding/refusal semantics. It does not establish an H800 transport price, native acceptance timing, formal compute or step accuracy, a physical clock certificate, production approval, or a GPU result. Ticket05 remains **5/9**: criteria 1/3/4/5/8 are verified and criteria 2/6/7/9 remain open. `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty.
