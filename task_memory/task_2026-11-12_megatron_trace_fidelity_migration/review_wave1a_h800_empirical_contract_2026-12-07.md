# Wave 1A H800 Empirical Contract Audit

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded the interrupted read-only audit, completed CPU contract validation, and remaining review limits. |

## Scope

This was a read-only audit of:

- `tests/integration/megatron_fidelity/context_readiness.py`
- `tests/integration/megatron_fidelity/analyze_cp_p2p_benchmark.py`
- Existing focused tests in `tests/unit_tests/profiler/test_context_readiness.py` and `tests/unit_tests/profiler/test_cp_p2p_benchmark.py`

No source file was modified, staged, committed, or pushed during this audit.

## Confirmed findings

1. The empirical raw observation contract separates `cpu-contract` and `H800_SXM` formats, transport primitives, owner formats, and clock declarations in `context_readiness.py`.
2. `evaluate_empirical()` rejects a CPU-contract fixture when the selected domain is `H800_SXM` if the released qualified operands or native business record carries `cpu_contract_fixture`. The H800 path also requires the H800 raw formats, H800 transport primitive, H800 clocks, H800 environment fields, and a valid NCCL digest.
3. Raw empirical sources are reopened through their bound path and SHA-256. The reader checks the expected domain format, method SHA, identity/environment/clock binding, instrument SHA, field set, rank/repetition/step coverage, and reproduces normalized exports before accepting them.
4. The CP analyzer retains malformed worker, trace, rendezvous, chronology, and wave-level errors as structured `rejected`/`incomplete` state. Registered simultaneity refusals (`LATE_RELEASE`, `LATE_SPREAD`, `NO_OVERLAP`) remain explicit rejection reasons and are handled by the completeness policy rather than silently treated as successful service rows.
5. The existing CPU empirical contract suite passed completely: `71 passed in 392.33s (0:06:32)`.
6. Both target files passed `py_compile`; `git diff --check` passed for the target files.

## Tests and commands

Executed with `/data/ycfeng/envs/megatron-core020-cu130/bin/python`:

```text
PYTHONPATH="tests/integration/megatron_fidelity:tests/unit_tests/profiler" \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q \
tests/unit_tests/profiler/test_context_readiness.py
```

Result:

```text
71 passed in 392.33s (0:06:32)
```

Executed:

```text
PYTHONPATH="tests/integration/megatron_fidelity:tests/unit_tests/profiler" \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m py_compile \
tests/integration/megatron_fidelity/context_readiness.py \
tests/integration/megatron_fidelity/analyze_cp_p2p_benchmark.py

git diff --check -- \
tests/integration/megatron_fidelity/context_readiness.py \
tests/integration/megatron_fidelity/analyze_cp_p2p_benchmark.py
```

Both commands exited successfully.

The CP analyzer suite was started with:

```text
PYTHONPATH="tests/integration/megatron_fidelity:tests/unit_tests/profiler" \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q \
tests/unit_tests/profiler/test_cp_p2p_benchmark.py
```

It was terminated at the user's request while still running. Intermediate progress output contained failures, but no final summary or complete traceback was collected. Therefore this run cannot establish a final pass/fail result.

## Review limits and open items

- The independent AGY review was not run before the user requested an immediate stop. No AGY conclusion is claimed.
- The full CP analyzer suite and additional malformed-input probes were not completed after the stop request.
- The completed CPU suite exercises extensive source-drift, fixture, lineage, raw-replay, and malformed-input refusals, but this audit did not complete a separate H800 raw fixture acceptance/rejection construction.
- No code correction is recommended from the completed evidence. The next audit should first finish the CP analyzer suite and then run the independent AGY review before changing either target file.
