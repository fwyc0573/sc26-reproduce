# Review record

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-24 | First entry: review of the Qwen overlap corrections F1-F7 (Codex request `f9ee9500`). |

## Component and scope

Component: Qwen overlap downstream slice in the worktree
`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap`, branch
`trace-fidelity-qwen-overlap`, baseline commit `d7c1fba`.

Reviewer: lead agent (Claude). Implementation author: Codex request
`f9ee9500-f4ab-43e0-b3a3-90cf84b48cf0`, model `gpt-6.1-sol-working`, effort `xhigh`,
reported outcome `partial`, report at
`task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-implement-f9ee9500-f4ab-43e0-b3a3-90cf84b48cf0/implementation.md`.

Inspected artifacts, all under `tests/`:

- `integration/megatron_fidelity/target_qwen_fake_work.py`
- `integration/megatron_fidelity/qualify_target_qwen_operands.py`
- `integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py`
- `integration/megatron_fidelity/submit_target_dense_overlap_qualification.py`
- `integration/megatron_fidelity/target_dense_timing_matrix.py`
- `integration/megatron_fidelity/target_qwen_parallel_replay.py`
- `integration/megatron_fidelity/probe_target_qwen_overlap_replay.py` (new)
- `unit_tests/profiler/test_target_dense_timing_matrix.py`,
  `test_target_qwen_operands.py`, `test_target_timing_cases.py`

## Findings

### Confirmed defect, corrected by the reviewer

**The fake Qwen worker stopped binding its target checkout to the native capture's.**
F2 deleted this gate from `target_qwen_fake_work.py` entirely:

```python
if target != Path(business["target_source"]).resolve():
    raise ValueError("Fake Qwen target source differs from native")
```

The stated reason is correct as far as it goes: the published overlap business schema has no
top-level `target_source` field. Measured on the released receipts:

| Receipt | `target_source` | `target_commit` | `commands[i]["command"]` carries `--target-source` |
| --- | --- | --- | --- |
| `target_qwen_native_work_business_20261117x.json` | present | absent | yes |
| `target_qwen_expert_replicas_native_timing_business_20261120qwennativedet.json` | absent | absent | yes |
| `target_dense_overlap_native_inputs_business_20261121b3inputsb.json` | absent | present | n/a (Dense) |

But the sibling Dense worker already solves exactly this, reading the native target source out
of the recorded command instead of a top-level field — `target_dense_fake_work.py:151`:

```python
if target != Path(business["command"][business["command"].index("--target-source") + 1]).resolve():
    raise ValueError("Fake target source differs from the native capture source")
```

Deleting the Qwen gate therefore removed a fidelity guarantee that an existing mechanism covers,
and left the two families asymmetric. After the change nothing tied `--target-source` to the
native run: the only remaining guard, `Path(entry.__file__).resolve().is_relative_to(target)`,
establishes that the entry point came from whatever directory was passed, not that it is the
checkout the native operands were captured against. A fake replay against a different checkout
would have been admitted and its divergence attributed to the simulator.

Correction applied at `target_qwen_fake_work.py:261-263`, using the per-case command row that
both Qwen schemas publish, placed where Dense places it:

```python
target = options.target_source.resolve()
if target != Path(row["command"][row["command"].index("--target-source") + 1]).resolve():
    raise ValueError("Fake Qwen target source differs from the native capture source")
```

No test was added: the gate lives in `main()` behind a GPU and a full target checkout, and the
Dense gate it mirrors has no unit test either.

### Accepted after inspection

**The same removal in the qualifier is correct.** `qualify_target_qwen_operands.py` also lost its
`business["target_source"]` comparison. Here the Dense reference, `qualify_target_dense_operands.py`,
has no such gate at all; `--target-source` only feeds `sys.path.insert` for operand reconstruction.
The removal aligns Qwen with Dense rather than weakening it, so it stands.

**Readiness checks were not weakened.** `prepare_target_dense_overlap_timing_cpu.py` keeps all three
Dense sub-conditions — `production_replay_patch_installed`, `async_work_handle_preserved`,
`ddp_wait_completed_each_reduction`. The hand-maintained frozen-source list is replaced by
`timing.task_module_sources([Path(__file__), *probe_scripts])`, which is what closed the F4 gap of
four unfrozen transitive modules. Dropping the parent process's own `os.environ` mutation while
keeping the values in the child `environment` removes a global side effect the parent never used.

**F1 is wired into production, not only into tests.** `OperandReplay.ddp_bucket_by_tensor` is
populated by the production audit at `target_work_audit.py:255`
(`self.reductions.ddp_bucket_by_tensor = bucket_by_tensor`), and `DenseReductionCapture` is patched
to `OperandReplay`, so the binding reaches the replay on the real path.

### Reviewer clarity correction

`qualify_target_qwen_operands.py` compared the command directory through a conditional that is
true by construction on the non-overlap branch:

```python
directory = case.native_directory() if case.overlap_grad_reduce else Path(row["directory"]).resolve()
if Path(row["directory"]).resolve() != directory:
```

Rewritten to guard the comparison instead of making it vacuous, matching the form already used in
`target_qwen_fake_work.py:228`:

```python
directory = Path(row["directory"]).resolve()
if case.overlap_grad_reduce and directory != case.native_directory():
```

### Deferred

- **`dense_replay` names the Qwen overlap reduction replay.** The readiness key is misleading, but
  it is pre-existing: `target_dense_timing_matrix.py` already consumed `readiness["dense_replay"]`
  at `d7c1fba:317` for the Qwen family and the F4 fix made the producer emit the key the
  consumer reads. It belongs with the wider question of a module named `target_dense_timing_matrix`
  serving two families, not with this change.
- **`target_timing_cases.py` is frozen only on the overlap branch** of the qualifier's source set,
  although the registry now also gates the non-overlap path (`--case` admission, and the ring
  requirement derived from `case.world // (case.tp * case.pp) == 4`). Making it unconditional is
  correct only together with the consumption-time gate narrowing recorded as D6, because
  `target_qwen_fake_work.py:239-241` re-verifies every entry of `qualified["source_sha256"]`
  strictly. Revisit when the narrowing is applied to the Qwen consumption path at merge.
- **20 residual-policy failures** in the whole profiler suite are outside this slice. They bind
  `…/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py` by absolute
  path across worktrees, and that file legitimately changed in commit `99a4e80`. Hashes were not
  refreshed to silence them.

## Verification

Environment: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13),
`CUDA_VISIBLE_DEVICES=`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`,
`--basetemp` under `/data/ycfeng/tmp/qwen-review-1124`. Run from the worktree root.

| Check | Command | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- |
| Required seven-file suite, after the reviewer's corrections | `pytest -q <seven files under tests/unit_tests/profiler>` | all pass | `367 passed, 21 warnings in 38.49s` | PASS |
| Frozen registry and non-overlap submission bytes | `git diff --exit-code d7c1fba -- target_timing_cases.py submit_target_qwen_operands.py` | empty | empty; registry sha256 `f74fa0fb792c6b4ac0702649cf03bd9b46403a9fe7867d52172df91462cc1009` | PASS |
| Whitespace and scope | `git diff --check d7c1fba`; `git diff --name-only d7c1fba` | clean; every path under `tests/` | clean; no path outside `tests/` or `task_memory/` | PASS |
| Dense plan compatibility | `pytest -q -s test_target_dense_timing_matrix.py -k dense_plans_byte_identical` | both plans equal the `d7c1fba` baseline, test not skipped | `2 passed`; dense 132,950 B `9bb4774e…`, dense_overlap 1,512,685 B `0ff0e743…` | PASS |
| New Qwen overlap probe, run independently | `probe_target_qwen_overlap_replay.py --case expert_replicas_overlap` | passed, 32 cases, 5 scalar groups, 24 reductions | `TARGET_QWEN_OVERLAP_REPLAY_CPU True 32 scalar_groups 5 reductions 24` | PASS |
| F1 negative control: drop `bucket_metadata=bucket` in a scratch copy | same probe against the overlay | the original bucket-identity failure | `ValueError: Fake collective bucket identity differs from native` (`dense_reduction_replay.py:302`) | PASS |
| F6 negative control: key scalar groups by members only in a scratch copy | same probe against the overlay | the two-component schedule is lost | `ValueError: Native scalar group or step is absent from the qualified schedule` (`dense_reduction_replay.py:285`) | PASS |
| New probe readable over NFS | `stat -c '%a'` | world-readable | `644` | PASS |
| Compile after correction | `compile(target_qwen_fake_work.py)` | no error | `COMPILE_PASS 3.12.13` | PASS |

Both negative controls were run by replacing one expression in a scratch copy of the module under
`/data/ycfeng/tmp/qwen-review-1124/neg*` and putting that copy's directory first on the import path;
the worktree sources were not modified. They establish that each fix is load-bearing and reproduce
the exact errors Codex reported before fixing them.

### Verification limits

- The whole profiler suite was not re-run here; Codex observed `750 passed, 20 failed` and the 20
  are the pre-existing residual-policy receipts described above.
- The full CPU readiness entry point was NOT RUN by the reviewer. Its first probe calls
  `init_process_group("gloo", ...)`, which this session's network namespace refuses
  (`gloo/transport/tcp/device.cc:186 Operation not permitted`). Codex ran it on the host and
  reported `passed`, 32 measured cases and 1,679 matching hashes; that result is inherited, not
  independently reproduced. The new probe, which needs no process group, was reproduced directly.
- CPU fixtures establish nothing about the unreleased real eight-rank Qwen overlap operands, GPU
  timing, or simulator accuracy. The Qwen native operand release remains the prerequisite, and its
  qualification still needs the operator-selected fixed-ring hypothesis through `--ring-schedule`.

## Outcome

Accepted with the two corrections above applied by the reviewer. Committed on
`trace-fidelity-qwen-overlap`. Merge into the main work branch must preserve the
`dense_overlap` marker `20261121b3formal2` introduced by `99a4e80` on
`trace-fidelity-target-reductions`: the byte-identity requirement D1 pinned
`target_timing_cases.py` to `d7c1fba` here, so this branch holds the pre-bump bytes and must not
win that file. `tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_overlap_matrix_uses_published_layout_and_formal_protocol` also still
asserts the literal `"20261121b3formal"`; the merge takes this branch's version of the file and
reapplies the `case.marker` form from `99a4e80`.
