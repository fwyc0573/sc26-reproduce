# Review record

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-26 | Second entry: review of the basis for pricing context-parallel attention (request `738ae214`). `changes_required`; the lead's device-only recommendation was rejected, and issue placement must enter the model rather than being carried as a labelled host term. |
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

---

# Review record: the basis for pricing context-parallel attention

## Component and scope

Component: ticket 03's attention budget for case `dense_te_cp2`, specifically **what observable
should price it** after two successive host-elapsed instruments were refused by their own
pre-declared gates. Request `738ae214-ddda-47fc-bbaa-a678efb6e079`, reviewer
`gpt-6.2-astra-azure-sys-bg` at effort `xhigh`, 2026-11-26. Design and evidence review, not a code
review. Full report:
`codex-review-738ae214-ddda-47fc-bbaa-a678efb6e079/review.md`.

Inspected: the sealed pilot plan, verdict and all 58 receipts; the v1 and v2 pilot reports; the
budget and budget-analysis modules; the simulator's context-attention graph and engine scheduling;
the formal admission rule and its v5 artifact guard; tickets 01 to 04; `requirements.md` and
`plan.md`. The reviewer reproduced the archived verdict byte for byte and recomputed the pilot's
statistics from the sealed files.

The lead's question offered four options: (a) price from device-side activity, (b) price from a
coarser aggregate, (c) keep host elapsed with a redesigned experiment, (d) something else. The lead
recommended (a) with the host component carried as a separate labelled term, and asked the reviewer
to attack it.

## Outcome

**`changes_required`. The lead's recommendation was rejected as stated.** The adopted answer is (d):
price each role's **device service** from its owned kernel and local memory-operation intervals, and
model **when a rank can issue work** as a distinct thing from how long its device executes that work.
Marker-free replay aggregates become independent constraints on that model rather than a price in
their own right. If the issue timing cannot be identified or bounded tightly enough, publish the
device results and leave elapsed scheduling explicitly unqualified. Option (c) as proposed — more
repetitions of the same instrument — is not to be repeated with an allocation.

## Findings and the lead's disposition

**F001, P1 — a separately labelled host term cannot set the exchange post or the consumer's start.
Accepted; this is the finding that defeats the lead's recommendation.** The reviewer ran the
production context-attention graph with identical device roles and the same 6 ms of local time placed
either before the first exchange post or after attention. With both ranks ready, rank 0 finished at
16 ms either way. With the peer arriving at 12 ms, rank 0 finished at 19 ms versus 25 ms, and the
two-rank maximum at 22 ms versus 25 ms. Both placements match the parent aggregate exactly. So a
parent total — however repeatable, and however exactly the kernel price is measured — does not
identify where inside the parent the host issued its work, and the graph's scheduling result depends
on exactly that. Carrying the host component as a labelled annotation beside a device price therefore
cannot predict the step; the placement has to enter the model. This also explains why the formal
admission rule already refuses the historical `qualified-cp-role-medians-v5` artifact even when it is
marked transferable, and that guard stays.

**F002, P1 — the "93% host time" reading mixes two executions and prices the wrong unit. Accepted.**
The lead divided a one-GPU diagnostic's forward parent compute union by a separate four-rank native
structural capture's CMD span. The reviewer's recomputation shows the 3.7 ms covers a whole forward
parent across 16 invocations including non-attention work, that the per-invocation owned device
duration is about 0.032 ms against a 1.77 ms host window, and that the backward parent is about
18.4 ms, so no forward-derived fraction transfers across phases. Counting every recorded device
operation in the same windows regardless of owner raises 0.032 to only 0.034 ms, which rules out a
large role-classification omission for those replay traces. What survives is that device execution is
sparse **in the profiled replay**; the native host fraction is not identified, and "scheduler jitter"
was never measured, since the diagnostic had CPU sampling and context-switch tracing disabled. The
pilot report has been corrected accordingly.

**F003, P2 — the control failure was generalized too far, and no device repeatability test was run.
Accepted.** "Marker-free" means without the attention observer, not with tracing off, and the
compared quantity is a whole forward or backward CMD inclusive of exchanges and waits. The eight
designated control/control strata come from four launches per rank, and a stratum's four cells are
four microbatches of one step, so they measure within-launch spread. The 1.474 ms placement figure is
the spread of landmark coordinates relative to the parent origin across reused runs, not single-kernel
noise. Also `price_freeze`'s refusal is the initial state for a sensitivity that was never
established, not an observed sensitivity above 2%. The refusal and the decision against another
unchanged pilot stand; the claims around them are now narrowed.

**F004, P3 — four numbers in the pilot report were wrong. Accepted and corrected.** 40 strata not 20,
5,114 dispatch refusals not 5,626, 512 correction-release refusals not 1,280, and a marker-free cell
range of 40.84 to 78.33 ms not 41 to 62 ms. The lead re-verified each directly against
`verdict.json` rather than taking them on trust, and recorded the before-and-after in the pilot
report's own corrections table.

## Remediation and verification

Done in this change: the pilot report
`test_report_2026-11-26_cp_attention_elapsed_v2_pilot.md` was rewritten with the four corrected
numbers, the two narrowed claims and an explicit corrections table; the reviewer's recomputed medians
are attributed to the review and marked as not independently re-derived by the lead.

Next, and in this order: propagate the plausible issue placements and peer-release policies through
the actual graph using the data already held, to find out which missing measurement could change the
answer. Only a boundary that the propagation shows to be decisive justifies further instrumentation,
and only after the deliverable's target shape is settled.

Open for the user, because it changes ticket 03's scope: the reviewer holds that sequence length 256
is a valid registered target and a legitimate short-context control, that nothing in the evidence
shows a longer sequence would pass, and that the representativeness question is answered by naming
the intended deliverable rather than by the idle fraction. The three candidate deliverables are a
device-cost characterization at 256, an elapsed prediction at 256, or a prediction for a named
training shape; only the last requires a new registered case, its own CP1 control and its own
qualification, and the first does not close ticket 03 as written.
