Ticket 03’s four CP2 operand failures now refuse on the path that admits timing. Three already refused on the original code. The defect was the fourth: replay counted a restored receive as consumed even when the library discarded every returned Work without waiting. The new test reproduced that silent acceptance on `6693d22` and now gets the exact rank and exchange refusal.

The [full report, including commands, frozen input paths and hashes](/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_cp2_operand_refusals.md) is the only new task-directory file.

| Acceptance item | Expected and observed | Result |
| --- | --- | --- |
| Wrong peer | Present an authentic 3→2 receive at rank 0’s 1→0 exchange: `check_step` names the unexpected endpoint and its expected peer before preload. With correct metadata but the other pair’s file, preload refuses the wire digest. | PASS; existing guards |
| Swapped round | Swap rounds 0 and 1 of one backward invocation: `check_step` names the first out-of-order exchange. Swapping only their equal-size files fails the digest check. | PASS; existing guards |
| Missing final gradient | Omitting both final `dkv` rows names the missing endpoint; omitting only the file names the missing receive block. Both refuse before activation. The strict local-send residue exclusion is unchanged. | PASS; existing guards |
| Unconsumed operand | Post and restore the final operand, then omit all its consumer waits. Step 14 now raises `CP rank 0 exchange ('rank1/step14/backward_mb0_i0_r1_dkv_to0.bin', 'irecv'): unused record`. Only steps 0–13 publish completion; the failed run cannot admit timing. | PASS; fixed |
| Correct manifest and existing evidence | The successful CPU control publishes all 15 steps, including repeated waits on both handles. The original four H800 strict reports still pass: 15/15 exact steps, 18 fields per step and 60 pipeline receives per rank. | PASS |

In `tests/integration/megatron_fidelity/context_operand_runtime.py`, `exchange` now leaves each receive in the existing outstanding-endpoint map. `CopyCompletion.wait` retires it once, after the underlying Work succeeds and the consuming stream is ordered after the copy. Repeated waits still order their streams. This lets the existing `end` refusal run before `ReplayOperands.end` publishes a step. No second validator or new manifest field was needed.

`tests/unit_tests/profiler/test_context_operand_refusals.py` and `tests/unit_tests/profiler/fixtures/cp2_step0_inventories.json.gz` are new. They cover released inventory rows, real BF16 files under intact sealed inventories, and a complete installed CPU replay with and without its last consumer. Both fixture inventories must match the formal manifest’s rank-step seals before mutation. `tests/unit_tests/profiler/test_target_dense_timing_matrix.py` now reads the historical case configuration at its frozen simulator path, keeping its source and release checks intact.

Verification used Python 3.12.13, the pinned `megatron-target-685fb8b`, no visible GPU, and a scratch working directory. These are the executed pytest invocations; `$S` was `/data/ycfeng/tmp/codex-implement/71dbd21f-8935-42e2-8766-1720893e87ec/tmp`. The report records the wrapper’s full environment, absolute path expansion and isolation flags.

```bash
bash "$S/cp-tests" new-final test_context_operand_refusals.py
bash "$S/cp-tests" exchanges test_context_exchanges.py
bash "$S/cp-tests" replay test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/cp-tests" matrix test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/cp-tests" historical test_target_dense_timing_matrix.py::test_released_cp2_strict_content_only
```

Observed: **8 + 15 + 49 + 406 = 478 distinct passes**. The separate historical repeat passed and is not counted twice. The same new controls on the old runtime produced the expected single failure: `[unconsumed] DID NOT RAISE`; the other seven passed. The two-rank Gloo work audit passed both cases on each rank. The archived CPU operand probe reproduced its original 60 rank-step certificate, passed copy/wait ordering, and completed 15 steps on every rank in strict and timing-off modes. `git diff --check` passed.

The consolidation worktree was clean at intake but at `d173bfa`, one lead-authored `progress.md` commit beyond the stated `6693d22`. No released input, sibling checkout, protocol, budget or admission rule was modified. No GPU execution, recording or Git mutation was performed.

For review, inspect `CopyCompletion.wait` alongside the final-step omission test and rerun `new-final` and `matrix`. The consumption signal is the library’s successful wait and stream ordering; the manifest cannot prove a later kernel load after a valid wait. No CPU blocker remains. Acceptance and commit remain with Claude.
