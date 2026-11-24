# Assignment: make `expert_replicas_overlap` reachable downstream of its native capture

## Goal

The Qwen overlap timing case `expert_replicas_overlap` can already be captured natively, but nothing downstream of that capture accepts it. Close that, so that when the 8-H800 Qwen overlap operand capture is released, its operand qualification, fake-replay CPU readiness and fake timing matrix run without further code work — the same route `dense_overlap` now has.

This slice is CPU-only. Do not submit any RJob, do not run any GPU work, and do not touch the cloud volume.

## Why now, and what is already done

`dense_overlap` was built first and is in flight; its native operand capture is queued on 4 H800. The Qwen case is next in the plan, and its remaining work is entirely code, so it can be prepared while GPUs are unavailable.

Verified ready, do not rebuild:

- `capture_target_native.py` resolves the audit through `NATIVE_WORK_AUDITS[args.num_experts]` and forwards `overlap_case`; `target_qwen_work_audit.py::NativeQwenWorkAudit` accepts it and validates the resolved arguments against the case's `overlap_grad_reduce` and `ddp_bucket_size`.
- `prepare_target_overlap_cpu.py --case expert_replicas_overlap` passes on the host at world 8 with one `--overlap-grad-reduce` and `--ddp-bucket-size 40000000`; its released report is `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_expert_replicas_overlap_operand_cpu_20261121b3inputsb.json`.
- `submit_target_overlap_operands.py` already sizes the case at 8 H800.
- `target_qwen_fake_work.py` already derives its `--case` choices from the registry by family, so it admits `expert_replicas_overlap` already.

## The three gaps to close

1. **Matrix routing order.** In `target_dense_timing_matrix.py` the per-row branch tests `if case.overlap_grad_reduce:` before `elif case.family != "dense":`, so a Qwen overlap case is routed to the Dense `target_dense_fake_work.py`. The family has to decide the entry point, and overlap has to decide the extra arguments.
2. **Qwen operand qualifier.** `qualify_target_qwen_operands.py` declares `choices=("expert_replicas", "tensor_parallel")`. It needs to admit the overlap case and to reconstruct overlap operands the way the Dense qualifier now does: per-bucket layout binding, and the scalar schedule that the overlap replay path consumes. Read `qualify_target_dense_operands.py` for the released Dense semantics, and keep the existing non-overlap Qwen semantics unchanged — the released `expert_replicas` and `tensor_parallel` evidence must still qualify under the same rules it was produced with.
3. **Fake-replay CPU readiness.** `prepare_target_dense_overlap_timing_cpu.py` asserts `case.name == "dense_overlap"` and runs Dense gradient-bucket and Dense replay probes. The Qwen case needs the equivalent readiness over the Qwen replay path, writing a registry-bound report at the path the registry already derives (`case.evidence()["readiness"]`).

## Approach constraint that matters

All three are caller-side branches keyed on `overlap_grad_reduce` alone, when the real classification is family plus overlap. Move that decision into the registry or a table so that the next timing case costs one registry entry instead of edits in three callers. `target_qwen_fake_work.py` is the pattern to follow. Do not introduce a second way to express a case's identity, and do not add a branch for a case the registry cannot produce.

## Scope

- Write scope is this worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-overlap`.
- Expected files are the three above plus `tests/unit_tests/profiler/` tests and whatever registry or shared timing module the classification belongs in. Choose the actual files yourself.
- Do not change released evidence, and do not change the `dense_overlap` route's behaviour. The Dense native capture now in flight was submitted from `d7c1fba`; this branch must not need that capture to be re-run.
- Do not submit RJobs, do not read or write `/mnt/codesign-exp`, and do not run Git commands that change branches.

## Acceptance

1. `target_dense_timing_matrix.py --case expert_replicas_overlap` produces a plan whose rows invoke `target_qwen_fake_work.py` with the overlap case, with the per-rank expectations derived from the native bucket layout, for all 8 ranks × 3 repetitions × 4 modes. Verify with a unit test that does not need the native report, using the registry's evidence hooks.
2. `target_dense_timing_matrix.py --case dense_overlap` and `--case dense` produce byte-identical plans to those from `d7c1fba` for the same inputs. Prove it, and say how.
3. The Qwen CPU readiness entry point runs for `expert_replicas_overlap` on CPU and writes a report with `passed`, `execution_completed`, `case`, its probe results and `source_sha256`. Run it; if gloo cannot bind in your sandbox, say so and give the exact command for the host.
4. `qualify_target_qwen_operands.py` admits `expert_replicas_overlap` and the overlap reconstruction is unit-tested against a fixture that mirrors the real record shape. State plainly which parts cannot be verified without the real 8-rank operands.
5. These selections pass: `pytest -q tests/unit_tests/profiler/test_target_timing_cases.py test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_qwen_operands.py test_target_qwen_operand_submission.py test_dense_reduction_replay.py test_target_full_profile_fake.py`, plus any test you add. Report the counts.
6. `git diff --check` is clean and every changed path is inside this worktree.

## Expected return

A report with: what changed in each file and why; where the family-plus-overlap classification now lives and what the next case costs; the commands you ran with their actual output counts; proof for acceptance item 2; what remains unverifiable until the Qwen native operands exist; and anything you judged out of scope.
