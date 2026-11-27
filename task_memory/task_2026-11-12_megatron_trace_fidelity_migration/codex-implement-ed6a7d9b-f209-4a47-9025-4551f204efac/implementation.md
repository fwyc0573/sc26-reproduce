**Outcome.** Strict Dense replay now delivers rank 0’s recorded train, validate, and test bits at the pinned target’s dataloader broadcast. In the CPU two-step PP4 pilot, interior ranks 1 and 2 each completed both native steps, with four forwards, four backwards, and one optimizer update per step. The existing refusal for unconsumed native steps is unchanged. All five acceptance items passed on CPU; hardware qualification remains with Claude.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch `trace-fidelity-cp2-consolidation`, HEAD `ab435959138ced587dc85ccf897b6e4043ec1c28`. No pre-existing tracked edits were reported. Changes are confined to `tests/integration/megatron_fidelity/` and `tests/unit_tests/profiler/`. The pinned export has no Git metadata; I verified its `pretrain_gpt.py` and `megatron/training/training.py` digests against both local PP4 native submission records for commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.

**Changes and evidence binding.** Below, `H` denotes `tests/integration/megatron_fidelity/` and `U` denotes `tests/unit_tests/profiler/`.

| Changed file | Behavior |
|---|---|
| `H/target_dataloader_flags.py` **(new)** | `capture_dataloader_flags` records the root operand before transport, each rank’s tensor after transport, and its effective flags after the target updates its arguments and `TrainState`. `replay_dataloader_flags` compares rank 0’s recomputation and copies the qualified send into other ranks’ original tensors. `_at_setup` recognizes the loader’s direct call on its local `flags` object, checks source, WORLD group, synchronous mode, shape, dtype, current device, and rank, and enforces one delivery. It calls the original transport and returns its result. |
| `H/capture_target_native.py:227` | Installs the recorder for Dense native operand audits and adds its source digest to the native rank receipt. |
| `H/context_operands.py:26` | Includes the helper in the CP operand source manifest alongside the other recorder and replay sources. |
| `H/qualify_target_dense_operands.py:131` | Checks every bound rank audit’s received bits against rank 0’s send, then writes `dataloader_flags_sent` to the existing qualification JSON. |
| `H/target_dense_fake_work.py:210` | Validates the flag evidence after the existing case, native business, qualification, and rank-audit binding checks. Installs the same delivery in the strict audit and timed replay paths. |
| `U/test_pp4_operand_qualification.py:249` | Replaces unconditional fixture training with the pinned loader decision. Exercises the existing 15-step CP1/CP2 windows and adds the two-step CP1 pilot. |
| `U/test_dataloader_flags.py` **(new)** | Tests PP2 boundary stages, mixed raw bits, an explicit validation override, a nested same-shaped broadcast, transport return preservation, refusal cases, and the existing step-exhaustion guard. |

The native record lives in `<native>/samples/audit/rank<N>.json` under `dataloader_flags`. Its fields are `src: 0`, `received: [train, valid, test]`, `effective: [train, valid, test]`, and, **only on rank 0**, `sent: [train, valid, test]`. Values are integer bits. The existing business publication hashes each audit; qualification binds the business digest and publishes the verified source operand. Replay reads the selected rank’s bound audit and that qualification. The fields are additive: no receipt version or launcher argument changed, and absent bits are never inferred.

**Verification.** Python 3.12.13, CUDA hidden, scratch-backed caches. The following commands reproduce the executed checks (`U` below is the absolute test-directory argument):

```sh
source /data/ycfeng/tmp/codex-implement/ed6a7d9b-f209-4a47-9025-4551f204efac/tmp/test-env
U="$H/../../unit_tests/profiler"
suite=("$U/test_pp4_operand_qualification.py" "$U/test_dense_reduction_replay.py" "$U/test_target_overlap_operands.py")
cd "$S"
"$P" -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider -q "${suite[@]}"
"$P" -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider -qx "$U/test_pp4_operand_qualification.py::test_qualify_and_consume_both_boundaries[cp1-pilot2]"
"$P" -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider -q "${suite[@]}" "$U/test_dataloader_flags.py"
```

- **PASS, pinned target:** baseline **56 passed**. The new focused pilot passed independently (**1 passed**, absent at baseline). The expanded suite passed **78** tests, then **79 passed, 0 failed** after adding the native raw-versus-effective override case. Final log: `/data/ycfeng/tmp/codex-implement/ed6a7d9b-f209-4a47-9025-4551f204efac/tmp/final-pinned.log`.
- **FAIL, worktree-first comparison:** from the working root, ran `"$P" -B -m pytest --noconftest -p no:cacheprovider -q tests/unit_tests/profiler/test_pp4_operand_qualification.py tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_target_overlap_operands.py`. Before: **48 passed, 2 failed, 6 errors**. After: **48 passed, 2 failed, 9 errors**. The three additional setup errors are the three new pilot parameterizations encountering the same existing circular import of `get_forward_backward_func` from the worktree’s `megatron.core.pipeline_parallel`. All three pass with the pinned target first. The full profiler and fit-screen suites were not run.
- **PASS, diff checks:** `git diff --check` and `git diff --exit-code HEAD -- tests/integration/megatron_fidelity/target_dense_replay.py` both exited 0.

| Acceptance item | Observed result |
|---|---|
| 1. Native evidence | **PASS.** Inspected the four CPU pilot rank audits and qualification: root alone recorded `sent`; every `received` matched it. A PP2 test separately captured raw `[1,0,0]` and effective `[1,1,0]` with an explicit validation override. |
| 2. Target owns the decision | **PASS.** With PyTorch’s CPU `FakeStore`, a receiver starting at `[0,1,0]` got `[1,0,1]` in the allocated tensor. The pinned target produced effective `[1,0,1]` without an override and `[1,1,1]` with one. Rank 0 rejected a miscomputed send without changing its tensor. A nested broadcast with the same shape and source passed through. |
| 3. Refusals | **PASS.** Tests asserted the exact messages below. |
| 4. Interior PP4 steps | **PASS.** The inspected strict rank 1 and 2 audit files each contained `(forward, backward, optimizer)` counts `[(4,4,1), (4,4,1)]`. Pipeline receives and native step inventory were consumed. |
| 5. Existing step guard | **PASS.** Leaving two steps unconsumed still raises `Fake pipeline schedule did not consume all native steps` at `target_dense_replay.py:156`. |

Exact tested flag refusals:

```text
Dataloader flags rank 1: native recording predates the dataloader flag record; record again
Dataloader flags rank 1: qualification lacks the native rank 0 flag send; qualify the new recording
Dataloader flags rank 1: native flag source rank is not 0
Dataloader flags rank 1: expected source rank 0, got src=2
Dataloader flags rank 1: expected WORLD group
Dataloader flags rank 1: expected shape [3]
Dataloader flags rank 1: expected dtype torch.int64, got torch.int32
Dataloader flags rank 1: expected current cuda device, got cpu
Dataloader flags rank 1: expected synchronous broadcast
Dataloader flags rank 1: repeated dataloader flag broadcast
Dataloader flags rank 1: unconsumed dataloader flag broadcast at end of setup
Dataloader flags rank 1: unconsumed dataloader flag broadcast at end of run
Dataloader flags rank 0: recomputed rank 0 send differs from native
Dataloader flags rank 1: native receive differs from rank 0 send
```

**Hardware and review handoff.** Both existing full-depth PP4 pilot qualifications lack `dataloader_flags_sent`. To use the repair, refresh the source-bound CPU preparation, repeat the all-rank `--audit-work` native operand recordings for `dense_te_cp1_s4096_pp4` (4 ranks) and `dense_te_cp2_s4096_pp4` (8 ranks) with `--pilot-steps 2`, then qualify and release those new recordings before replay. Use fresh evidence slots: the launcher rejects an existing native marker. The same recapture rule applies to any older Dense recording selected for strict replay, including PP2. With new records, PP2 boundary stages retain their native decisions; low-level tests that never enter dataloader setup do not need fabricated records.

For review, inspect `_at_setup`, the order of root comparison/original call/receiver copy in `deliver`, and the all-rank check in `qualify_dataloader_flags`; rerun the pinned-target suite above. **NOT RUN:** GPU/NCCL execution, job submission, and memory measurement. The CPU results establish control flow and inventory consumption, not numerical repeatability or a fit verdict. I003 cause B and the historical screen verdict remain separate. No commits or task records were changed.
