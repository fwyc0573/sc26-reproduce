# Ticket 09: Dense operand capture on the current recorder

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-09 | Verified the four-rank CPU preparation, qualification handoff, candidate spending and real SDK template. |

The isolated `phase-m-dense-current-operands` source uses `20261208densecurrent1` for its Dense operand capture, independent qualification and CPU readiness. Its formal timing marker is unchanged. The original Qwen jobs and consumer use their original registries. The scheduled capture writes uniquely named local outputs to the integration task; the independent qualification from the isolated source can consume that task explicitly. The CPU checks below do not establish any new GPU output or formal timing cell.

**Source and acceptance evidence.** `phase_m_dense_20261209_operand_capture_preflight.json` identifies the argument report, four original rank files, registered rejection paths, SDK resources and proposal; `target_dense_operand_20261208densecurrent1_plan_prepared.json` preserves the complete pre-submission plan. Both the default publication and explicit integration publication use identical source hashes, input bytes, command and cloud path; only their four local output paths differ. Each native/qualification/verified filename resolves through the registry. The unaltered real qualification entry correctly refuses until the new owner exists.

Before the fix the actual producer accepted both the old `20261207flags1` CPU report and an unrelated filename; the current independent qualifier requires the original registered filename. The old release function also deleted `qualification_sha256`, an input from the plan that the next consumer requires. The new producer checks the filename and recorder sources, the worker checks its registered marker/store, and release checks the original plan, worker report and input digest. The terminal fixture passes through the real release function and the downstream recorder check; mismatched worker readback leaves the freeze unreleased. Historical receipts were never edited. Using the historical Dense owner alone on the new registry still fails the shared Qwen readiness source digest; the existing integration consumer passes with its original owner, 110 test nodes and seven probes. The two original Qwen jobs were Running with no restart at 00:02 HKT.

**Validation.** `kun-workspace-vgen2`, local native Python 3.12.13 and StepMind SDK Python 3.10.6. Define `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-current-operands`, `N=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-current-operands`, `R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, `D=tests/integration/megatron_fidelity`, `T=/data/ycfeng/tmp/megatron-target-685fb8b`, `PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python`. From `$N`:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR="$S/tmp" TORCHINDUCTOR_CACHE_DIR="$S/tmp/inductor" PYTHONPATH="$T:$PWD" SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 600s systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B "$D/prepare_target_overlap_cpu.py" --case dense --target-source "$T" --temporary-directory "$S/cpu-args" --output "$R/target_dense_operand_cpu_20261208densecurrent1.json"
"$PY" -B "$D/submit_target_overlap_operands.py" --case dense --cpu-qualification "$R/target_dense_operand_cpu_20261208densecurrent1.json" --plan-only > "$S/default-plan.json"
PYTHONPATH="$PWD/$D" "$PY" -B "$S/plan.py"
"$PY" -B -m pytest -q --disable-warnings --noconftest --basetemp="$S/operand-tests" tests/unit_tests/profiler/test_target_overlap_operands.py tests/unit_tests/profiler/test_target_timing_cases.py::test_dense_operand_evidence_names_bind_fresh_receipts_without_copying
bash "$S/env.bash" "$S/mount.py"
```

PASS: 4/4 native parameter readbacks and 1,661 SHA values; 1,832 source/input pins for one 15-step capture; 29/29 focused tests. The full `test_target_timing_cases.py` run yielded 203 passed and 12 failed; the same 12 node IDs failed unchanged in `phase-m-qwen-operand-intake` because their mocked Qwen fixtures omit the registered archive qualification plan. This broad suite is not green. See `case-tests.log`, `baseline.log`, and `operand-tests.log`. Actual Qwen archive checks were run separately, with no replacement or modified readiness.

**Resource basis.** Original UID `bb2da58e-6abb-4283-b80c-812020219f8c`, 2,071 container seconds, 2,343.286 seconds from reservation to release, 1,128 files and 520,488,789,135 final logical bytes. Candidate: one 4-H800/32-CPU/256000-MiB allocation, 45 min from first Running (180 GPU-min, 1,440 CPU-core-min), 562 GiB across the full exclusive directory, no replacement. Time rounds original reservation-to-release up to a quarter hour; storage adds four copies of the largest original file before rounding up to GiB. The original cap was 105 min / 2 TiB. Actual SDK serialization saw H800/codesign, local NFS plus cloud mount, nonpreemptible and 0+4/8. The new path was absent. These are spending ceilings, not observed future use or formal elapsed bounds. No Qwen eight-GPU window can overlap. Preserve all original data on terminal failure.
