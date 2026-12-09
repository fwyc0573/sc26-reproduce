# Ticket 10 — Dense overlap current input and GPU admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Verified original platform stop, partial native output and terminal storage. |
| 2026-12-10 | Executed both CPU preparations, incorporated the reviewed shared sources and verified all four H800s at startup, and armed the CPU successor. |

The first integrated preparation of `dense_overlap` rank 0 strict refused the released 60-rank-step qualification: the old `target_work_audit.py`, `target_timing_cases.py` and `audit_old_dense_work.py` hashes differ. Neither the historical native nor CPU owner was edited. The old host-only capture of 65/65/1/1 buckets per measured ordinal cannot establish a compute-relative launch offset.

**Review and response.** One independent, read-only AGY review of the route at `49243a8` (Gemini 4 Carbon Medium, `timeout 1800s`, exit 0). Raw review/prompt: `/data/ycfeng/tmp/dense-overlap-phase-m-20261210-XItn8y8z/route.{md,txt}`. No CC call or runtime-error review. Verified the review's shared-CMD mismatch: preview `20261210clk1` had `faac77e4…` and was never registered. Integrated D1's already measured `32947a1` CMD byte-for-byte and its native reader, plus the existing Dense fit publication, operand task and device checks through `13153ef`. Independently matched both original Qwen submissions' digests and actual capture pins. The report's suggestion to submit formal Qwen units immediately does not satisfy the real planner: all three cases refused missing elapsed bounds. The new 30-minute setting is for reviewers only. Backend admission determines capacity; no replacement 128-card task ceiling was added. Formal replay always requests one GPU per unit. No historical run, budget or failure was promoted.

**CPU environment and commands.** Local `kun-workspace-vgen2`; `W=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-overlap-current`; `C=${W%/*}/trace-fidelity-cp2-consolidation`; `D=tests/integration/megatron_fidelity`; `R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`; `H=${W%/*}/trace-fidelity-target-reductions/$R`; `S=/data/ycfeng/tmp/d10clk2-readiness`, `A=/data/ycfeng/tmp/d10clk1-readiness`; `T=/data/ycfeng/tmp/megatron-target-685fb8b`; `PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13); SDK Python 3.10.6. Run from `$W` unless indicated.

```bash
(cd "$C" && "$PY" -B "$D/prepare_phase_m_allocation_measurement.py" --case dense_overlap --rank 0 --unit strict --marker d10clk1 --qualification-report "$H/target_dense_overlap_operands_20261121b3inputsb.json" --prerequisite-records "$H" --task "$C/$R")
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR="$S" TORCHINDUCTOR_CACHE_DIR="$S/inductor" PYTHONPATH="$T:$W" SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 600s systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B "$D/prepare_target_dense_overlap_timing_cpu.py" --case dense_overlap --target-source "$T" --temporary-directory "$S/probes" --native-cpu-output "$R/target_dense_overlap_operand_cpu_20261210clk2.json" --output "$R/target_dense_overlap_timing_cpu_20261210clk2.json"
PYTHONPATH="$W/$D" "$PY" -B "$S/price.py"
bash "$S/env.bash" "$S/mount.py"
"$PY" -B "$D/probe_qwen_capture_prefixes.py" "$C/megatron/profiler/cmd.py" megatron/profiler/cmd.py "$R/phase_m_qwen_nonoverlap_20261209_rank1_capture_cost.json.gz"
```

Each marker used fresh output paths. New CPU evidence: four prepared ranks with four microbatches each; 1,661 argument pins; 16 capture, 16 gradient-bucket and two pipeline replay fixtures; 1,728 readiness pins; 1,832 plan pins. The current CMD reproduces both invalid-prefix refusals and the measured marker geometry on 20 rank/repetition steps using synthetic clock durations. CPU fixture measurements do not establish hardware timing. See [source, reference and refusal evidence](phase_m_dense_overlap_20261210_current_inputs.json).

The original exact case used 5,623 container seconds. A fresh read of its exclusive personal directory found 3,048 files / 520,497,668,442 logical bytes; largest file 20,641,258,927 bytes. At preparation the new `20261210clk2` directory was absent. Budget: 120 minutes from first observed Running, 562 GiB (historical footprint plus four simultaneously written maximum-size files rounded up), 4 H800 / 32 CPU / 256000 MiB, attempt 0 only. This is a spending cap, not a prediction of new run time or storage. Collection is timing-off; its terminal release precedes CPU content qualification and the timed native and replay stages.

**Live admission and worker start (2026-12-10 HKT).** The original `exp-1210-024817-726270` / `8d9feaef-86fb-48a4-8ef5-d6a033fcbe44` entered Running on `gpu-h800-0202`. The owner and a separate personal SDK read agree on its UID, creator, unchanged plan, single replica, zero restarts, image, local mount and 4 H800 / 32 CPU / 256000 MiB. The worker's four distinct `nvidia-smi` device IDs, resource quantities and node are in [the startup record](phase_m_dense_overlap_20261210_native_start.json). The lock admitted 0 existing + 4 requested; the ledger binds attempt 0 to this UID and rejects attempt 1. Startup is not a terminal or numerical result.

```bash
bash "$S/env.bash" "$S/watch.py"   # original persistent watchdog
bash "$S/env.bash" "$S/owner.py"   # original persistent launcher; do not repeat
bash "$S/follow.bash"              # already waiting; do not repeat
bash "$S/env.bash" "$S/start_evidence.py"  # actual personal SDK and worker verification
```

The sequencer waits for both original exit codes, independently checks release, four rank audit hashes, the authoritative bucket layouts and the native business digest. Its CPU owner uses the same evidence with 0 GPUs, 16 CPUs and 64000 MiB; the cloud output must be absent. Its terminal readback compares the qualification digest, initial states, each pipeline operand and every participating native reduction ordinal before calling the real rank-0 strict planner (preparation only). This path has been armed and syntax-checked; only native startup has been observed at this checkpoint. Raw logs and scripts are in `$S`.

CPU verification: `$A/shared-tests.log`: 164 passed in 431.00 s (one pre-existing invalid-escape warning in `sim_parallel_state.py`). `$A/tests.log`: 58 passed, two prior assertions failed; after updating the obsolete ceiling expectation and one mock signature, `$A/tests2.log`: all three affected parametrized cases passed in 5.87 s. No numerical test or accuracy threshold was changed.

Independent Ticket 09 check: the two rank-5 strict diagnostics, with the released Qwen operand report from its original checkout, both refused the old shared CPU readiness. Comparing its checkout-relative observed source pins to this checkout identified one changed file, `target_timing_cases.py`. Both fresh native-reference pins still match. These are separate from the three formal per-unit elapsed-bound refusals above. No Qwen diagnostic budget or GPU was used by this check. Reproduce from `$W`:

```bash
a=${W%/*}/phase-m-qwen-operand-provenance/$R
"$PY" -B "$D/prepare_phase_m_allocation_measurement.py" --case expert_replicas --marker d10s1e --rank 5 --unit strict --qualification-report "$a/target_qwen_expert_operands_20261208archive1.json" --prerequisite-records "$C/$R" --task "$C/$R"
"$PY" -B "$D/prepare_phase_m_allocation_measurement.py" --case tensor_parallel --marker d10s1t --rank 5 --unit strict --qualification-report "$a/target_qwen_tp_operands_20261208archive1.json" --prerequisite-records "$C/$R" --task "$C/$R"
```

Dense `exp-1210-024817-726270` stopped at 03:17:29 HKT on December 10 after the storage watcher’s 18 s SSH scan timed out; `rjob_stop.sh` returned 0. Native log: 10/15 iterations. Terminal inventory: 403,663,914,485 bytes, 2,208 files, below the 562 GiB limit. Both RJob and replica were Stopped; container exit code unavailable. Launcher/watcher/follower exits were 1/0/1. No successful native release, CPU qualification or replacement. [Original stop and cloud readback](phase_m_dense_overlap_20261210_clk2_stop.json).

Reproduction evidence: `/data/ycfeng/tmp/d10clk2-readiness/{rca-exact-dense,dense-partial.json,archive-dense-stop.py}`. The exact-job collector completed eight query groups. Native 15-step acceptance: FAIL. The last successful running storage sample was 396,750,347,896 bytes. The absence of terminal container exit evidence is preserved.
