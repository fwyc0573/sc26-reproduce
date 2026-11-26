**Outcome.** The whole-rank replay job has been replaced by one strict job and three repetition jobs per rank. A fresh `dense_te_cp1` plan generated on CPU produced all eight expected dry runs. The final CPU suite passed **439 tests**; the unchanged Q6 arithmetic suite passed **32/32**. No GPU job, platform client call, cloud-volume inspection, commit, or task-record update was performed. Final acceptance and live execution remain with Claude.

**Working root and evidence.** All changes are in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-timing-units`. The worktree was clean on entry. Its actual HEAD is `1a43d04`, the assignment-record commit following the specified `92d80f6`; the relevant implementation and tests were identical at the two revisions. I used review `a52ba106`, its request, and its cited requirements, plan, tickets and incident records. The old CP1 marker remains untouched: rank 0 stopped with 8/12 timing commands and no release; rank 1 succeeded with 12/12 and a release. Neither rank contributes a replay artifact to the new matrix. The separately released native timing reference remains `20261125cp1formal`.

**Unit and release contract.** A schema-v2 plan freezes the case, marker, native and qualification references, source hashes and aliases, rank inputs, protocol, resource class, and unit membership. For each rank, `strict` contains one untimed state replay. `rep0`, `rep1` and `rep2` each require that rank’s released strict certificate and contain exactly `off → on → nvtx → on_nvtx`, as fresh invocations. Each invocation retains five warm-up and ten measured steps. Attempts use `rank<R>/<unit>/attempt<A>` under the marker’s cloud directory. Attempt 0 exists in the plan before any submission; one eligible loss permits attempt 1 in a new directory.

The CP1 strict estimate is **55 minutes**: the observed 45.47 minutes to first timing plus 9.53 minutes of margin. The repetition estimate is **104 minutes**: four commands at the observed upper end of 24 minutes, plus eight minutes for startup, I/O, hashing and publication. The observed 138.86 minutes for two repetitions is supporting operational evidence. These are elapsed-time estimates, not scientific sample values. A missing estimate or one over **105 minutes** refuses the plan; exactly 105 is admitted.

Every receipt identifies the case, marker and plan SHA, plus rank, unit and attempt where applicable. A unit release links by path and SHA-256 to the selected submission and worker report, strict certificate or loss decision as applicable, initial-state digest, placement and independently checked terminal evidence. The worker seals log, business report and raw trace at command completion, plus the profile when required; strict seals its business and audit. The rank manifest binds exactly four unit releases and their placements. The matrix manifest binds every rank, the registered native marker and reference digests, qualification, and the producer artifact path-to-digest index. Manifests are published exclusively. Logical rank and matrix manifests do not claim to be platform jobs.

**Files changed.** Here `H` is `tests/integration/megatron_fidelity`, `U` is `tests/unit_tests/profiler`, and `P` is `tests/unit_tests/performance`.

| File and review location | Change |
|---|---|
| `H/target_timing_cases.py:239` | Registered estimates, limit, replacement policy, task ceiling and device/runtime class. The worker checks H800 model and PCI device ID, driver, image, mounted Python and library versions, and CPU/thread allocation. |
| `H/target_dense_timing_matrix.py:435,482,509,551,645` | Preserves hash-bound historical prerequisites across checkouts; builds and validates new units, exact rows, protocol and source freeze; publishes fresh plans under the shared marker guard. |
| `H/target_timing_admission.py:15,40,89,139` **(new)** | Enumerates participating worktrees, locks admission through reservation, reconciles allocations and node exclusions, and checks peer timelines at release. An unnamed historical owner is exempt only with closure evidence that it created no jobs; an outstanding reservation still blocks. |
| `H/submit_target_dense_timing_matrix.py:112,174,195,214` | Submits one identified attempt, verifies serialized resources and node exclusions, binds job and replica UIDs, and records terminal evidence. Offline dry runs emit the worker and child command lists without creating a reservation. |
| `H/run_target_dense_timing_matrix.py:18,40,95` | Rechecks the strict dependency, inputs and board before timing; checks node, UUID and runtime around each invocation; seals outputs; stops at the first failure and preserves `NOT_RUN` rows. Hashing stays outside measured intervals. |
| `H/target_timing_release.py:22,45,80,159,187,257,271` **(new)** | Derives effective attempt paths and validates strict state, owner membership, loss chain, artifacts, rank coverage and matrix coverage. Both Q6 entry points use the same resolver. |
| `H/release_target_dense_timing_matrix.py:49,73,146` | Implements `unit`, `loss`, `rank` and `matrix`. Unit release checks live owner/replica identity, success, single terminated container exit zero, zero restarts, image, mounts, allocation, isolation and worker evidence. Loss decisions preserve terminal and interruption evidence. |
| `H/submit_target_dense_q6_analysis.py:34,120` and `H/analyze_target_dense_q6.py:56,617` | Require the frozen plan SHA for replay analysis; bind the selected release chain in the CPU plan; verify mounted bytes before analysis and expected digests on consumption. Analysis records per-repetition placement alongside the existing unnormalized results. Removed the partial-formal preview that opened unreleased plan paths. |
| `U/test_target_dense_timing_matrix.py:173,234,734,940` | Reworked whole-rank preparation, strict preflight, baseline, socket and launcher expectations; added release, placement, duration, race, replacement, corruption, allocation and historical-owner coverage. |
| `U/test_target_dense_q6_launcher.py:90,214` and `P/test_target_dense_q6_pipeline.py:75` | Replaced filename-based authorization tests with release-membership checks; retained relative-policy coverage. Added the successful two-rank comparison fixture with rank 0 repetition 1 replaced. |
| `U/test_target_timing_cases.py:76,118,344` and `U/test_target_overlap_simulation.py:385` | Adjusted four existing tests of the touched tools under the acceptance rule allowing changes where the whole-rank path was replaced. They retain logical-row, socket, native-source and parser coverage and now refuse unestimated or unreleased replay. These are the only changed paths beyond the initially enumerated expected files. |

The adjusted expectations in the named suites were `test_overlap_matrix_uses_published_layout_and_formal_protocol`, `test_overlap_worker_requires_exact_strict_state_preflight`, `test_worker_socket_paths_fit_unix_limit`, `test_launcher_wraps_templates_preserves_h800_and_records_absent_jobs`, `test_prepare_qwen_overlap_matrix_uses_shared_complete_prerequisites`, and the old byte-identical whole-plan test, now a logical-row baseline test. The Q6 launcher’s old all-terminal, missing-rank and released-failed whole-rank tests are superseded by the foreign-receipt and lifecycle refusal tests; `test_relative_fake_policy_resolves_to_absolute_source_keys` still tests relative paths. The four neighboring tests adjusted were `test_all_rank_commands_counts_order_and_short_socket`, `test_registry_matrix_preparation_with_qualified_fixtures`, `test_qwen_cpu_launcher_prepares_case_bound_zero_gpu_dry_run`, and `test_dense_overlap_cpu_source_freeze_uses_own_native_timing_and_parser`.

**Verification.** All test commands ran from the working root. `S=/data/ycfeng/tmp/codex-implement/3134c606-7250-4826-8a46-7a6794c58db5/tmp`. The retained `$S/check` runs `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -c /dev/null --rootdir=. --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q`, with `CUDA_VISIBLE_DEVICES=`, `TMPDIR=$S`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONDONTWRITEBYTECODE=1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and `PYTHONPATH=$PWD/megatron-sim-engine:$PWD`.

```bash
bash "$S/check" --basetemp="$S/accepted-cpu" tests/unit_tests/profiler/test_target_{dense_timing_matrix,dense_q6_launcher,timing_cases,overlap_simulation,overlap_operands}.py tests/unit_tests/performance/test_{target_dense_q6_pipeline,target_dense_q6,nsys_launch_oracle}.py
bash "$S/check" --basetemp="$S/arith" tests/unit_tests/performance/test_target_dense_q6.py
git diff --check
```

- **PASS:** 439 tests, 22 warnings, 32.40 seconds; [final pytest log](/data/ycfeng/tmp/codex-implement/3134c606-7250-4826-8a46-7a6794c58db5/tmp/final-cpu.log). Standalone arithmetic: **32 passed**. `git diff --check` and the whitespace check on the two new files were clean. The measured workload, arithmetic, simulator and arithmetic tests have no diff.
- **PASS:** The complete fixture releases both strict jobs and all six repetitions, including a controller-stopped first attempt for rank 0 `rep1`. Q6 reads all four rows of its replacement from `attempt1`. The real comparison functions produce 24 compute rows and 90 simulation sample records with the expected results. Nsight extraction and simulation execution were substituted in this fixture; this is not a hardware accuracy result.
- **PASS:** Refusal fixtures cover duration, missing estimates, the two-owner `gpu-h800-0157` collision, pending unbound four-GPU allocation, concurrent last-slot reservations, missing/foreign/changed strict certificates or inputs, a stopped strict owner, and a timed reduction failure after strict success. Release/analysis reject foreign membership, competing attempts, absent `off`, same-size profile substitution, changed trace, missing rank and stopped owner. Loss tests refuse failed commands, strict mismatch, unknown cause, running or unverifiably stopped work, exposed results and a second replacement.
- **PASS:** Read-only checkout inventory found **22 worktrees, 229 distinct named GPU owners, both incident owners, and zero unresolved inventory-file blockers**. Forty names had a nonterminal receipt copy requiring live reconciliation. This is not a count of running jobs or available GPUs. An earlier inventory check failed on 34 copies of two unnamed historical submissions; their separate closure records established empty job lists. The final scanner and a regression test distinguish that case from a pending reservation.
- **PASS:** [Final scratch plan](/data/ycfeng/tmp/codex-implement/3134c606-7250-4826-8a46-7a6794c58db5/tmp/cp1-verified/target_dense_te_cp1_timing_plan_20261126cp1unitscpu2.json), SHA-256 `f97d24396fd3a27af494ff63af6c015580b94f0dcd3cc3f0d5672a1669ac376e`. Its directory also contains `rank{0,1}_{strict,rep0,rep1,rep2}.json`, one checked CLI projection per unit. Each projects one H800, eight CPUs, 128000 MiB, one replica and 1,730 frozen sources. Strict projects one command at 55/105 minutes; each repetition projects four in order at 104/105. `excluded_nodes=[]` and aggregate `1/8` are explicitly based on an **offline empty inventory**. The live submitter recomputes both.

The scratch commands were:

```bash
H=tests/integration/megatron_fidelity
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
M=20261126cp1unitscpu2
PLAN="$S/cp1-verified/target_dense_te_cp1_timing_plan_${M}.json"
"$PY" -B "$H/target_dense_timing_matrix.py" --case dense_te_cp1 --marker "$M" --output "$PLAN"
SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
for r in 0 1; do for u in strict rep0 rep1 rep2; do
  "$PY" -B "$H/submit_target_dense_timing_matrix.py" --matrix "$PLAN" --matrix-sha256 "$SHA" --rank "$r" --unit "$u" --attempt 0 --dry-run > "$S/cp1-verified/rank${r}_${u}.json"
done; done
```

**GPU handoff — not executed.** After Claude reviews the diff and the operator reconciles active owners, run the following in Bash from the approved checkout. Use a fresh canonical plan; do not submit the scratch plan or reuse its SHA. The sequence below is serial and stops on failure.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
set -euo pipefail
H="$PWD/tests/integration/megatron_fidelity"
T="$PWD/task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
OWNER="$STEPMIND_PYTHON"
M=20261126cp1unitsformal1
PLAN="$T/target_dense_te_cp1_timing_plan_${M}.json"
"$PY" -B "$H/target_dense_timing_matrix.py" --case dense_te_cp1 --marker "$M" --output "$PLAN"
SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
bind=(--matrix "$PLAN" --matrix-sha256 "$SHA")
run_unit() {
  local r=$1 u=$2 a=${3:-0}
  "$OWNER" -B "$H/submit_target_dense_timing_matrix.py" "${bind[@]}" --rank "$r" --unit "$u" --attempt "$a" &&
  "$OWNER" -B "$H/release_target_dense_timing_matrix.py" unit "${bind[@]}" --rank "$r" --unit "$u" --attempt "$a"
}
for r in 0 1; do run_unit "$r" strict; done
for r in 0 1; do
  for u in rep0 rep1 rep2; do run_unit "$r" "$u"; done
  "$PY" -B "$H/release_target_dense_timing_matrix.py" rank "${bind[@]}" --rank "$r"
done
"$PY" -B "$H/release_target_dense_timing_matrix.py" matrix "${bind[@]}"
"$OWNER" -B "$H/submit_target_dense_q6_analysis.py" --kind formal --case dense_te_cp1 --native-marker 20261125cp1formal --marker "${M}q6" "${bind[@]}"
```

The two strict units may overlap on different nodes. Once a rank’s strict release exists, its three repetitions are independent; up to six repetitions can overlap if six distinct eligible nodes and sufficient task-wide slots are available. Stagger submissions until the previous reservation has a resolved placement: an unbound peer deliberately blocks admission. Keep the frozen sources available through final matrix release. At registered estimates the fully parallel dependency path is **159 minutes**, a rank with serial repetitions is **367 minutes**, and the fully serial capture sequence is **734 minutes**. Queueing, admission and host release work add elapsed time; the limit is an admission estimate, not a promised job lifetime.

**If a unit is lost:** retain both namespaces and the original owner. Before anyone inspects its samples, profiles or Q6 values, record the exact job/replica names and UIDs, external cause, original controller audit or eviction/preemption event, and terminal evidence. A stale replica requires an independent terminal pod tied to the replica UID and container ID. The loss verifier also checks sources, dependency and worker/child status. A `RUNNING` child requires access to its mounted operational evidence. `Stopped`, a 404, elapsed age or a signal alone does not qualify. On a host with that evidence, using the variables above:

```bash
"$OWNER" -B "$H/release_target_dense_timing_matrix.py" loss "${bind[@]}" --rank "$r" --unit "$u" --attempt 0 --interruption "$EVIDENCE_JSON" --sample-values-unseen
run_unit "$r" "$u" 1
```

`EVIDENCE_JSON` contains `job`, `replica`, `rjob_uid`, `replica_uid`, `cause`, `event`, and `terminal_pod` when required. The decision records its timestamp, source evidence digests, unseen-values attestation and terminal snapshot. If the gate refuses, preserve the evidence and stop that matrix; there is no automatic retry or adoption of individual commands.

**Review and limits.** Inspect the reservation-to-UID transition, historical no-job closure check, strict-to-timed dependency, and resolver’s selected paths first. Re-run the CPU suite and regenerate the plan after any source change. **NOT_RUN:** live scheduling and node exclusion, production mount and atomic-publication behavior, actual PCI/driver/image observations, cloud artifact rehashing, measured wall time, or formal CP1 Q6 on generated hardware samples. Receipt enumeration cannot see an unrecorded external job; coordinate other launchers during the run. The unseen-values assertion also depends on operator conduct.

`dense_te_cp2` is not ready to plan from this checkout. The existing four strict replays matched all 15 steps across the recorded H800 nodes and took roughly 52–53 minutes per rank. That supports exactness, but does not bound the four-mode repetition. Bring in the CP2 case and its hash-bound native timing, qualification and readiness chain; obtain comparable operational wall times for all four modes including profiling and publication; register conservative estimates for every rank and unit. Then generate a fresh marker and run new strict units. If a repetition exceeds 105 minutes, return to the lead for a prospective design decision. No fallback or historical strict certificate is admitted.
