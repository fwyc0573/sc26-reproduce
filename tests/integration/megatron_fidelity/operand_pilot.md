# Deterministic PP4 operand pilot

Use this pilot to estimate allocation time and operand storage, separately for `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det`. All inputs and mode probes cover **two steps**. A bound describes a future 15-step unit; none of its source receipts qualifies those 15 steps. The analyzer prints a proposal and never edits the policy registry.

Run the following in Bash in the producing checkout. Select one case at a time; repeat for `dense_te_cp1_s4096_pp4_det` or `dense_te_cp2_s4096_pp4_det`. Keep `RECORDING` for the whole recording and qualification, and `MARKER` for one cold run. Each accepts 1–64 letters, digits, `_` or `-`, starting with a letter or digit. The measurement purpose (`deterministic-operand-measurement`) uses `_pilot2_measurement_${RECORDING}` native and qualified stores; the unmarked `_pilot2` stores belong to the fit screen. Neither fit nor default-attention memory receipts supply measurement evidence.

```bash
set -euo pipefail
umask 022
W=$(git rev-parse --show-toplevel)
H="$W/tests/integration/megatron_fidelity"
TASK="$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
P10=/data/ycfeng/tmp/stepmind-env/bin/python
export PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$H:$W/megatron-sim-engine:/data/ycfeng/steptron${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 STEPMIND_BACKEND=rjob SIMULATOR_HARDWARE_TYPE=H800_SXM
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
cd "$H"
CASE=dense_te_cp2_s4096_pp4_det
SCRATCH=$(mktemp -d /data/ycfeng/tmp/op.XXXXXX)
RECORDING=${SCRATCH##*/op.}
MARKER=cold1
printf 'case=%s recording=%s cold=%s scratch=%s\n' "$CASE" "$RECORDING" "$MARKER" "$SCRATCH"
WINDOW=(--case "$CASE" --pilot-steps 2 --recording-marker "$RECORDING")
COLD=(--case "$CASE" --recording-marker "$RECORDING" --marker "$MARKER")
```

Prepare current-source CPU arguments and readiness under the selected recording marker. This checks the full frozen arguments before deriving the two-step capture. CP2 requires the original producer’s released 15-step structural plan, owner, verifier and business report at their recorded paths, plus the rank reports and traces in the producer’s host mirror. The producer must be a recognized worktree. The preparation command reruns the BF16 wire gates on these inputs; copying the release into a standalone checkout does not satisfy that prerequisite. This step does not submit a structural job. All workers must be able to read the producing checkout and its receipts.

```bash
CUDA_VISIBLE_DEVICES='' "$P" -B prepare_target_dense_overlap_timing_cpu.py \
  --case "$CASE" --fit-preparation --recording-marker "$RECORDING" --temporary-directory "$SCRATCH/prep"
ARGUMENT_RECEIPT=$("$P10" -B -c 'import sys; from target_timing_cases import fit_cpu_paths; print(fit_cpu_paths(sys.argv[1], recording_marker=sys.argv[2])[0])' "$CASE" "$RECORDING")
"$P10" -B submit_target_overlap_operands.py "${WINDOW[@]}" --cpu-qualification "$ARGUMENT_RECEIPT" --plan-only
```

The offline planner tests use fixture CPU readbacks and substitute an identity check for the CP2 wire proof. Their successful preview checks recipe and manifest binding. It does not establish that fresh CP2 recording preparation can run with the producer hidden.

The recording planner reads the tracked Dense TE CP1 recipe from the active checkout. It pins the versioned CUDA compatibility library used by that recipe; `libcuda.so.1` must resolve to that regular file for live recording and cold workers, and the qualifier and workers must agree on its digest.

After operator approval for the personal StepMind jobs, submit the native recorder, then prepare and execute its zero-GPU qualification. Wait for each release before starting the next stage. The native and CPU publishers require unused names. Reuse the selected marker to read its release; pick a fresh recording marker for a new recording.

```bash
"$P10" -B submit_target_overlap_operands.py "${WINDOW[@]}" --cpu-qualification "$ARGUMENT_RECEIPT"
"$P10" -B submit_target_dense_overlap_qualification.py "${WINDOW[@]}" --prepare
"$P10" -B submit_target_dense_overlap_qualification.py "${WINDOW[@]}"
```

Before using a new recording, independently verify its released CPU qualification owner and register that receipt's SHA-256 under `(case.name, recording_marker)` in `target_timing_cases.REGISTERED_OPERAND_RECORDING_OWNERS`. An unregistered recording returns a nonzero preview with `registered_recording_owner: false` and no workers.

Preview the cold probes on either interpreter. A successful preview verifies the released recorder, qualification owner and writer evidence and prints each slot's child command, five input digests and frozen source manifest. Execute with the same recording and cold markers.

```bash
"$P10" -B submit_operand_pilot_modes.py "${COLD[@]}" --plan-only
"$P10" -B submit_operand_pilot_modes.py "${COLD[@]}" --execute
```

Each mode has its own allocation, process and output directory. The release checks the live singleton resources and the worker must match the formal H800 PCI ID, driver, image, libraries and CPU thread settings. `strict` checks the entire exact replay; each timed probe takes one warmup and one measured step. The four probe labels `off`, `on`, `on_nvtx`, `on_nsys` correspond, respectively, to the frozen matrix commands `off`, `on`, `nvtx` (Nsight, CMD off) and `on_nvtx` (Nsight, CMD on). Cold means a fresh worker/process and private runtime cache, not that the shared filesystem's caches were evicted.

Pass all the resulting `*_submission.json` paths to the analyzer **from the producing checkout**. Use the frozen producer revision when reproducing a registered report. Write beside the destination and check its registered SHA-256 before replacing it; a failed run leaves the previous report intact:

```bash
OUT="$TASK/target_${CASE}_operand_pilot2_${RECORDING}_${MARKER}_bounds.json"
TMP=$(mktemp "${OUT}.XXXXXX")
trap 'rm -f -- "$TMP"' EXIT
"$P10" -B operand_pilot_bounds.py --case "$CASE" --recording-marker "$RECORDING" \
  "$TASK"/target_"${CASE}"_operand_pilot2_"${RECORDING}"."${MARKER}"_rank*_submission.json > "$TMP"
# For a registered report, set EXPECTED_SHA256 to its pin before running this block.
if [[ $RECORDING.$MARKER == op1128a.cold2 || -e "$OUT" || -n ${EXPECTED_SHA256:-} ]]; then
  printf '%s  %s\n' "${EXPECTED_SHA256:?set the registered report digest}" "$TMP" | sha256sum -c -
fi
chmod 644 "$TMP"
mv -- "$TMP" "$OUT"
```

The report counts logical operand file bytes, not filesystem allocation blocks or incidental logs. Store initial state once; for reductions, PP receives and CP sends, keep iteration zero once and project the steady iteration fourteen times. Reduction replay reads each qualified peer's own archive. The store breakdown separates parameter-sized initial state and reductions from sequence-sized PP and CP payloads. Writer MB/s is bytes per summed writer second, not aggregate concurrent disk throughput. The reader is the slowest measured application rate across operand classes, both steps and every supplied rank/mode. The report identifies its source. Qualification time and the worker's whole allocation use platform timestamps; queue delay is excluded.

Every rank runs all five modes: `0 1 2 3` for CP1 and `0 1 2 3 4 5 6 7` for CP2. Even and odd CP lanes have different defined backward dKV bytes and cannot stand in for each other. Each slot needs a distinct platform name, UID and replica in the same source freeze. Timed slots reopen the released strict owner for the same marker and rank. Submission orders strict first when selected and checks its released owner before submitting a timed-only continuation. Each worker forces and attests `CUDA_DEVICE_MAX_CONNECTIONS=1`.

The estimate charges fixed startup, reads at the slowest measured rate, 15 copies of the slower compute/check step, **14** inter-step transitions (including warmup to measured) and 15 copies of the post-final-step bracket. CP2 runs the formal stream-event instrument; finalization includes its inventory and event reconciliation. Child setup separates timed read/hash/parse of qualification, native business and rank audit from fixed initialization. For growing metadata the estimator conservatively allows 15 full pilot volumes at the slowest measured rate, plus 15 copies of observed verification work. Timed workers separately hash, reopen and validate strict business and audit; their projected volume counts the formal hash and parse passes, the log hash, and measured validation overhead. Both components carry their projected bytes. These are projections from observed costs, not guarantees of future storage performance.

The pilot collects live child logs and Nsight profiles in a fresh worker-local directory under `$TMPDIR`. After the child closes its files, the worker hashes them locally, copies to the cloud output and checks the copied sizes and hashes. Unlike the formal matrix's direct cloud profile destination, the pilot charges local process exit/profile flush **and** the verified cloud copy in `worker_publication`. Exit/flush and validation/publication scale by 15/2 for strict and 10/1 for timed probes. Repetitions charge startup for each of their four modes. Separately, each allocated unit (strict, an unsplit repetition, or each split part) charges the full 120-second formal worker wait for controller publication of its replica identity, once.

Inspect `unsplit_bounds`, `split_proposals`, `blockers` and `allocation_v1`. A singleton exceeding 105 minutes leaves no admissible policy. Registration checks the entire policy against the canonical analyzer result for the sealed workers and recording: a blocker, changed partition, or changed component prevents admission. Nonlegacy observer rules also need a separately released case diagnostic, in the task directory as `<case.prefix>_attention_diagnostic_pilot2_release.json`, with its digest pinned by the rules, its qualified operands, per-rank diagnostic business and launch ledgers. Each nonlegacy ledger carries the run ID from the profile join and the digest of that diagnostic business; a ledger from a different run with the same geometry is insufficient. Under `allocation-v1`, `target_timing_cases.py` registers two sealed `op1128a.cold2` bounds via `SealedAllocationBounds`: 16 admitted units for `dense_te_cp1_s4096_pp4_det` and 56 for `dense_te_cp2_s4096_pp4_det`. No separate nonlegacy observer diagnostic release is installed. Running the analyzer on a new recording prints a proposal without modifying the registry.
