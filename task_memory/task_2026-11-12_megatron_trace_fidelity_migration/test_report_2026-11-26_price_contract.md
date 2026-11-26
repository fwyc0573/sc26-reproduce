# CP local-readiness price: CPU contract exercise, November 26–27, 2026

**The formal simulator consumed the frozen price.** In a four-rank replay, delaying one peer's post by 20 ms increased the receiving rank's exposed wait by 20 ms and delayed its pipeline successor. Every byte of the price file, including all 156 local prices, stayed unchanged. This proves the CPU contract in ticket 05 criterion 3. It supplies **no measured long-sequence price and no short-case H800 price**. No GPU job, native timing comparison, fit or acceptance run was performed.

## What the producer and reader check

`tests/integration/megatron_fidelity/context_readiness.py` writes `qualified-cp-local-readiness-v1`. The index has four entries: `local` and `strict` (paths in rank order), `policy`, and `transport`. The producer hashes the bytes at those paths, validates them and writes the artifact only after the held-out check passes. The reader loads the referenced bytes, repeats the selection and every veto, and compares the reconstructed artifact with the submitted one. Keep the source ledgers with any price intended for reuse. The ordinary CLI is `context_readiness.py --case CASE --index INDEX --qualification-sha256 HEX --output NEW_FILE`; CPU fixture evidence has a separate domain available to the test through the Python interface.

| Binding | Evidence used by the contract |
| --- | --- |
| Workload, environment, transport | Registered arguments, configuration bytes, target/source digests, layers per stage and local sequence length; environment including resolved TE backend/layout, device/topology, software, host/stream settings. Directed service is keyed by primitive, group members, source, destination and payload bytes. All input reports must agree on the execution environment. |
| Operands and matched work | Successful qualification owner, timing-off native operand recording, exact strict report for each rank, released per-step inventory and all phase/microbatch/invocation/rounds. Preload and validation precede local work; restores precede uncensored eligibility and may not overlap a priced interval. Recording is separate. |
| Identity and purpose | Distinct run IDs and repetitions for local ledgers, policy control and transport calibration; instrument and input digests. Only the timing-off operand release is admitted as a native root. An acceptance input digest, a foreign purpose or an extra lineage entry fails. |
| Clock | Ordered host enqueue increments and device eligibility-to-completion intervals have named owners. Effective posts, eligibility before a wait, actual first use and joins are observed separately on the local clock. A first use delayed beyond the declared uncertainty cannot identify local readiness. |
| Composition | Baseline, sham and delayed-peer controls select the forward lane policy and whether the peer holds local partial work or blocks the issuing host at its first drain. A matched directed transfer becomes eligible at the later effective post, incurs service once, and releases its dependants. The scheduler computes `max(0, release - local_readiness)`; that result is absent from the price table. |
| Estimation | Medians per rank/phase/role use only ordinals **5–9**. The artifact records these ordinals, held-out ordinals **10–14**, and 160 held-out comparisons (4 ranks × 5 steps × 2 phases × 4 microbatches). The wait-free graph's post, first-use, join and parent predictions must meet the 5% parent-scale limit including clock uncertainty. Failure prevents publication; held-out values never adjust the medians. |

## Input provenance

1. **Work and operand identity.** The repository's `frozen_cases/dense_te_cp2.json` (under `tests/integration/megatron_fidelity/`) defines the **short** case: PP2, CP2, four ranks, 16 layers per stage, 128 tokens per rank, 2 MiB per directed exchange. Configuration SHA-256 `28a78d823f1f9dd2eeb65d8b77afaf28d06ecb78f2d789f0ca16fa9be177c0ac`; target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The timing protocol comes from `context_budget_protocol.timing_protocol()` and the frozen Dense matrix's protocol fields. No Dense timing observations supplied a price.
2. **Ordinary released evidence**, all relative to this report. `target_dense_te_cp2_native_inputs_business_20261125cp2inputs.json` (`2b4c2ad3aeabc0962b1a65eb3bc3895746d36a69e3ac56dff55d98bab2a61014`) is the audited, timing-off native operand recording. `target_dense_te_cp2_operands_20261125cp2operands.json` (`64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`) is the ordinary wire qualification; manifest seal `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`. Its successful owner is `target_dense_te_cp2_operand_qualification_submission_20261125cp2operands.json` (`9dfcfc94ff4c79cec7cde92ee30c7f87eb19863fbd985c5de2396d1e1ada47f7`). `target_dense_te_cp2_strict_replay_business_20261126_rank{0,1,2,3}.json` supply exact all-step strict replay comparisons against this release. These establish matched work, not the duration of any action. The exercise did not re-record the operand store.
3. **Local clocks and peer policy.** `test_context_readiness.local_parent` scripts a wait-free logical clock separately from the producer and simulator. The 4/3/2/1 ms device intervals come from `cp2_placement_graph.counterexample`; enqueue increments, restore intervals and markers come from the test's own host and stream cursors. The peer-policy input consists of explicit baseline, identical sham and delayed-peer intervals in the test. For this witness they select two independent streams and no issuing-host hold. The fixture supplies explicit environment labels (including backend `1`, `sbhd`); these labels and timings are **not measurements of TE on this machine**. The clocks are regenerated for all ten ordinals, not copied from any acceptance cell.
4. **Transport.** `test_context_readiness.pipe_trial` moves actual bytes through a local POSIX pipe, taking `perf_counter_ns` timestamps on one CPU clock for reader post, writer post and full reader completion. One independent 2 MiB trial supplies each of the four logical directions, joined to the registered `batch_isend_irecv` trace shape only in the `cpu-contract` domain. The physical primitive was a pipe, **not** NCCL. This samples service separately; it supplies neither a GPU transport estimate nor a statistical characterization. There is no 32 MiB trial. The engine's extrapolated 32 MiB value was not used.
5. **Simulator commands.** `test_context_attention_simulation.native_sample` supplies synthetic command order, children and pipeline events. `test_context_readiness.selected_sample` expands them to the full trace/sidecar window, marks them as fixtures and binds them to the released inventory. Both runs use ordinal 5. Only rank 1's preceding `get_batch` for microbatch 0 is 20 ms longer in the second run. The chosen sidecars and traces are hash-excluded from the price inputs. No native acceptance duration, reference wall time or profile is passed to the witness. Other communication in the synthetic step keeps the simulator's existing model; the directed CP edges all use the separate service input.

## Acceptance results

| # | Expected | Observed | Result |
| --- | --- | --- | --- |
| 1 | Producer writes and validates all six bindings; freezes the pool/holdout split. | 156 rank/phase/action prices, four directed service entries and 160 held-out comparisons reproduced from the inputs. Changing a held-out join vetoed the freeze and left no output file. | PASS |
| 2 | A price is consumed on the real formal numerical path with acceptance cells sealed. | `checked_budget` → `prepare_sample` → `bind_context_sample` → `simulate` → `SimulatorEngine.start_running`, twice. Both runs completed all four ranks with no pending work; every cell was observed as the duration of its corresponding graph node. The ordinary native reader refused the CPU artifact. | PASS |
| 3 | Union, relabelled union, pilot, foreign operands, missing held-out evidence and acceptance-derived prices refuse for the relevant reason. | Parameterized tests assert message text: `GPU-active union`, `union or relabelled content`, `pilot cannot`, `foreign operands`, `missing held-out`, `native acceptance data among` (local, policy and transport) and `acceptance-derived input lineage`. Additional mutations cover changed prices, censored first use, missing ordinals, late restore, in-parent validation, host clock gaps and unresolved backend. | PASS |
| 4 | Late peer changes exposed wait and successor start; price bytes remain identical. | See paired witness below. One price was frozen before either trace was selected; both runs checked equality to the original bytes. | PASS |
| 5 | Separate transport is compulsory. Inclusive exchange time cannot substitute. | Missing transport and inclusive-basis trial mutations failed before writing; a wrong peer/direction also failed. Each graph contained 768 unique directed transfers, exactly two endpoint views per transfer, and a single measured service duration starting at the later post. | PASS |
| 6 | Preserve previously passing tests. | Before: 1,057 passed; after: 1,082 passed. Both runs had the same 58 failures, 27 errors and 1 skip. The failure/error identity sets were identical. | PASS for the tested regression comparison; broad command FAIL |
| 7 | State verification limits. | No long-sequence measurements, long-case receipt or measured H800 transport are available here; none were assumed. | PASS |

Witness from the focused run, in milliseconds (first forward invocation, rank 0, microbatch 0; peer rank 1):

| | Peer post | Local consumer frontier | Exposed wait | Parent join | Pipeline send starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 0.300000 | 0.200000 | 3.058193 | 112.258193 | 112.258193 |
| Late | 20.300000 | 0.200000 | 23.058193 | 132.258193 | 132.258193 |

The larger of the two direction times on this pair was 2.958193 ms on this particular **CPU pipe** trial. Release was therefore 3.258193 ms in the early execution. Subtracting the 0.2 ms local frontier gives the observed 3.058193 ms wait. The test asserts a 20 ms increase at the post and wait and a later successor; overlapping work need not always expose the full 20 ms at the successor. Service is freshly measured on each test run, so absolute numbers vary. The focused run used one frozen artifact, SHA-256 `bd83250438945770bcead487b390ad49eafb55001725a7e29e25b8325704e5f3`.

## Reproduction and verification

The tests ran outside the checkout with the pinned interpreter (Python 3.12.13), `-B` and `SIMULATOR_HARDWARE_TYPE=H800_SXM`. `U` is on `PYTHONPATH` for the existing sibling test fixtures under `--import-mode=importlib`. `S` is this executor's private scratch. The effective commands were:

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
U=$W/tests/unit_tests/profiler
TGT=/data/ycfeng/tmp/megatron-target-685fb8b
S=/data/ycfeng/tmp/codex-implement/3cd6b300-4e17-426a-94b2-9c291b550b32/price-check
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
mkdir -p "$S/tmp" "$S/exact-tmp"
export PYTHONPATH="$TGT:$W/tests/unit_tests/performance:$U:$W/megatron-sim-engine:$W"
export SIMULATOR_HARDWARE_TYPE=H800_SXM TMPDIR="$S/tmp" PYTHONDONTWRITEBYTECODE=1
cd "$S"
check() { "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider "$@"; }
# Final focused run uses the assignment's exact PYTHONPATH, with no profiler directory:
PYTHONPATH="$TGT:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" TMPDIR="$S/exact-tmp" \
  env -C "$S" "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib \
  --assert=plain -p no:cacheprovider -q -rP --tb=short "$U/test_context_readiness.py" > exact-environment.log 2>&1
check -q "$U/test_context_attention_simulation.py" > graph.log 2>&1
check -q "$U/test_target_dense_timing_matrix.py" "$U/test_target_timing_cases.py" \
  "$U/test_context_operand_refusals.py" "$U/test_long_context_cases.py" \
  "$U/test_cp2_placement.py" "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" > adjacent.log 2>&1
# Same profiler selection before and after the implementation (baseline.log / final.log):
check -q --continue-on-collection-errors "$U" --ignore="$U/test_context_exchanges.py" > final.log 2>&1
(cd "$W" && git diff --check)
```

Focused witness/refusals: **25 passed** in the exact assignment environment. A prior standalone `--collect-only` with that `PYTHONPATH` failed to import `test_context_attention_simulation`; the module fixture now locates the existing sibling fixture for its own lifetime. The final values above are from the corrected standalone run. Existing graph/simulation module: **36 passed**. Targeted timing matrix, timing cases, operand refusals, long cases, placement and Nsight launch oracle: **434 passed**. The broad run excludes the Gloo exchange subprocess module; it cannot run in this namespace and remains with the lead. No repository-wide or GPU test claim is made.

Broad profiler commands: **FAIL on both runs** (nonzero pytest exit). Baseline: `58 failed, 1057 passed, 1 skipped, 27 errors` in 333.58 s. Final production code: `58 failed, 1082 passed, 1 skipped, 27 errors` in 293.99 s. Node comparison: `85 85 new set() resolved set()`. The last test-only fixture-import adjustment was separately verified by the exact-environment focused command. `git diff --check`: **PASS**. Gloo exchange subprocess module and native/H800 run: **NOT_RUN**.

The pre-change broad run started on `22482ef` with the other assignment's in-progress four-stage edits already present. Its owner subsequently committed them (`effb6aa`); the review tree reached `dae9f01`. These shared-tree provisos apply to the before/after comparison. The baseline already had mixed-suite `megatron.core`/`megatron.profiler` import failures, stale frozen fit/readiness and residual-source digests, and subprocess failures. These were not refrozen or repaired here. The isolated graph, placement and timing runs above give independent results for the relevant paths.

The comparison uses failed/error test identities (including parametrizations) rather than equal totals alone:

```bash
cd "$S"
"$P" -B - <<'PYCODE'
from pathlib import Path
def failures(name):
    return {line.split(' - ')[0] for line in Path(name).read_text().splitlines()
            if line.startswith(('FAILED ', 'ERROR '))}
before, after = failures('baseline.log'), failures('final.log')
print(len(before), len(after), 'new', after - before, 'resolved', before - after)
PYCODE
```

## Handoff

The diagnostic union writer still has consumers: `probe_context_budget.simulated_window` uses its reconstructed cells in diagnostic simulation, and `attention_elapsed_plan.create_plan` reads its per-rank launch ledger paths and hashes for a full-window observation plan. It remains in `context_budget.py`. The formal entry rejects on-disk v5, and the old `bound_budget(..., formal=True)` entry also refuses it. An unknown header no longer selects a diagnostic reader.

Inspect the joins in `context_readiness.evaluate`/`read`, the wait and host dependencies in `context_attention.p2p_attention`, and the acceptance-sealed scheduler witness and refusal mutations in `test_context_readiness.py`. For long-case admission, ticket 07 must supply its own ordinary release and strict evidence; ticket 08 must supply full-window local clocks, independently resolved policy and directed transport from the actual environment at the actual payload size. The CPU example cannot stand in for any of them. No registry, qualification evidence or task ticket was changed by this assignment.
