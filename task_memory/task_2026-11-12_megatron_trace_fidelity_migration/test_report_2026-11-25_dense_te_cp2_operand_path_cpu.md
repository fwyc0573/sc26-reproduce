# Test report — context-parallel exchange operands of `dense_te_cp2`, CPU acceptance (ticket 03, first half)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | First version: lead acceptance of commit `28140d1` (implementation `205436b5` plus correction `9262a499`). |

## What was being decided

Whether the code that records, qualifies and replays the values exchanged between the two
context-parallel ranks of a pipeline stage is correct enough, on CPU, to spend GPU time on. Nothing
here is a timing or accuracy result. The GPU checks listed under "Not verified" are still required
before any criterion of ticket 03 is ticked.

Passing conditions came from two briefs: `codex/assignment_cp2_operands_1125.md` (eight decisions)
and `codex/assignment_cp2_operands_fix_1125.md` (three corrections found in the lead review).

## Environment and inputs

| Item | Value |
| --- | --- |
| Worktree / commit | `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, accepted tree committed as `28140d1`; baseline `bfacbac` |
| Interpreter | `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13, Torch 2.11.0+cu130, Transformer Engine 2.20.2) |
| Environment | `CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 MASTER_ADDR=127.0.0.1 SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=1`, `PYTHONPATH=<worktree>/megatron-sim-engine:<worktree>`, temporary and cache paths under `/data/ycfeng/tmp` |
| Pinned target | `/data/ycfeng/tmp/megatron-target-685fb8b` (`685fb8bd970185e9ac3283fe32a5d6667bf4b268`) |
| Structural native sample | `/data/ycfeng/tmp/cp2-gpu-20261125` (job `exp-1125-180940-019259`, read-only) |
| Implementer reports | `codex-implement-205436b5-111e-45e4-81db-df1479e9afb9/implementation.md`, `codex-implement-9262a499-b1af-47da-8102-2906daa29b2e/implementation.md` |
| Evidence file | `cp2_operand_path_cpu_gates_20261125.json`, SHA-256 `aff824fd371c4a3e58bc90feaba0fa74626e0774cdb9577431d8fe7ed1665d74` |
| Lead scratch | `/data/ycfeng/tmp/cp2-operands-accept-1125/fix/` (plans); host run `/data/ycfeng/tmp/ds4_runs/cp2-operands-verify-1125/scratch/` (logs) |

## Lead review before the reruns

The lead read both reports and every changed hunk, and checked the claims that depend on the
installed attention library against its source (`transformer_engine/pytorch/attention/
dot_product_attention/context_parallel.py`): the backward buffers are uninitialized allocations
holding the key/value block and its gradient; on the second rank of a pair only the first sequence
half of each gradient is written before the final send; backward waits on the same exchange twice;
the forward consumer alternates between two streams; the file contains no `record_stream` call.

Three defects were found in the first implementation and corrected by `9262a499`:

| Defect | Why it mattered | Corrected behaviour |
| --- | --- | --- |
| Admission compared every harness file with the current tree | The 0.98 TB recording would have become unusable after the next harness edit, although no recorded byte changed; this contradicted the repository's source-drift rule | Nine files gate (frozen case, four pinned target files, three attention-library files, `distributed_c10d.py`); fifteen harness and profiler files are recorded and their movement reported under `harness_source_drift.context_native`. The rule for which half of the final gradient is compared is bound in the manifest explicitly |
| Replay marked the library's receive buffer as used on the consumer stream | The native library does not; it would change allocator reuse inside timed attention | Removed; only replay's own preloaded payload is retained until its copy has run |
| Timed replay read and hashed this rank's own sends without using them | 384 MiB of unneeded reads per rank-step | Timed replay reads peer payloads only; the step inventory digest is still checked |

## Results

Rows marked "host" need loopback networking between real peer processes and were run by the host
executor (Pi `cp2-operands-verify-1125`, read-only on the project); the lead read the logs. Other
rows were run by the lead directly.

| Check | Command | Expected | Actual | Verdict |
| --- | --- | --- | --- | --- |
| Operand path end to end (host) | `python -B tests/integration/megatron_fidelity/probe_context_operands.py --directory <fresh> --structural-directory /data/ycfeng/tmp/cp2-gpu-20261125` | exit 0; every rank-step consumed in native, strict, timed and timing-off modes; every refusal control rejects | exit 0, `passed: true`; 60 rank-steps per mode, 8 pilot rank-steps; 11,520 sends recorded; 40 refusal controls rejected | PASS |
| Harness drift is reported, not blocking (host, same probe) | — | changed harness file admitted and listed; each of nine gating files refused when changed | `target_dense_fake_work.py` listed as `refrozen`, `core020_capture.py` as `unobserved`; nine refusals, each naming its file | PASS |
| Timed replay reads only peer payloads (host, same probe) | — | no read of own sends | 11,520 receive reads, 0 send reads | PASS |
| Host cost per exchange of timed replay (host, same probe) | — | reported; no device synchronization | median 91.9 µs outside the transport clock (62.9 µs before, 28.9 µs after the call); 0.77 µs inside the clock per batched pair | recorded |
| Copy and wait order | `python -B -c 'from probe_context_copy import cpu_order; cpu_order()'` | preload dependency, source retained, copy, completion event; each wait then orders its consumer | `CP_COPY_WAIT_ORDER_PASS` | PASS |
| Existing capture probe (host) | `probe_target_capture.py --target-source <target>` | 16 cases | `TARGET_CAPTURE_CPU_PASS 16` | PASS |
| Existing dense replay probe (host) | `probe_target_dense_replay.py --target-source <target>` | 2 cases | `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2` | PASS |
| Model constructors, four ranks (host) | `probe_target_model_constructors.py --world-size 4 --ready-report <cp2 argument receipt>` | 16 attention layers per rank | 4 ranks, 16 each | PASS |
| Focused tests (host) | `pytest test_context_exchanges.py test_target_timing_cases.py -k 'dense_te_cp1 or context_exchanges'` | all pass | 20 passed, 191 deselected | PASS |
| Engine suite (host) | `pytest megatron-sim-engine/tests --continue-on-collection-errors` | same failing identifiers as `cp2_simulator_review2_closure_20261125.json` | 187 passed, 9 failed, 3 errors; identifier sets identical | PASS (no regression) |
| Profiler suite (host) | `pytest tests/unit_tests/profiler --continue-on-collection-errors` | same failing identifiers as the same baseline | 855 passed, 21 failed, 1 error; identifier sets identical | PASS (no regression) |
| Pilot plan, two steps | `submit_target_overlap_operands.py --case dense_te_cp2 --cpu-qualification <receipt> --plan-only --pilot-steps 2` | exit 0 | exit 0; output SHA-256 `c7582656…3df611`; 4 H800, 256 GB host memory, 202.34 GB storage | PASS |
| Formal plan, fifteen steps | same without `--pilot-steps` | exit 0 | exit 0; output SHA-256 `1c0a343d…0d13ec`; 4 H800, 981.59 GB storage | PASS |
| Scope | `git status --short`, `git diff --check` | only `megatron/profiler/`, `tests/`, the evidence file | 12 modified and 4 new source files, one evidence file | PASS |

Both plan hashes and the evidence hash obtained by the lead equal the implementer's.

## Capacity

The cloud volume has 24.72 TiB free (read-only survey by Pi `cloud-capacity-1125`,
`/data/ycfeng/tmp/ds4_runs/cloud-capacity-1125/scratch/capacity_report.md`). The fifteen-step
recording needs about 0.89 TiB. No deletion is needed to proceed.

## Not verified

These cannot be established on CPU and remain for the GPU sequence:

- that a consumer on a second CUDA stream really observes the copied bytes (the one-H800 ordering
  test with its negative control, `probe_context_copy.py`, was prepared and not run);
- how many handles the NCCL batched post returns and whether waiting on them twice is harmless;
- that the defined part of every locally computed send reproduces between the native run and replay;
- writer throughput, peak host memory and peak device memory of the four-rank recording.

The CPU fixture used 64-byte payloads and the library's transport routine, not fused CUDA attention.
