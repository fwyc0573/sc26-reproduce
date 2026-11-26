# Task: decide the late-peer drain and join pairing by NVTX containment instead of event identity

## Goal

The late-peer diagnostic refuses on every rank with `ambiguous completion: no unique grouped Work
event`, and would refuse the join path with `ambiguous join record`, because it pairs a CUDA event
record with the wait that consumes it through the event's identity. That identity is not present in
the trace and is not unique where it is present. Replace the pairing key with the containment the
instrument already establishes, so that a capture which carries the evidence produces a verdict.

This is not a tolerance, a fallback or a relaxation. Containment is a different and stronger key than
identity, and the rule must still refuse a capture that does not satisfy it.

## Evidence this rests on

Measured from the four preserved captures of run `exp-1126-130800-906245`
(`/data/ycfeng/tmp/cp2-latepeer-20261126/profiles`, read-only). The full report is
`test_report_2026-11-26_late_peer_event_identity.md` in the task directory and the machine-readable
output is `event_identity.json` beside it. The four facts that matter:

1. `cudaEventRecordWithFlags` — the API PyTorch's CUDA event wrapper issues — produces **no**
   `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row, across roughly 51,900 calls on all four ranks. Only
   `cudaEventRecord` does, and the workload's records are not that API. No `nsys` export option can
   add a row CUPTI never emitted, and a fresh capture with the same tooling reproduces the gap.
2. Event identifiers are recycled. On rank 3 the twelve drain waits consume only ten distinct
   identifiers, so identity would have been ambiguous there even had the record side been visible.
3. Each `native-late-peer-order|event=drain` NVTX range contains exactly one `cudaStreamWaitEvent`
   and no record call, on all four ranks, all on the same stream. Each `event=join` range contains
   exactly one `cudaEventRecordWithFlags` followed by exactly one `cudaStreamWaitEvent`. Twelve
   ranges of each per rank, matching the twelve trials.
4. The code already brackets by NVTX: `contained(call, group)` and `contained(call, drain)` in
   `late_peer_profile.py` are that test. Identity is an additional demand layered on top of it.

## What to change

`tests/integration/megatron_fidelity/late_peer_profile.py`, two sites:

- `event_chain`, lines 80-89. `saved` is built only from records that join to a
  `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row, so it is empty and the `one(...)` over record-wait pairs has
  nothing to select. Obtain the record from the contained API call itself and pair it with the
  contained wait, requiring exactly one of each. Keep the existing requirement that the record start
  is at or after the last kernel's API end.
- `join_event`, lines 156-157. The record is found as an API call, then refused by the same absent
  lookup. Pair the contained record with the contained wait directly, and keep the stream check at
  line 160 — source must be the `correction.1` stream and destination the `correction.0` stream.
  That check is the real content of the join and it does not need the event identity.

Two consequences to handle deliberately rather than leave dangling:

- The recycling guard at lines 93-99 exists to stop a wait binding to an older recording of the same
  event identifier. With no identity bound there is nothing for it to guard, so remove it rather than
  leave unreachable code. Its comment records a real hazard; if you keep a note, state that
  containment makes the hazard unreachable.
- `record['stamp']` came from the event activity row and is now always absent. The downstream code
  already handles that: lines 105-120 derive the upper bound from the first successor issue on the
  same NCCL stream when there is no device timestamp, and lines 144-146 only apply the timestamp when
  present. Confirm by reading that this path is taken and that the causal bounds at lines 100-102
  depend only on the record API call's own start plus the kernel and remote timings. Do not
  reintroduce a timestamp that does not exist.

Keep every other proof obligation as it stands: the `drain does not wait on consuming stream` check,
the synchronize classification at lines 121-132, the blocking-path poll binding at lines 136-141, and
the reversed-bounds refusal.

## Scope and authority

- Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch
  `trace-fidelity-cp2-consolidation` at commit `dd1197d`. This is the consolidated checkout: all
  four parallel branches were merged into it as `c2f0548`, so it is the only tree that carries the
  CP2 simulator line, the budgets line, the observer v2 instrument and the timing-units work
  together. The working tree is clean and nobody else is writing to it. Write scope is
  `tests/integration/megatron_fidelity/` and `tests/unit_tests/profiler/`.
- Make no Git mutation. The lead commits.
- Do not touch `.worktrees/trace-fidelity-cp2-simulator`: a GPU pilot is reading its sources and
  changing a file there would invalidate the running jobs' recorded source digests.
- The preserved captures under `/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` are **read-only
  input**. Do not re-export, move or delete them, and do not write into that directory.
- No GPU work, no job submission, no package installs, no deletions, no network writes.
- Temporary files under `/data/ycfeng/tmp`; `/tmp` on this host is memory-backed.

## Verification

The decisive check is that the preserved captures now produce a verdict instead of a refusal. Run
the late-peer reader over them and report, per rank: the selection, the reason if any, how many
matched triples it found, whether the ranks agree, and the serial policy qualification. Take the
reader's invocation from `LATE_PEER.md` or `report_late_peer.py` in the same directory; if it needs
the receipts rather than the raw captures, say so and report what input it does accept.

Expected shape, from the evidence above: twelve drain pairings and twelve join pairings per rank, one
per trial, with no `ambiguous` refusal. A verdict that is still a refusal for a **different**,
substantive reason is a valid result — report it as the finding with the reason text, do not force it
to pass.

Also run the unit tests covering this module and the late-peer harness, and report the exact command
and counts. pytest needs isolation flags and a working directory that is **not** the checkout root,
because `python -m` puts the current directory ahead of `PYTHONPATH` and shadows the pinned Megatron
target:

```bash
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=<scratch> XDG_CACHE_HOME=$TMPDIR/cache MPLCONFIGDIR=$TMPDIR/mpl
cd "$TMPDIR"
PYTHONPATH=<worktree>/tests/integration/megatron_fidelity:<worktree>/megatron-sim-engine:<worktree> \
  <interpreter> -B -m pytest -c /dev/null --rootdir=<worktree> --noconftest \
  --import-mode=importlib --assert=plain -p no:cacheprovider -q <absolute test paths>
```

The interpreter is `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13). There is no GPU
on this host.

If a test asserted the identity-based pairing, it was asserting a condition the tooling cannot meet.
Update it to assert the containment pairing and say in your report which tests you changed and why —
do not delete a test to make the suite pass.

## Acceptance

- The preserved captures produce a verdict through the changed code, reported per rank.
- Both pairing sites use containment, the recycling guard is gone rather than unreachable, and no
  other proof obligation was dropped.
- The unit tests pass, with any changed test explained.

## Report

- Status: implemented / partial / blocked.
- The per-rank verdict before and after, with the reason text in both cases.
- Exact commands, expected and actual results, PASS/FAIL.
- Anything about the downstream bound derivation that did not behave as this assignment predicts —
  particularly if the successor-based upper bound does not resolve, since that would mean the
  timestamp absence is not fully handled and the lead needs to know.
