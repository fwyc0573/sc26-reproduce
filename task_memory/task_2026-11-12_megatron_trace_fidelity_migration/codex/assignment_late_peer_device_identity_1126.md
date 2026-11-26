# Task: resolve a synchronization record's CUDA device through its context, not through an unpopulated field

## Goal

The late-peer diagnostic now pairs the drain and the join correctly, but it refuses on ranks 1, 2 and 3
with `drain wait and grouped Work have different CUDA device IDs`. That refusal rests on a field the
tracer does not fill in: `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION.deviceId`. Make the same-device
obligation decide on evidence the trace actually carries — the context the synchronization row names,
resolved to a device through the trace's own context table.

This is not a relaxation. The obligation stays "the wait and the grouped kernels are on the same CUDA
device", and a capture that cannot establish it must still refuse. The change is which column proves
it.

## Evidence this rests on

Measured by the lead from the four preserved captures of run `exp-1126-130800-906245`
(`/data/ycfeng/tmp/cp2-latepeer-20261126/profiles`, read-only input). Written up as the addendum to
`test_report_2026-11-26_late_peer_event_identity.md` in the task directory.

| capture | `TARGET_INFO_CUDA_CONTEXT_INFO` rows | context 1 is on device | every kernel row's device | every synchronization row's device | synchronization rows |
| --- | --- | --- | --- | --- | --- |
| rank 0 | 1 | 0 | 0 | 0 | 25,813 |
| rank 1 | 1 | 1 | 1 | **0** | 25,403 |
| rank 2 | 1 | 2 | 2 | **0** | 26,329 |
| rank 3 | 1 | 3 | 3 | **0** | 25,915 |

Four facts follow.

1. Each rank's process holds exactly **one** CUDA context, `contextId` 1, on exactly one device.
2. The context table places that context on device N for rank N; every kernel activity row agrees.
3. Every synchronization row reports device 0 while carrying `contextId` 1, which contradicts the
   trace's own context table on three of four ranks.
4. The "process-local ordinal" reading does not rescue it: the context table shows these processes
   address devices 1, 2 and 3, so a process-local ordinal would also be N, not 0. The field is simply
   unpopulated for synchronization records, and rank 0 satisfied the check only because its ordinal
   happens to be 0.

Note also that the `contextId` comparison immediately above the failing line already passes on all
four ranks. So the context is the column that carries the information, and the device column is both
invalid and redundant where it currently appears.

## What to change

`tests/integration/megatron_fidelity/late_peer_profile.py`.

Introduce one place that answers "which device is this context on", reading
`TARGET_INFO_CUDA_CONTEXT_INFO` for the capture's process. It must fail closed: refuse if that table
is absent, and refuse if the context the synchronization row names does not resolve to exactly one
device. Do not add a fallback to the synchronization row's own `deviceId` — a second way to obtain the
same answer, one of them known wrong, is worse than one.

Then stop reading `deviceId` from `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` anywhere:

- `wait_activity` (around line 70) currently selects and returns that column. Return the
  context-resolved device instead, so no caller can reach the unpopulated value.
- `event_chain` line 102, `drain wait and grouped Work have different CUDA device IDs`. Keep the
  check and the message; let it compare the kernels' device against the context-resolved device.
- `event_chain` line 133, the synchronize classification. It re-selects `contextId, deviceId` per row
  and compares the pair against `record`. Same substitution. While you are there: that loop binds
  `ctx` and `dev`, shadowing the kernel-derived names from line 91 for the remainder of the function.
  Give the loop its own names. The shadowing has no effect today because nothing reads them
  afterwards, but the fix must not leave that trap in place.
- `join_event` line 164 compares the join wait's device against the drain wait's device. Both sides
  come from the synchronization table, so today it compares 0 to 0 and proves nothing. With the
  resolution in place it becomes a real check; keep it rather than dropping it.

Leave `check_record_stream` alone. The device it compares comes from the kernel table on one side and
from `CUPTI_ACTIVITY_KIND_CUDA_EVENT` on the other, neither of which is the field in question.
Likewise leave the successor query (around line 117) alone: its `deviceId=?` filters an activity
table, where the column is populated and the bound value is the kernels' own device.

Judge for yourself whether the resolved device is best carried on the row dicts the module already
builds or recomputed at each site; the constraint is that there is exactly one code path that reads
the context table, and no code path that reads a synchronization row's `deviceId`.

## Verification

The decisive check is the preserved captures. Run the late-peer reader over
`/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` and report, per rank: the selection, the reason if
any, the number of matched triples, whether the ranks agree, and the serial policy qualification. Take
the invocation from `LATE_PEER.md` or `report_late_peer.py`.

Expected shape: the device refusal is gone on all four ranks, and the twelve drain pairings and twelve
join pairings per rank that the containment change already produced are unchanged. A verdict that is
still a refusal for a **different** substantive reason is a valid result — report it with its reason
text and your reading of it; do not force a pass.

Also confirm, from the captures, that the resolved device equals the rank on each of the four, since
that is the fact the repair asserts.

Add negative coverage for the new failure modes: a capture whose context table is missing, and one
where the named context does not resolve uniquely, must refuse rather than proceed. Follow the
existing negative tests' construction in `tests/unit_tests/profiler/` rather than inventing a new
fixture style.

Run the unit tests covering this module and the late-peer harness. pytest needs isolation flags and a
working directory that is **not** the checkout root, because `python -m` puts the current directory
ahead of `PYTHONPATH` and shadows the pinned Megatron target:

```bash
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=<scratch> XDG_CACHE_HOME=$TMPDIR/cache MPLCONFIGDIR=$TMPDIR/mpl
cd "$TMPDIR"
PYTHONPATH=<worktree>/tests/integration/megatron_fidelity:<worktree>/megatron-sim-engine:<worktree> \
  <interpreter> -B -m pytest -c /dev/null --rootdir=<worktree> --noconftest \
  --import-mode=importlib --assert=plain -p no:cacheprovider -q <absolute test paths>
```

The interpreter is `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13). The baseline is 90
tests passing. There is no GPU on this host.

If the sealed witness replay is part of that suite, report whether it still replays byte-identically;
its recorded digest is `0dc7ea729ec0b103524882f7e79a6c8303d242f27cb23e9ac5152bde39018cd4`. If the
repair changes what the witness records — a resolved device where it previously stored 0 — then the
digest is expected to change. Say so explicitly and report the new digest with the fields that moved,
rather than editing the expectation silently.

## Scope and authority

- Work directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch
  `trace-fidelity-cp2-consolidation` at commit `d03a9aa`, which is the containment change this builds
  on. The working tree is clean apart from untracked files the lead owns. Write scope is
  `tests/integration/megatron_fidelity/` and `tests/unit_tests/profiler/`.
- Another executor is concurrently writing two new receipt files under
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Do not write anywhere in that
  directory.
- Make no Git mutation. The lead commits.
- Do not touch `.worktrees/trace-fidelity-cp2-simulator`.
- The preserved captures under `/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` are **read-only
  input**. Do not re-export, move or delete them, and do not write into that directory.
- No GPU work, no job submission, no package installs, no deletions, no network writes.
- Temporary files under `/data/ycfeng/tmp`; `/tmp` on this host is memory-backed.

## Acceptance

- No code path reads `deviceId` from `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION`, and exactly one path reads
  the context table.
- Absent or ambiguous context resolution refuses, with negative tests to prove it.
- The preserved captures produce a verdict through the changed code, reported per rank, with the
  device refusal gone and the twelve-and-twelve pairings intact.
- The unit tests pass, with any changed test or changed witness digest explained.

## Report

- Status: implemented / partial / blocked.
- The per-rank verdict before and after, with the reason text in both cases.
- The resolved device per rank, against the expectation that it equals the rank.
- Exact commands, expected and actual results, PASS/FAIL.
- Anything that contradicts this assignment's reading of the trace — in particular if any capture
  turns out to hold more than one context, since the repair's uniqueness argument depends on that.
