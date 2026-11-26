# Test report: why the late-peer diagnostic cannot name the event a wait consumes

Date: 2026-11-26. Case `dense_te_cp2` (world 4, TP1/PP2/CP2, `p2p`, BF16), capture
`exp-1126-130800-906245` on `gpu-h800-0083`, preserved at
`/data/ycfeng/tmp/cp2-latepeer-20261126/profiles` (4 `.nsys-rep` and 4 exported `.sqlite`).

## Question

The late-peer run of 2026-11-26 succeeded as a job but its verdict refused on every rank with
`ambiguous completion: no unique grouped Work event`, selection `none`. The earlier report
(`test_report_2026-11-26_dense_te_cp2_late_peer_native.md`) attributed that to missing profiler
evidence and left one decision open: whether a different export of the preserved captures, or a new
four-GPU capture, would expose the event identity of the flagged record and so let the ordering be
decided.

This report answers that question from the preserved captures alone. **Neither a re-export nor a
re-capture can recover it**, and neither is needed, because the instrument's own NVTX ranges already
carry a unique attribution.

## Method

`inspect_event_identity.py` (kept beside this report) reads each exported capture read-only and asks
two independent questions per rank:

1. For each CUDA event record and wait API, how many calls carry an event identity in a CUPTI
   activity row — a `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row for a record, a
   `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` row for a wait.
2. For each `native-late-peer-order|event=drain` and `event=join` NVTX range, which record and wait
   calls fall strictly inside it on the range's own host thread.

Command, run on the lead host with no GPU:

```bash
/usr/bin/python3 -I /data/ycfeng/tmp/cp2-lead-1126/latepeer/inspect_event_identity.py \
  --directory /data/ycfeng/tmp/cp2-latepeer-20261126/profiles \
  --output /data/ycfeng/tmp/cp2-lead-1126/latepeer/event_identity.json
```

Full machine-readable output: `event_identity.json`.

## Finding 1: the record API PyTorch uses emits no event identity at all

Per rank, calls and the number of those calls carrying an event identity:

| API | rank 0 | rank 1 | rank 2 | rank 3 | identity rows |
| --- | --- | --- | --- | --- | --- |
| `cudaEventRecord_v3020` | 7,531 | 7,531 | 7,681 | 7,681 | all of them |
| `cudaEventRecordWithFlags_v11010` | 13,106 | 12,696 | 13,242 | 12,828 | **none, on any rank** |
| `cudaStreamWaitEvent_v3020` | 10,733 | 10,733 | 10,753 | 10,753 | all (sync rows) |
| `cudaEventQuery_v3020` | 15,515 | 35,822 | 17,296 | 30,793 | 14,662 / 14,252 / 15,057 / 14,643 |
| `cudaStreamSynchronize_v3020` | 418 | 418 | 519 | 519 | all (sync rows) |

Every `cudaEventRecord` call produces exactly one `CUPTI_ACTIVITY_KIND_CUDA_EVENT` row naming its
event and stream. Every `cudaEventRecordWithFlags` call produces **no** row in either table, on all
four ranks, across roughly 51,900 calls. `cudaEventRecordWithFlags` is the API PyTorch's CUDA event
wrapper issues, so the producing side of essentially every event this workload creates is anonymous
in the trace.

This is what the earlier report saw as "flagged record `900961` has no event row". Correlation
`900961` is a `cudaEventRecordWithFlags` call; correlation `900955`, which did have an event row, is
a `cudaEventRecord` call. The difference is the API, not a dropped record. It is a property of what
CUPTI emits, so no export option of `nsys` can add it and a fresh capture with the same tooling
would reproduce it exactly.

## Finding 2: the identities that do appear are recycled, so they are not unique anyway

Counting distinct event identifiers per rank: 7,704 / 7,294 / 7,695 / 7,284 appear on the wait side,
while only 263 / 264 / 380 / 380 ever appear on a record side — 7,670 / 7,259 / 7,674 / 7,263 are
waited on but never observably recorded.

Worse for the original approach, the identifiers are reused within one rank. On rank 3 the twelve
drain waits consume only ten distinct identifiers: `5550` and `5562` each appear twice. So even if
the record side had been visible, matching a wait to a record by event identity alone would have
been ambiguous on that rank. The refusal was not reporting a gap in the capture; it was asking for a
key that is not unique.

## Finding 3: the instrument's own NVTX ranges already give a unique attribution

The diagnostic brackets each wait in an NVTX range. Those ranges are present and complete in all
four captures: twelve `event=drain` and twelve `event=join` ranges per rank, matching the twelve
trials per rank, alongside `post`, `group_end`, `lane`, `clock`, `signal`, `await_signal`, `delay`
and `invocation`.

What each range contains, identically on all four ranks:

- **`event=drain`**: exactly one `cudaStreamWaitEvent` and no record call. All twelve waits are on
  stream 23. The event is produced outside the range, which is why identity matching failed here.
- **`event=join`**: exactly one `cudaEventRecordWithFlags` followed by exactly one
  `cudaStreamWaitEvent`, on stream 7. Producer and consumer sit inside the same range, so the
  pairing is fixed by containment even though the record is anonymous.

Containment therefore yields a one-to-one attribution for all 48 drain waits and all 48 join waits
across the four ranks, with no reliance on event identity. For the join case it also recovers the
record-to-wait pairing that identity matching was meant to supply.

## Finding 4: the two code sites that cannot be satisfied, and why the repair is local

`late_peer_profile.py` already brackets by NVTX range — its `contained(call, group)` and
`contained(call, drain)` helpers are exactly the containment test used above. It then additionally
demands the event identity in order to pair a record with the wait that consumes it, and that second
demand is the unsatisfiable one. Two sites:

- `event_chain`, lines 80-89. A record is only collected into `saved` when
  `CUPTI_ACTIVITY_KIND_CUDA_EVENT` yields a row for its correlation on the NCCL stream. For
  `cudaEventRecordWithFlags` there is never such a row, so `saved` is empty and the `one(...)` over
  record-wait pairs at line 88 has nothing to choose from. That is the
  `no unique grouped Work event` refusal, reached with `waited` correctly holding the one drain wait.
- `join_event`, lines 156-157. The join record is found as an API call, but the following
  `CUPTI_ACTIVITY_KIND_CUDA_EVENT` lookup returns no row, so it refuses with `ambiguous join record`
  before the stream check at line 160 can run.

The code's own comment at line 92 — "CUDA can recycle event IDs. Do not bind a wait to an older
recording on another stream/thread" — anticipated the recycling that finding 2 measured. With
containment supplying the pairing, no identity is bound, so the guard the comment protects against
has nothing left to protect: the recycling check at lines 93-99 becomes unnecessary rather than
weakened.

The repair is correspondingly small. Everything downstream of the pairing already tolerates a
missing device event timestamp: `record['stamp']` is `null` whenever the export lacks
`deviceTimestamp`, and lines 105-120 already derive an upper bound from the first successor issue on
the same NCCL stream for exactly that case. The causal bounds at lines 100-102 need only the record
API call's own start and the kernel and remote timings, none of which depend on event identity. So
obtaining the record from the contained API call, with no event identity and no timestamp, feeds the
existing machinery unchanged.

## Conclusion and consequence

The open decision is settled: **do not re-export, and do not spend another four-GPU capture.** The
missing evidence is not missing from the capture; it is never produced by CUPTI for the record API in
use, and the identity key is not unique where it does exist.

The diagnostic's completion rule should bind each drain and join wait to its enclosing NVTX range on
the same host thread, and require that each range contain exactly one wait — a condition the
preserved captures satisfy on every rank. The current rule, which refuses when it cannot name the
event, is unsatisfiable with this tooling and must be replaced rather than relaxed; it is not a
fallback or a tolerance, it is a different and stronger key.

This change is not yet implemented. It belongs on the consolidated branch so the four parallel lines
stop diverging, and is therefore sequenced after the timing-units merge lands.

## Verification limits

- Read from the already-exported SQLite files, not re-exported from `.nsys-rep`. The API identity
  finding is about what CUPTI emits, so a re-export cannot change it; the NVTX containment finding
  rests on rows already present.
- "Contained" means the runtime call's start and end lie within the range on the range's own host
  thread. Device-side execution order is not asserted here.
- Observed on one capture of one case. The per-API identity behaviour is a tooling property and is
  expected to hold generally; the exact counts are specific to this run.

## Addendum, same date: the next refusal has the same shape

With containment in place (`d03a9aa`) all four ranks resolve 12 drain pairs and 12 join pairs, and
the `ambiguous completion` refusal is gone. Selection is still withheld, now with the reason
`drain wait and grouped Work have different CUDA device IDs` on ranks 1 to 3. Measured from the same
four preserved captures, that reason rests on another field the tracer does not populate.

Each rank's process holds exactly **one** CUDA context and one device:

| capture | context table says context 1 is on device | every kernel row reports device | every synchronization row reports device | synchronization rows |
| --- | --- | --- | --- | --- |
| rank 0 | 0 | 0 | 0 | 25,813 |
| rank 1 | 1 | 1 | **0** | 25,403 |
| rank 2 | 2 | 2 | **0** | 26,329 |
| rank 3 | 3 | 3 | **0** | 25,915 |

Both sides carry `contextId` 1, and `TARGET_INFO_CUDA_CONTEXT_INFO` places context 1 on device N for
rank N. So a synchronization row claiming device 0 while carrying context 1 contradicts the trace's
own context table on three of four ranks.

The alternative reading — that synchronization rows carry a process-local device ordinal rather than
the global one — does not survive the data either. The context table shows these processes can
address devices 1, 2 and 3, so all eight GPUs were visible and a process-local ordinal would also be
N, not 0. The field is therefore unpopulated for synchronization records, and rank 0 satisfied the
check only because its device ordinal happens to be 0.

Consequently `late_peer_profile.py:102` and the synchronize classification at `:133` compare a
populated kernel-table device against an unpopulated synchronization-table device. The check at
`:101`, which compares the `contextId` of the same two rows, is both valid and already passing on all
four ranks.

The repair follows the same principle as the containment change: resolve a synchronization row's
device through the context the trace declares for it, instead of trusting a field the trace leaves
empty. Because each capture holds exactly one context on exactly one device, that is at least as
strong as the current comparison — the context table maps context to device uniquely — while no
longer asking for something absent. This is not a relaxation of the same-device requirement; it is
the same requirement evaluated against evidence that exists.

Unchanged limits: observed on one capture of one case; "every row" above means every row in these
four exports, and the per-field population behaviour is a property of the tracing tooling rather
than of this workload.
