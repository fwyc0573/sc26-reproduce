# Completed Phase M validation scratch cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Removed the completed lead validation tree after preserving outcomes and log digests in the published reports. |

The user authorized cleaning completed task smoke/history scratch. This step removed only `/data/ycfeng/tmp/trace-fidelity-q6-20261207`. Required inputs, historical failures, active agent scratch and durable reports remain retained.

Command: `python3 /data/ycfeng/tmp/cleanup_trace_fidelity_q6_20261207.py` (host Python 3.10.6). This filesystem operation required no GPU or test suite.

Expected: exact direct-parent containment, current owner, non-symlink directory, no matching non-ancestor process command lines, no readable open descriptor into the tree, and no `lsof -nP +D` rows. Observed: all checks passed, `references=[]`, `lsof` exit 1 with empty stdout; target absent after removal. **PASS**.

Removed 14,293 files, 5,240 directories and 415 symlinks; 57,640,124 logical bytes and 100,859,904 allocated file bytes. Available disk space changed from 191,632,068,608 to 191,734,943,744 bytes, an observed increase of 102,875,136 bytes. The difference includes directory blocks and concurrent filesystem activity; it is not an exact per-tree attribution.

Inspection limits: 113 `/proc/*/fd` directories denied reads. `lsof` warned about unrelated virtiofs and nsfs mounts; it returned no target references. Results and exact original validation commands/log digests remain in the 2026-12-07 Ticket09 reports, live GPU accounting report, and `progress.md`, published in commit `f22ffc71ee55a9d66692dc8e38ab78fbdbbae233`. Their removed raw-log paths now describe historical validation-time locations.

The cleanup result JSON is `/data/ycfeng/tmp/cleanup_trace_fidelity_q6_20261207.json`. No RJob was stopped or submitted. Tickets09/10/11 remain in progress and the source candidate remains pending verified simulator repair.
