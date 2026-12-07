# Completed Phase M validation scratch cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Removed two completed Dense flags fixture trees; retained initial failure and final24-pass evidence, releasing116,064,256allocated bytes. |
| 2026-12-07 | Removed two completed minimal-fix fixture trees after retaining original failures, baseline logs and JUnit; released1,683,456allocatedbytes. |
| 2026-12-07 | Removed five completed allocation-measurement fixture trees after543checks passed; retained each log/JUnit and every active launcher. |
| 2026-12-07 | Removed the completed initial Dense preparation scratch after F1 was fixed and published; retained selected original log hashes and active-job directories. |
| 2026-12-07 | Removed the completed lead validation tree after preserving outcomes and log digests in the published reports. |

The user authorized cleaning completed task smoke/history scratch. This step removed only `/data/ycfeng/tmp/trace-fidelity-q6-20261207`. Required inputs, historical failures, active agent scratch and durable reports remain retained.

Command: `python3 /data/ycfeng/tmp/cleanup_trace_fidelity_q6_20261207.py` (host Python 3.10.6). This filesystem operation required no GPU or test suite.

Expected: exact direct-parent containment, current owner, non-symlink directory, no matching non-ancestor process command lines, no readable open descriptor into the tree, and no `lsof -nP +D` rows. Observed: all checks passed, `references=[]`, `lsof` exit 1 with empty stdout; target absent after removal. **PASS**.

Removed 14,293 files, 5,240 directories and 415 symlinks; 57,640,124 logical bytes and 100,859,904 allocated file bytes. Available disk space changed from 191,632,068,608 to 191,734,943,744 bytes, an observed increase of 102,875,136 bytes. The difference includes directory blocks and concurrent filesystem activity; it is not an exact per-tree attribution.

Inspection limits: 113 `/proc/*/fd` directories denied reads. `lsof` warned about unrelated virtiofs and nsfs mounts; it returned no target references. Results and exact original validation commands/log digests remain in the 2026-12-07 Ticket09 reports, live GPU accounting report, and `progress.md`, published in commit `f22ffc71ee55a9d66692dc8e38ab78fbdbbae233`. Their removed raw-log paths now describe historical validation-time locations.

The cleanup result JSON is `/data/ycfeng/tmp/cleanup_trace_fidelity_q6_20261207.json`. No RJob was stopped or submitted. Tickets09/10/11 remain in progress and the source candidate remains pending verified simulator repair.


## Completed initial Dense preparation scratch

Removed exactly /data/ycfeng/tmp/ticket09-dense-preparation-20261207 after its author finished and its selected test/diagnosis results were retained in the Dense preparation reports. All four current Dense prepared plans, active launchers, raw cloud operands and historical negative results remain untouched. No tests were rerun for filesystem-only cleanup.

The tree contained 4766 regular files, 2568 directories and 99 symlinks. Regular-file logical bytes were 72,113,831; allocated file bytes were 84,893,696. /data available space changed from 191,212,175,360 to 191,297,642,496 bytes, an observed increase of 85,467,136 bytes. Concurrent filesystem activity limits attribution of the whole observed free-space change.

The exact non-symlink root and every retained child UID matched the current user; os.walk did not follow symlinks. Process command lines and readable /proc file descriptors contained no target references; bounded lsof -nP +D returned1 with empty stdout. There were115 unreadable /proc directories, so absence of references is limited to observable processes. Selected earlier validation logs and original historical-hash inventories were summarized and hashed before cleanup. Exact evidence:

| Evidence | Bytes | SHA256 |
| --- | --- | --- |
| pytest-final.log | 100 | 863f0e7cd8be16d28ce59271e4224a53baf2a9b9de61b3dae603f47d85e04ff0 |
| pytest-affected.log | 3121 | ac2d1ed43ea22ce79024324398e73def03fd7394652d94d7535897dd8a98a1f8 |
| historical_sha256.json | 1726 | 5cd401b900a500e6de480b31a1bef7dca5b4bb15269fd661cc13789067ac6f0e |

Selected test tails:

```text
pytest-final.log: ...........                                                              [100%] / 11 passed in 50.59s
pytest-affected.log: -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html / 479 passed, 19 warnings in 39.00s
```

The removed path is absent after cleanup. The local cleanup receipt is /data/ycfeng/tmp/dense-preparation-live-20261207/completed-initial-scratch-cleanup.json; source-bound receipts/inputs and the newer F1 red/green verification scratch were preserved.

The earlier source-candidate remark describes the first cleanup checkpoint. Ticket11 software milestone subsequently passed in317b56a; the current Phase M candidate still needs the remaining operational evidence and overall validation. Cleanup itself does not alter these gates.


## Completed allocation-measurement fixture trees

Command: `timeout 120s systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 /data/ycfeng/tmp/cleanup_phase_m_measurement_20261207.py` (host Python3.10.6). Exact targets were the root `pytest` and `{complete,fixture-red,fixture-green,final}/pytest` under `/data/ycfeng/tmp/phase-m-measurement-lead-20261207`. Original logs and JUnit files remain alongside the removed trees; their hashes and results were published inc8738a4. Expected: completed jobs, owned exact non-symlink targets, no observed process/descriptor or boundedlsof references. Actual: **PASS**, all five absent, references=[], lsof exit1/empty stdout for each.114procfd directories were unreadable; unrelated mount warnings remain in the cleanup JSON.

Removed 10566 regular files, 4975 directories and 199 symlinks; 69,328,287 logical bytes and 99,569,664 allocated regular-file bytes. Observed free space increased 101,040,128 bytes (191,110,524,928 -> 191,211,565,056); directory blocks and concurrent activity limit exact attribution.

Cleanup JSON: `/data/ycfeng/tmp/cleanup_phase_m_measurement_20261207.json`. A preliminary overly broad read-only rg file lookup encountered unrelated permission warnings and was terminated; it changed no files. The guarded cleanup itself inspected only the five exact trees and observable process references. No RJob was stopped; all active launchers, original inputs, historical negative findings, source proposals and agents' working directories were retained. No extra test is needed for this filesystem-only operation.


## Completed Ticket11 verification fixture cleanup

Reused the existing guarded cleanup implementation for exactly `/data/ycfeng/tmp/ticket11-fresh-20261207/verification`, after its215checks passed in9.19s. Removed852regular files and6,512,640allocated bytes (4,025,283logical); observed free-space increase6,631,424bytes. No command-line/readable-FD/lsof references were found.113procFD directories were unreadable; this observation limit is preserved. All active launchers/inputs and real business/readbacks remain. `verification.log` remains with the actual215-pass result; no rerun is needed for filesystem-only cleanup. Exact script/result: `/data/ycfeng/tmp/cleanup_ticket11_verification_20261207.py` and same-stem `.json`.


## Completed minimal-fix fixture cleanup

Removed only `/data/ycfeng/tmp/phase-m-minimal-fixes-20261207/fixtures` and `baseline-fixtures` after their completed14-pass/22-historical-fail run and unchanged-source baseline reproduction. Selected pytest/baseline logs and JUnit remain in the parent. Reused the existing exact-tree guard with these two explicit targets; command `timeout60s systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 /data/ycfeng/tmp/cleanup_phase_m_minimal_fixtures_20261207.py`, hostPython3.10.6.

Expected owned/non-symlink exact roots, no observable process/readable-FD/lsof references and both absent after cleanup. Actual PASS: references=[], lsof exit1/empty stdout for each;1,683,456allocated bytes removed,1,548,747logical bytes. Observed available-space delta+1,695,744bytes.113unreadableprocFDdirectories remain a visibility limit. Exact receipt `/data/ycfeng/tmp/cleanup_phase_m_minimal_fixtures_20261207.json`. Active CPU owners, new native/residual evidence and the Dense application failure were retained; no platform/control action or test rerun was needed.


## Completed Dense dataloader-flags fixture cleanup

Reused the exact-target guarded cleanup for `/data/ycfeng/tmp/dense-native-flags-preflight-20261207` and `/data/ycfeng/tmp/dense-native-flags-stable-20261207/fixtures`. Command: `/usr/bin/python3 /data/ycfeng/tmp/cleanup_dense_native_flags_fixtures_20261207.py` (host Python3.10.6). The initial23PASS/1FAIL log and JUnit are outside the first target; final24PASS log/JUnit are outside the second. Both remain available, along with the published Dense report. No test rerun was required.

Expected: owned exact non-symlink roots, no observable active command/FD/lsof references, and both targets absent. Actual **PASS**: removed=true, references=[], lsof exit1 with empty stdout for each. Each tree held512regular files,270directories and12symlinks; together116,064,256allocated bytes and114,150,448logical bytes were removed. Available bytes changed190,683,791,360 ->190,799,110,144, an observed115,318,784-byte increase; concurrent filesystem activity limits exact attribution.113procFD directories were unreadable; unrelated virtiofs/nsfs lsof warnings remain recorded.

Exact receipt: `/data/ycfeng/tmp/cleanup_dense_native_flags_fixtures_20261207.json`. All active native/qualification launchers, input operands, source manifests, original failures and Dense CPU prerequisites were retained. No RJob was stopped.
