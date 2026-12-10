# Reclaim local space during the formal run

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Release the independent rank 2 SQLite export after the review and retain the four unverified downloads. |
| 2026-12-10 | Record verified mirror and expired test cleanup. |

**PASS. Cumulative local file blocks freed: 13,504,892,928 bytes (12.58 GiB).**

During the formal run, removed eight local downloads of closed non-overlap profiles and six expired pytest fixture directories. Regular-file blocks reclaimed in this first pass: **13,288,792,064 bytes (12.38 GiB)**. `/data` had 3.01 GiB available at the initial check and 17.76 GiB after cleanup. This is a shared filesystem, so that change need not equal the removed files’ blocks. [Exact paths, retained originals, hashes, and byte counts](phase_m_20261210_local_cleanup.json).

For each removed profile, the closed export receipt, a new digest of the local regular file and a new digest of the personal cloud original matched. Checked the published formal matrix and local inode identity, and checked open files with `lsof` just before unlinking. Removed pytest fixtures only after matching the retained pass logs and observing no local open files. Confirmed all 14 removed paths are absent and their receipt/log paths still exist. Four slow profile digest checks did not complete in the time allowed; these local files remain. At that checkpoint all SQLite exports, cloud originals and active simulation inputs remained.

Commands from `kun-workspace-vgen2`, `/usr/bin/python3`, local disk only; rerunning the removal commands is unnecessary:

```sh
F=/data/ycfeng/tmp/t10-r4-probe-dec10/formal-first
df -B1 /data/ycfeng
systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 -B -u "$F/cleanup_mirrors.py"
/usr/bin/python3 -B -u "$F/remove_closed_mirrors.py"
/usr/bin/python3 -B -u "$F/cleanup_pytest.py"
```

The first command for profiles collected verified identities; its `fuser` step was unavailable and removed nothing. The installed `/usr/bin/lsof` was checked on the open cleanup journal before using it on the verified identities. The second profile command produced the actual removal journal. No remote deletion or GPU operation was needed.

After the independent numerical review completed, removed its `rep0-independent/rank2-on-nvtx.sqlite` export (216,100,864 allocated bytes, 206.09 MiB). The formal `capture.nsys-rep` matched the original receipt digest `4eb5b4463e1c0e84b1da3707a30bd449f1caa535248cf7265199f87c8a28d51a`. The [review archive](phase_m_expert_overlap_20261210_formal4_review.tar.gz) matches the independent report, interval evidence and reproducing script. Checked `lsof -nP -- "$F/rep0-independent/rank2-on-nvtx.sqlite"` (no matching row), the regular-file inode, single link and lack of SQLite sidecars before removal. Verified the export was gone and the original local profile remained. No cloud paths were deleted.

A separate read-only check found that the four earlier local SHA reads had each exited 124 at 55 seconds, with no independent cloud digest recorded for the comparison. The four retained downloads occupy 7,159,173,120 allocated bytes; size alone is insufficient evidence to delete them. No further scan or retry was started. The [cleanup record](phase_m_20261210_local_cleanup.json) separates the two removal passes from retained files.
