# Reclaim local space during the formal run

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Record verified mirror and expired test cleanup. |

**PASS.** Removed eight local downloads of closed non-overlap profiles and six expired pytest fixture directories. Total regular-file blocks reclaimed: **13,288,792,064 bytes (12.38 GiB)**. `/data` had 3.01 GiB available at the initial check and 17.76 GiB after cleanup. This is a shared filesystem, so that change need not equal the removed files’ blocks. [Exact paths, retained originals, hashes, and byte counts](phase_m_20261210_local_cleanup.json).

For each removed profile, the closed export receipt, a new digest of the local regular file and a new digest of the personal cloud original matched. Checked the published formal matrix and local inode identity, and checked open files with `lsof` just before unlinking. Removed pytest fixtures only after matching the retained pass logs and observing no local open files. Confirmed all 14 removed paths are absent and their receipt/log paths still exist. Four slow profile digest checks did not complete in the time allowed; these local files remain. All SQLite exports, cloud originals and active simulation inputs remain.

Commands from `kun-workspace-vgen2`, `/usr/bin/python3`, local disk only; rerunning the removal commands is unnecessary:

```sh
F=/data/ycfeng/tmp/t10-r4-probe-dec10/formal-first
df -B1 /data/ycfeng
systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 -B -u "$F/cleanup_mirrors.py"
/usr/bin/python3 -B -u "$F/remove_closed_mirrors.py"
/usr/bin/python3 -B -u "$F/cleanup_pytest.py"
```

The first command for profiles collected verified identities; its `fuser` step was unavailable and removed nothing. The installed `/usr/bin/lsof` was checked on the open cleanup journal before using it on the verified identities. The second profile command produced the actual removal journal. No remote deletion or GPU operation was needed.
