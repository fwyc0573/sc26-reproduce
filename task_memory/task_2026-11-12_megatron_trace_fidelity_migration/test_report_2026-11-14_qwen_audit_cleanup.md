# Task-Owned Qwen Audit Copy Cleanup

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Removed four unused local JSONL copies after exact cloud-source and consumer qualification. |

The user explicitly authorized removal of task-created large/smoke artifacts and repeated the local storage reminder. Four completed Qwen analysis JSONL copies under `/data/ycfeng/tmp` were removed. Required runtime, shared initial weights, current captures and source evidence are retained.

Exact preflight: `python3 /data/ycfeng/tmp/megatron-cleanup-audit-preflight-1114ev.py`, localPython3.10.6. It streams file hashes, binds every source to retained16-case/rank comparison reports, checks current frozen manifests, and checks accessible process command lines/open descriptors. No candidate consumer or current frozen reference was found.

Exact cloud read: `timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 55s python3 -' < /data/ycfeng/tmp/megatron-cleanup-cloud-originals-1114ev.py > /data/ycfeng/tmp/megatron-cleanup-cloud-originals-1114ev.json`. Every one of46original files remains in the personal cloud. All46completeSHA256values match the original retained reports. Remote paths are confined to `/mnt/ws-jfs/ycfeng`; corresponding canonical cloud paths remain `/mnt/codesign-exp/ycfeng`.

Deletion rereads each complete local SHA256 and checks exact remote path/hash sets before unlinking the four task files. An initial count guard wrongly assumed30remote originals; it failed before deletion. The corrected verification derives the full46-file set from the preflight manifest and does not use that unsupported count assumption.

| Deleted local file | Bytes |
| --- | ---: |
| `/data/ycfeng/tmp/megatron-qwen-pipeline-audits-1113d.jsonl` | 76713487 |
| `/data/ycfeng/tmp/megatron-qwen-native-other-audits-1113b.jsonl` | 67027700 |
| `/data/ycfeng/tmp/megatron-qwen-self-audits-1113c.jsonl` | 38365150 |
| `/data/ycfeng/tmp/megatron-qwen-self-tp-audits-1113c.jsonl` | 38348226 |

Expected: all cloud originals unchanged, all four unused local copies absent. Actual: **PASS**. Removed logicalbytes220454563; allocatedbytes220463104; observed available-space increase220463104bytes (210.250000MiB). `/data` available afterward62.380955GiB. Other host writes can change overall available space.

Evidence: `cleanup_audit_preflight_1114ev.json`, `cleanup_audits_1114ev.json`; these preserve per-file size/hash, original cloud paths/hashes, retained report bindings and actual before/after space. Process-consumer checks apply to accessible local processes; approved remote jobs use declared input manifests. This cleanup does not establish any new timing/migration acceptance.
