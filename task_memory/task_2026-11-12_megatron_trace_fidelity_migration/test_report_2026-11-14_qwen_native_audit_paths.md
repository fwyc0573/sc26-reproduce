# Native TP2 Audit Path Repair

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded terminal/source verification, the observed pipeline failure, the path repair, and CPU recovery prerequisites. |

The actual native job `exp-1114-140439-397226` succeeded on H800 node0080 with container/owner exit0 and restart0. CPU qualification `exp-1114-140803-541498` failed on node0174 at06:11:56Z (14:11:56 HKT), container/owner exit1. Its parallel stage passed15952actual collectives; pipeline preparation failed with `KeyError: 'execution_completed'`. Rank0 continuation owner8864 exited1 before submission and never allocated a GPU.

## Cause and Change

`run_old_qwen_native_work.py` validated each rank audit, then reassigned `path` inside its parallel collective loop. The published `raw_audit` therefore named rank/step1/collectives.json instead of audit/rankN.json. The repair preserves separate `audit_path` and `manifest_path` values. It changes report identity only and does not alter model work, CUDA timing, replay arithmetic or captured operands.

## Verification

| Check | Command or evidence | Expected | Actual | Result |
| --- | --- | --- | --- | --- |
| Reproduce path failure | `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_qwen_native_work_report.py` before repair | Parallel capture must expose the wrong audit path | Parallel case failed; nonparallel case passed | PASS: cause reproduced |
| Verify repair | Same command after repair | Both modes publish the actual rank audit and retain all collective manifests | 2passed,3.18s; Python3.12.13 | PASS |
| Python3.9 worker syntax | `python3` with `ast.parse(..., feature_version=(3,9))` for recovery/worker/launcher1114n | All parse | 3PASS | PASS |
| SDK CPU resource serialization | `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-tp2-qualify-launch-1114n.py --dry-run` | 0GPU/8CPU/64000Mi; company image/local source | Exact requested shape;17prepared source/input hashes | PASS |
| Ended owners and source release | `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-ended-owner-check-1114m.py` | Exact creators/mounts/container states and unchanged recorded files | Owners65086/87199/76600 exit0;52203/8864 exit1;855hashes unchanged | PASS |
| Failure RCA | Bundled `collect_failure_evidence.py`, exact job/replica,06:10–06:13Z, personal wrapper, timeout40 | Bind initiating error to actual objects and time | All8query sources succeeded;8incident log rows; traceback precedes critical-task cleanup | PASS |

Owner87199's analysis receipt has no separate source hash map; its completed three CPU jobs and containers are verified, and its output-shapes source is covered by the Dense capture's276hashes. Missing manual stop actor/reason/request time remain UNKNOWN. No initiating stop or preemption is inferred from later cleanup.

## Recovery and Limits

The new CPU recovery script `/data/ycfeng/tmp/megatron-qwen-tp2-recover-report-1114n.py` will read the eight original rank audits, require exact equality with every saved rank summary and source identity, and publish `qwen_tp2_native_work_recovered_1114n.json` with only eight changed audit paths plus recovery provenance. Original `qwen_tp2_native_work_1114c.json` and failed1114i cloud artifacts remain unchanged. The unique0GPU qualification1114n then reruns the existing actual parallel/pipeline/optimizer qualifiers and prepares rank0. Actual recovered-input qualification and complete GPU state are pending; the mocked regression establishes report behavior only.

The complete Dense capture and automatic baseline analysis have ended. Their original simulator outputs retain the prior batch ID defect. All360formal event/active trace files have now been rebased through the corrected preparer, preserving6120record payloads outside batch_id. The90simulations completed; independent per-operation duration and arithmetic checks remain the next verification step. No formal accuracy PASS is claimed here.
