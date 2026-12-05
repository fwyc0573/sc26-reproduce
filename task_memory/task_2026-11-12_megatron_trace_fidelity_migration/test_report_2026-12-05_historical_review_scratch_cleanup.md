# Historical Review Scratch Cleanup — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Removed 27 inactive historical review scratch directories after process and open-file checks; recorded exact disk-space evidence. |

## Scope and acceptance

The cleanup target was limited to direct child directories of `/data/ycfeng/tmp/codex-review` whose UUIDs match `codex-review-*` records deleted from the task checkout by commit `6452a1a`. Acceptance required all 27 targets to map to those deleted records, no active process or open file to reference a target, all 27 directories to be absent afterward, and registered task evidence to remain untouched.

## Commands and environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch `trace-fidelity-cp2-consolidation`, initial `HEAD=9f6dda78db6cb32c70f881d00fdc1a7750b0bf8f`.
- Host versions: Python `3.10.6`, `lsof 4.93.2`, Git `2.34.1`.
- Target discovery used `git diff-tree --no-commit-id --name-only --diff-filter=D -r 6452a1a^ 6452a1a -- task_memory/task_2026-11-12_megatron_trace_fidelity_migration`, then intersected the deleted review IDs with direct non-symlink directories under the fixed `/data/ycfeng/tmp/codex-review` parent.
- A Python 3.10.6 stdin script checked process command lines and accessible `/proc/*/fd` links, counted each target tree with `lstat`, and verified each cleanup path was an exact UUID direct child, a real directory, and resolved beneath the fixed parent.
- Open-file check: `timeout 60s lsof -nP -F pfn` with one `+D /data/ycfeng/tmp/codex-review/<UUID>` pair for each of the 27 targets. The command was assembled by the Python stdin script from the verified target set.
- Cleanup used Python `shutil.rmtree` on those 27 validated paths only; the same script checked that all target paths were absent and measured `/data` available bytes immediately before and after.
- No test suite was run; this was a one-time filesystem cleanup.

## Results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Deleted-history UUID mapping | Exactly 27 target directories | 27 deleted review IDs, 27 existing matches, 0 missing | PASS |
| Active references | No target command line or open file | 0 process command-line matches; `lsof` returned no target rows (exit 1, empty stdout) | PASS |
| Removal | 27 targets removed, none remaining | 27 removed, 0 remaining; `/data/ycfeng/tmp/codex-review` decreased from 336 to 309 direct directories | PASS |
| Target footprint before removal | Record exact tree size | 38,558 directories; 219,689 files/links; 2,411,923,717 logical bytes; 3,176,914,944 allocated bytes | PASS |
| Filesystem space | Available space increases | `/data` available space increased by 3,199,098,880 bytes during removal | PASS |
| Durable evidence | Registered inputs, measurements and task records remain | Cleanup touched only the 27 UUID directories under `/data/ycfeng/tmp/codex-review`; worktree evidence was unchanged | PASS |

The `/proc` scan could not read 114 fd directories, including 12 same-UID session/service processes. Their readable command lines had no target UUID; `lsof` reported no open files under any target. Its only warnings concerned unrelated `virtiofs` and `nsfs` mounts. The immediate `statvfs` free-space delta is the observed release; it can differ slightly from summed file allocation while other filesystem activity continues.

## Removed directories

```text
05da149d-1f64-457f-9508-80f89c5953a5
061f30fc-7f14-49bf-9b1e-f2ba2c9922fa
0cc4bf8d-68d7-4103-ab7c-1c5161392e45
2e19938e-4a66-4289-a5fe-3f73a2d71871
3b8de3af-d5a2-4b46-94b6-33b1babf5f2f
41d461b8-0300-4cc6-83e0-3abcf2b34acd
465b591b-b6d8-4e24-bad1-4916cdd29c5a
4b948c85-08cc-4dd6-af01-1cf250646d1f
4c3ac0ba-a5fc-4281-a885-f4969e63b0f2
55449a92-6cc1-462f-9287-e09cbacc3413
70a09b6f-4cda-4547-88da-53ca8301c7ea
738ae214-ddda-47fc-bbaa-a678efb6e079
81f8cb36-09ca-4c10-adb5-0aecd77d6aed
85dfcae4-0eb1-4d83-a414-a34b8919fb09
88d7f273-e691-4b4a-9a70-fe5ea2489268
96643a4c-08db-49ac-94a4-9d06b325e71d
a52ba106-d44f-4d95-b6df-f9dd24347b9b
b84469c3-68c0-4a92-98c8-4c743dba5572
bf6c98bb-caa2-46a2-921d-4576b792e88d
c08c7635-63d0-4d89-bae7-eac9bc7d5d82
d2896233-72c6-4109-a4ef-75de5cb7b1f4
d5510b05-5ca3-4ca4-84de-f2c602c18039
d682dd8d-a098-4242-92f2-8597fc9b1191
e0cb61d3-df8a-495f-a390-7073bfe67f83
e6d0a737-91ad-4c83-b81c-89fd315037c1
faf3fdec-f193-437b-9ca1-8e6bc0bf59b7
fc0d9140-55f1-4ee5-b0fb-f4410d1c066a
```

## Decision state

Ticket05 remains 7/9 verified. Criterion6 remains FAILED/open because the current worker-runtime and output-storage upper bounds are unmeasured; Criterion9 remains TODO/open. The user's 2026-12-03 decision against additional Track A capture/control preparation remains in force. No GPU work or approval entry was added by this cleanup.
