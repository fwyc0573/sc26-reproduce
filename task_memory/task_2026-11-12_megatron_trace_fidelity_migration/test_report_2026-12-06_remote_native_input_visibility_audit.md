# Remote native-input visibility audit — 2026-12-06

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-06 | Recorded the read-only cloud-volume visibility audit for the missing CP1 formal stores and retained CP1/CP2 `op1128a` pilot stores. |

## Scope and authority

This audit checks whether the task's expected native-input directories are currently visible on the personal cloud volume and whether the retained `op1128a` directories can be mistaken for formal input. It is a read-only visibility and provenance check. It does not submit, inspect, stop or modify an RJob, write or delete cloud data, run a GPU worker, or change any acceptance gate.

The fixed target remains Megatron Core `core_v0.20.0` at commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The active local worktree is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, branch `trace-fidelity-cp2-consolidation`, HEAD `1a0888b690ab08ca0d42c3bac89078924aa7c8d9`.

## Commands and expected checks

The local mount check was run from the active worktree:

```bash
stat -c '%F %n' /mnt/codesign-exp
mountpoint -q /mnt/codesign-exp
findmnt -T /mnt/codesign-exp
```

Expected result: the cloud volume is available locally. Actual result: `/mnt/codesign-exp` does not exist on this host; `stat` returned `ENOENT`, `mountpoint` returned nonzero, and no mount entry was reported. This prevents a local filesystem read of the cloud volume.

The remote read-only check was run as the personal user through SSH:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 shai-ycfeng 'python3 - <<\'PY\'
# Read-only existence, file-count, byte-count and selected JSON-field inspection.
# The full command is retained in the session evidence; it reads only
# /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112.
PY'
```

The remote task root was `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112`. The check tested the two expected short CP1 formal stores, the two retained long `op1128a` stores, their `business.json` records and their `native.log` headers.

## Results

| Check | Expected result | Actual result | Status |
| --- | --- | --- | --- |
| Local cloud mount | `/mnt/codesign-exp` is readable | Path is absent on the local host | PASS for recorded limitation |
| CP1 short formal store `target_dense_te_cp1_native_inputs_20261125cp1inputs` | Formal native-input directory exists | Directory absent on the remote task root | BLOCKER CONFIRMED |
| CP1 short formal store `target_dense_te_cp1_native_inputs_20261126cp1formal4` | Formal native-input directory exists | Directory absent on the remote task root | BLOCKER CONFIRMED |
| CP1 long `op1128a` pilot store | Retained pilot is visible | Directory exists; 144 files; 101,295,196,575 logical bytes | PASS for visibility |
| CP2 long `op1128a` pilot store | Retained pilot is visible | Directory exists; 1,822 files; 252,522,766,167 logical bytes | PASS for visibility |
| CP1 pilot business record | Declared two-step pilot metadata is intact | `execution_completed=true`, `qualified_native_operands=true`, `pilot_steps=2`, `total_rank_steps=8`, `formal_eligible=false` | PASS for pilot metadata |
| CP2 pilot business record | Declared two-step pilot metadata is intact | `execution_completed=true`, `qualified_native_operands=true`, `pilot_steps=2`, `total_rank_steps=16`, `formal_eligible=false` | PASS for pilot metadata |
| Pilot source identity | Current source can consume pilot as formal input | The local source audit found 26 changed repository pins among 1,892 unique paths | FAIL for formal reuse |

Both pilot business records bind target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, use Python `3.12.13` and Torch `2.11.0+cu130`, and state that the scope is two-step deterministic operand recording for strict replay and cold cost probes only. The CP1 record reports four H800s on `gpu-h800-0319`; the CP2 record reports eight H800s on `gpu-h800-0302`.

The remote directory counts are logical file counts and the sum of regular-file sizes returned by the read-only scan. They are visibility evidence, not a storage-capacity upper bound and not a formal acceptance measurement.

## Interpretation and gate disposition

The remote check confirms that the two `op1128a` stores remain durable historical pilot artifacts. It also confirms that the two expected CP1 formal native-input stores are absent from the remote task root. The pilot stores cannot fill that gap: each has only two pilot steps, each business record sets `formal_eligible=false`, and the current-source audit found 26 repository hash mismatches. Copying, relabeling, tolerance-adjusting or upgrading either pilot would break the source-bound evidence contract.

Ticket01 therefore remains in progress. Its source-bound CPU readiness from 2026-12-05 remains valid, while fresh formal native inputs and qualification, formal simulator replay and the matched numerical report remain open. No Ticket01 acceptance checkbox changes.

Ticket05 remains `7/9 verified` for Criteria 1, 2, 3, 4, 5, 7 and 8. Criterion6 remains `FAILED/open` because qualified 32 MiB H800 transport, current worker-runtime and current output-storage upper bounds are still absent. Criterion9 remains `TODO/open`; `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty. The dependency graph remains `05 -> {06, 07} -> 08 -> 04`.

## Verification limits and preservation

This audit read remote directory metadata, selected business records and log headers through a read-only SSH command. It did not hash every remote payload, inspect native timing values, run SQLite analysis, run the simulator, or compare compute/step accuracy. The local cloud mount absence means the remote visibility check is the authoritative observation for this round.

The pilot directories and their durable local provenance records were preserved. No task scratch file was removed in this round because the visible pilot stores are durable evidence rather than completed smoke output. No GPU/RJob operation, approval change, source edit, force-push or main-branch change occurred.
