# Full-window strict replay of dense_te_cp2 (four one-H800 jobs), 2026-11-26

Inputs: recording `target_dense_te_cp2_native_inputs_20261125cp2inputs`; qualification
`$T/target_dense_te_cp2_operands_20261125cp2operands.json`
(sha256 `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`, `passed true`, `pilot_steps null`).
Output: `$RP = /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_strict_replay_20261126`
(created by the replay worker; `rank<R>/{audit/rank<R>.json, business.json}` per rank).
Launcher: `$F/launch_strict_replay.py --rank <R>`; `$W` HEAD at submission `88cba351` (records-only commits since `5f3dba4`).

## Jobs

| rank | job | node | start (UTC) | end (UTC) | total | restart | gpu util avg/max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | exp-1126-051830-684627 | gpu-h800-0329 | 21:18:42 | 22:11:42 | 53m00s | 0 | 3.3% / 14% |
| 1 | exp-1126-051934-395025 | gpu-h800-0329 | 21:19:57 | 22:11:42 | 51m45s | 0 | 3.6% / 19% |
| 2 | exp-1126-052049-121563 | gpu-h800-0329 | 21:21:18 | 22:13:46 | 52m28s | 0 | 3.5% / 12% |
| 3 | exp-1126-052159-800069 | gpu-h800-0329 | 21:22:04 | 22:13:44 | 51m40s | 0 | 3.9% / 19% |

All four: `Succeeded`, creator `i-fengyicheng`, charged group `codesign`, non-preemptible,
`replica_exit_codes [0]`, no stop annotations, one platform event each (`Start replica`), no
preemption or cleanup event.

## Replay verdicts

| rank | passed | execution_completed | exact | exact steps (0-14) | recorded_state_steps | pilot_steps |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | true | true | true | 15/15 | 15 | null |
| 1 | true | true | true | 15/15 | 15 | null |
| 2 | true | true | true | 15/15 | 15 | null |
| 3 | true | true | true | 15/15 | 15 | null |

Per-step wall time in seconds from the worker log (`elapsed time per iteration`, 15 steps):

| rank | min | median | max | sequence |
| --- | --- | --- | --- | --- |
| 0 | 193 | 204 | 273 | 273 226 201 206 220 212 208 204 204 201 199 198 200 201 193 |
| 1 | 194 | 203 | 249 | 249 212 203 194 206 213 207 205 202 203 197 197 204 198 194 |
| 2 | 196 | 201 | 309 | 309 210 204 207 203 200 204 204 199 200 197 196 198 201 198 |
| 3 | 189 | 199 | 290 | 290 193 204 189 204 209 206 196 196 203 196 195 204 196 199 |

First-three-step averages: rank0 233 s, rank1 221 s, rank2 241 s, rank3 229 s — all below 360 s.

## Hashes and drift (identical on all four ranks)

- `qualification_sha256` `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`
- `context_manifest_sha256` `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`
- `harness_source_drift`:
  ```json
  {"context_native": {"refrozen": [".../tests/integration/megatron_fidelity/target_dense_fake_work.py"],
                      "unobserved": [".../tests/integration/megatron_fidelity/context_operand_runtime.py"]}}
  ```
- No excluded state fields; every step compares 18 fields and all are equal.
- Worker `sha256sum` of the four harness files equal at START and END for every rank, and equal to
  the on-disk hashes after the run.
- `pipeline_receives` 60 per rank (240 total pipeline operands over the window).
- `TARGET_DENSE_STRICT_FAKE_PASS <rank> 15` and `exit=0` in each log; `cp_exit=0` for the business copy.

## Files

`$F`: `launch_strict_replay.py`, `live_jobs.py`, `live_before_rank{0,1,2,3}.json`, `dryrun_rank0.json`,
`receipt_rank{0..3}.json`, `launcher_rank{0..3}.log`, `strict_rank{0..3}.log`,
`strict_business_rank{0..3}.json`, `source_hashes_rank{0..3}.txt`, `gpu_samples_rank{0..3}.csv`,
`audit_after_submit.json`, `audit_final.json`, `events_probe.py`, `events_result.json`, `summary.md`.
