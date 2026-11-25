# Test report: `dense_te_cp2` full fifteen-step recording, qualification and strict replay on H800 (ticket 03)

| Date | Change |
| --- | --- |
| 2026-11-26 | First version: formal recording, CPU qualification and four one-H800 strict replays; ticket 03 criteria 1 and 3 ticked. |

## Scope

Formal evidence that the operand-qualified replay of `dense_te_cp2` (Megatron-Core v0.20.0,
`685fb8bd`, four ranks, pipeline parallel 2, context parallel 2, `p2p`, Transformer Engine 2.20.2,
BF16) reproduces the native run over the full fifteen-step window. No timing is accepted here.

## Environment

- Checkout `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`; recording and
  qualification at the sources frozen in their receipts; strict replays submitted at `88cba35`
  (bound replay sources unchanged from `5f3dba4` through `dc6e850`).
- Image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775…e101e4`, Python 3.12.13, Torch
  2.11.0+cu130, `CUDA_DEVICE_MAX_CONNECTIONS=1`, creator `i-fengyicheng`, group `codesign`,
  not preemptible. All jobs submitted through the StepMind Python `RJobBackend` by the GPU
  executor (prompts under `/data/ycfeng/tmp/ds4_runs/prompts/`, labels `cp2-order-pilot-1125`).

## Runs

| Step | Job | Resources | Container (UTC, 2026-11-25) | Terminal |
| --- | --- | --- | --- | --- |
| Native recording, 15 steps | `exp-1126-014929-746135` | 4 H800, node `gpu-h800-0260` | 18:41:35 to 19:25:30 | Succeeded, released |
| CPU qualification | `exp-1126-033230-676720` | 16 CPU | about 19:36 to 21:10 | Succeeded, released |
| Strict replay rank 0 | `exp-1126-051830-684627` | 1 H800, node `gpu-h800-0329` | 21:18:42 to 22:11:42 | Succeeded |
| Strict replay rank 1 | `exp-1126-051934-395025` | 1 H800, same node | 21:19:57 to 22:11:42 | Succeeded |
| Strict replay rank 2 | `exp-1126-052049-121563` | 1 H800, same node | 21:21:18 to 22:13:46 | Succeeded |
| Strict replay rank 3 | `exp-1126-052159-800069` | 1 H800, same node | 21:22:04 to 22:13:44 | Succeeded |

Strict replay command per rank (from `receipt_rank<R>.json`):
`python -u tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory <recording> --qualification-report <qualification report> --output-directory <replay directory>/rank<R> --rank <R> --case dense_te_cp2`.

## Results

| # | Check | Passing condition | Actual | Verdict |
| --- | --- | --- | --- | --- |
| 1 | Recording complete | 60 rank-steps, 192 context operand files per rank-step, source hashes unchanged, job Succeeded | 60 rank-steps, 11,520 files, 915 GB, `source_hashes_unchanged true`, no preemption or cleanup event | PASS |
| 2 | Qualification: every exchanged value checked sender against receiver and bound to the recording | `passed true`, bound to recording business digest | `passed true`; 60 rank-steps, 240 pipeline operands, 542 input-only reductions; report SHA-256 `64c0fda779718b27…`, recording business `2b4c2ad3aeabc096…` (both recomputed by the lead) | PASS |
| 3 | Replay consumes the qualified operands of this recording | each rank's replay reports the same qualification and manifest digests | all four: `qualification_sha256` `64c0fda7…`, `context_manifest_sha256` `4637b62c…`, `pilot_steps` none | PASS |
| 4 | State after replay equals the native run | `comparison.exact true` for 15 of 15 steps, every compared field equal | all four ranks: 15 of 15 steps exact; 18 fields per step (loss returned, gradients before and after data-parallel reduction, gradients before the optimizer, optimizer and its state, model weights after the optimizer, random state before and after, scheduler, batches, pipeline operands, counts); 6 initial fields equal | PASS |
| 4b | Every locally computed send equals the recorded one at its exchange | strict mode raises at the exchange when the defined bytes of a local send differ (`context_operand_runtime.py:176-180`) | no refusal on any rank over 15 steps (inferred from the completed runs; the per-send digests are in the cloud audit files and were not read back by the lead) | PASS |
| 5 | Replay run completed | `passed true`, `execution_completed true`, exit 0, 60 pipeline receives per rank | true, true, 0, 60 on all four ranks | PASS |
| 6 | Sources unchanged during each replay | start and end digests of the bound harness files equal | equal on all four ranks | PASS |

Lead's own verification: read the four business receipts
(`target_dense_te_cp2_strict_replay_business_20261126_rank<R>.json`, copies of the worker output):
15 steps each, all `exact`, digests as above.

Reported source drift relative to the recording (expected, from the merge that added the
elapsed-time instrument): `target_dense_fake_work.py` re-frozen, `context_operand_runtime.py`
changed after the recording. Pinned Megatron and library sources unchanged.

Other observations: 52 to 53 minutes per rank; steps take 189 to 309 s (median about 200 s);
GPU utilization 3.3% to 3.9% on average (the replay is bound by reading recorded values and
hashing state on the CPU).

## Limits

- No timing evidence. The replay's elapsed-time price measurement is being redesigned
  (reviews `0cc4bf8d`, `fc0d9140`).
- The refusal cases of criterion 2 (wrong peer, swapped round, missing final gradient exchange,
  unconsumed operand) are shown by CPU fault injection only
  (`test_report_2026-11-25_dense_te_cp2_operand_path_cpu.md`); they were not exercised against the
  formal manifest, so criterion 2 stays open.
- Review `fc0d9140` F003: the replay returns two handles per exchange where the native run has one
  Work. This does not affect state equality; it matters for prices and is assigned.

## Artifacts

- Cloud: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_native_inputs_20261125cp2inputs`
  (recording), `…/target_dense_te_cp2_strict_replay_20261126/rank<R>` (replay business and audit).
- Local: `/data/ycfeng/tmp/cp2-formal-20261126/` (launcher, logs, receipts, GPU samples, platform
  audit); executor summary copied as `target_dense_te_cp2_strict_replay_20261126_executor_summary.md`.
