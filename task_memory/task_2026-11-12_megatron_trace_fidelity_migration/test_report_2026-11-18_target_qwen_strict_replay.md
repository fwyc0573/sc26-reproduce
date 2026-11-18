# Complete Target Qwen Input Qualification and Strict Replay

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-18 | Verified final TP recapture and documented the exact CPU successor command. |
| 2026-11-18 | Recorded the TP-only recapture identity and checked the incremental migration skill. |
| 2026-11-18 | Verified cached linear aliases in real Gloo forward and backward. |
| 2026-11-18 | Verified fixed fake dataset entry against all 1,920 native batches. |
| 2026-11-18 | Verified the complete Expert operand receipt, final TP job states and cached alias reproduction. |
| 2026-11-18 | Recorded complete TP CPU PASS, expert fixed-cycle rejection, original-input cycle diagnosis and active strict replay. |

## Scope and environment

P5b of the existing migration task. Target remains Megatron core_v0.20.0 commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. Source worktree is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, inherited HEAD `66b75a4`; the diagnostic code addition is recorded in the completed CPU receipt by SHA-256. Source receipts retain exact commands and all source identities.

- Submission: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6, brainpp2.8.6, personal `i-fengyicheng`, `STEPMIND_BACKEND=rjob`, charged group codesign.
- Actual runtime: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, PyTorch2.11.0+cu130, CUDA13, NCCL2.28.9.
- Image: `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.
- Source mount: `100.96.128.195:/data/ycfeng:/data/ycfeng`. Cloud access is confined to `/mnt/codesign-exp/ycfeng`.
- Cloud prefix below: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112`.

## Complete CPU qualification

Expected: each case reconstructs every original native input for all8ranks ×15steps, with exact parallel, pipeline, MoE, initialization and reduction identities. No recorded native output may substitute for computation from the original sends.

| Check | Observed | Result |
| --- | --- | --- |
| TP exp-1117-231857-733015 | 120ranksteps;106200 parallel boundaries (29280 reduce_scatter,40800 all_gather,34560 all_to_all,1560 all_reduce);3993 unique reductions;960 pipeline operands;120 MoE snapshots;8 initial states | PASS, complete CPU input qualification |
| Expert exp-1117-231858-967143 | 40320 parallel boundaries;960 pipeline operands;120 MoE snapshots;8 initial states pass. Prior fixed0132 rejects the first FP32 SUM, step0/ordinal0/members[0,1,2,3]/81999360 elements. Original inputs exact, output mismatch | FAIL, fixed arithmetic hypothesis; strict state/timing unqualified |
| Independent release | Both current jobs terminal; saved containers exit0/1 respectively, no restarts; owner79823=0 and30874=1 consumed;1676/1677 source identities, personal creator and local NFS verified | PASS, both readers released |

Exact worker commands are the `command` fields in `target_qwen_tp_operand_submission_20261117ai.json` and `target_qwen_expert_operand_submission_20261117ai.json`. They use the existing `qualify_target_qwen_operands.py`,16threads and1048576-element processing chunks. The complete local reports are intentionally excluded from Git; selected results bind their hashes to canonical publications.

Canonical TP report: `target_qwen_tp_operands_20261117ai/qualification.json`,30,304,137 bytes, SHA256 `30961043689397a8361a4e0160fd7a9215b50628d438028cbb51d9dec0d845f7`. Canonical expert failure report SHA256 `92931061acb532401c4ce239f20964cc2fa90ba6ec79bdb0f9bd3ed2d0e5702e`. Independent CPU publication read matches both plus nativeX business SHA256 `2e729bc7b2e1ac474b688cd174ad18cc5b51f98822f534a44f8ff8e63d384384`.

Selected evidence: `target_qwen_tp_operands_verified_20261118a.json`, `target_qwen_expert_failure_20261118a.json`, `target_qwen_reader_release_20261118a.json`.

## Failed CPU RCA

Collector directory: `/data/ycfeng/tmp/sc26-rca-exp-1117-231858-967143`. Selected evidence: `target_qwen_expert_rca_20261118a.json`.

Exact job/events, incident logs and existing DeepScan queries completed. Original application ValueError at `2026-11-17T15:40:00.520741Z` precedes container exit1 at15:40:03Z. The failure is the deliberate rejection of a non-exact arithmetic result. No evidence identifies a platform-initiated stop. Both all-operation audit queries timed out at15seconds; initiating audit actor/request time remain UNKNOWN. These limits do not change the directly observed application error.

## Fixed-cycle diagnosis on original inputs

Before execution, the hypothesis was recorded: keep channel-local16/SIMPLE/chunk524288/minimum1024 geometry unchanged; test all6 directed cycles anchored0 on each complete original step-zero buffer. Do not choose schedules per call or reuse the old four-GPU probe's expected output for new inputs.

Command: the existing `check_target_qwen_ring_layout.py` now exposes its original-input mode when `--probe-directory` is absent. CPU wrapper `/data/ycfeng/tmp/sc26-qualifications-and-cycles-20261118c.py` calls `native_cycles()` and independently checks the3 declared canonical publication hashes. Submission `/data/ycfeng/tmp/sc26-submit-ring-cycles-20261118c.py`; exact worker command/source identities are in `target_qwen_ring_cycles_submission_20261118c.json`.

Actual: CPU exp-1118-001631-329945,8CPU/32GB/0GPU, Succeeded/container0/restart0. Both original full buffers (81999360 and82000384 FP32 elements) match only cycle `[0,1,2,3]` out of6 each. All3 publications match SHA256. Owner19229 exit0 consumed; independent personal API, local NFS and8 source hashes verified before release. **PASS for this diagnostic.** Later steps and strict state remain unqualified. No NCCL algorithm or protocol selection is inferred from a matching arithmetic result.

Evidence: `target_qwen_ring_cycles_20261118c.json` and `target_qwen_ring_reader_release_20261118c.json`. Fixed candidate declared before the full run in `target_qwen_expert_ring_20261118d.json`; historical0132 failure is preserved.

## Active continuation commands and expectations

Commands run from the source worktree after sourcing the existing personal RJob environment file. Owners remain alive throughout each workload.

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
TASK=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
CLOUD=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112
"$STEPMIND_PYTHON" -u -B tests/integration/megatron_fidelity/submit_target_qwen_fake_work.py \
  --native-submission "$TASK/target_qwen_native_work_submission_20261117x.json" \
  --native-work-report "$TASK/target_qwen_native_work_business_20261117x.json" \
  --qualification-submission "$TASK/target_qwen_tp_operand_submission_20261117ai.json" \
  --qualification-report "$TASK/target_qwen_tp_operands_20261117ai.json" \
  --case tensor_parallel --rank 0 \
  --cloud-directory "$CLOUD/target_qwen_tp_strict_fake_20261118b" \
  --submission-report "$TASK/target_qwen_tp_strict_fake_submission_20261118b.json" \
  --local-report "$TASK/target_qwen_tp_strict_fake_business_20261118b.json" \
  --resource-receipts "$TASK/target_qwen_native_work_submission_20261117x.json" \
  --cpu 8 --memory-gb 128
"$STEPMIND_PYTHON" -u -B tests/integration/megatron_fidelity/submit_target_qwen_operands.py \
  --native-submission "$TASK/target_qwen_native_work_submission_20261117x.json" \
  --native-work-report "$TASK/target_qwen_native_work_business_20261117x.json" \
  --case expert_replicas --ring-schedule "$TASK/target_qwen_expert_ring_20261118d.json" \
  --cloud-directory "$CLOUD/target_qwen_expert_operands_20261118d" \
  --submission-report "$TASK/target_qwen_expert_operand_submission_20261118d.json" \
  --local-report "$TASK/target_qwen_expert_operands_20261118d.json" \
  --threads 16 --chunk-elements 1048576
```

These commands were started in separate owner sessions, rather than serially waiting in one shell. TP exp-1118-001440-780586:1H800/8CPU/128GB, owner53751,1680 frozen identities, Running at00:25HKT. Expected:15 exact strict work/state steps and every MoE operand exact, then canonical/terminal/owner/source release before remaining ranks. Expert exp-1118-002525-198631:16CPU/64GB/0GPU, owner4152. Expected: all15steps of every original input exact under one unchanged0123 cycle per group. Neither continuation has a completed verdict at this checkpoint.

Independent release command completed: the personal submission interpreter ran `/data/ycfeng/tmp/sc26-release-ring-cycles-20261118c.py`;8 hashes and current terminal/creator/mount assertions passed. Earlier two-reader release used `/data/ycfeng/tmp/sc26-release-readers-20261118a.py`.

## Acceptance limits

CPU input checks and original-input arithmetic diagnosis do not establish CUDA strict state, default fusion execution, matched timing or full migration acceptance. Formal coarse total/F/B/optimizer errors must each be<=5%, and every required step<=10%, per required case/rank. Active compute metrics cannot replace those criteria. B matrix, overlap, full-size fake, A resource scope and final consolidation remain unfinished.

## Complete Expert qualification and TP strict-fake results

The exact CPU Expert launcher was `tests/integration/megatron_fidelity/submit_target_qwen_operands.py` with 16 threads, 1,048,576-element chunks and the declared fixed0123 schedule. The report covers both expert-replica groups at every step. Zero-GPU job exp-1118-002525-198631 succeeded with container exit 0 and 1,677 matching source identities. Independent reader `/data/ycfeng/tmp/sc26-submit-expert-canonical-20261118l.py` obtained the 11,716,958-byte canonical file and verified its SHA-256 against the local file. The result and expected coverage are recorded in [the canonical verification](target_qwen_expert_verified_20261118l.json).

| TP rank | GPU RJob | Result |
| --- | --- | --- |
| 0 | exp-1118-001440-780586 | PASS, 15 exact strict-fake steps |
| 1 | exp-1118-003215-611579 | FAIL, zero training steps and missing pipeline consumption |
| 2 | exp-1118-003239-335100 | PASS, 15 exact strict-fake steps |
| 3 | exp-1118-003323-612900 | FAIL, zero training steps and missing pipeline consumption |
| 4 | exp-1118-003329-855912 | FAIL, native send mismatch at the first vocab-parallel MAX |
| 5 | exp-1118-003335-758537 | FAIL, zero training steps and standalone validation NaN |
| 6 | exp-1118-003341-923345 | FAIL, native send mismatch at the first vocab-parallel MAX |
| 7 | exp-1118-003348-954761 | FAIL, zero training steps and standalone validation NaN |

Ranks 0 and 2 each matched 255 per-step fields and six initialization fields. Use [rank0 verification](target_qwen_tp_strict_verified_20261118e.json), the canonical rank diagnosis named above, and [terminal/source verification](target_qwen_readers_release_20261118m.json). The application failures preceded container exit 1. The expired audit queries leave audited timing and actor unknown.

## Cached linear collectives CPU reproduction

Ran `/data/ycfeng/tmp/sc26-submit-qwen-layer-alias-red-20261118o.py` through the same zero-GPU Python RJob runtime. The pinned target's cached linear aliases executed correct two-rank Gloo gather and reduce-scatter operations. On two ranks and two steps, the recorder observed 28 boundaries where 36 were expected. The expected regression assertion, exact command, and canonical log appear in [the selected result](target_qwen_layer_alias_red_20261118o.json). The matched CUDA evidence remains limited to the initial batch, initialization and recorded MoE work before the local vocab-parallel MAX refusal.

## Fake Qwen dataset and training-only scope

The local runtime imported the pinned entry but denied the worker IPC socket. Ran `/data/ycfeng/tmp/sc26-submit-qwen-fake-batches-20261118n.py` on the existing target runtime via personal Python RJob exp-1118-193759-047786, 2 CPU, 8 GB and zero GPUs. Its worker command was `/data/ycfeng/envs/megatron-core020-cu130/bin/python -u /data/ycfeng/tmp/sc26-qwen-fake-batches-20261118n.py`, with the exact native arguments, actual Torch FakeProcessGroup, and CPU fixtures only for the flag tensor and batch CUDA allocations. The launcher exited 0.

- Expected reproduction: TP rank1 returns no training iterator. Observed `do_train=False`, `do_valid=True`, `do_test=False` under the prior arguments and zero batches.
- Expected correction: all required ranks get the native training batch sequence, with the strict run limited to recorded training steps. Observed `True, False, False` for loader flags in all 16 case/rank pairs, no change in logical TP/DP ranks, and 1,920 exact native batch records across both configurations. The published audits were independently checked by hash before their comparison.
- PASS for data entry. Training loss NaN detection remains enabled in the strict run. Dataset checks use CPU and establish inputs, while GPU optimizer and state comparison remain separate.

Detailed result in [the batch report](target_qwen_fake_batches_20261118n.json), published as `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_fake_batches_20261118n/batch_checks.json`.

## Cached TP output layer correction

Zero-GPU RJob exp-1118-194436-832666 ran `/data/ycfeng/tmp/sc26-submit-qwen-tp-alias-green-20261118q.py` with the same runtime,2 CPU and8 GB. The worker probe used `/data/ycfeng/tmp/sc26-qwen-tp-alias-green-20261118q-src/probe_target_qwen_parallel_replay.py` with the exact command in [the result](target_qwen_tp_alias_green_20261118q.json). The source copy kept active Expert source readers frozen. Predicted and observed 40 total Gloo2 boundaries across two ranks and two steps, including 12 actual sequence-parallel linear forward/backward communications. All reconstructed from original sends. The actual forward, input gradient and weight gradient matched the explicit two-rank reference; async work handles and original patched functions were restored. The owner exited 0. The canonical report records tested absolute paths and source hashes.

The native worker dry-run in `/data/ycfeng/tmp/sc26-qwen-tp-native-select-20261118r-src/run_target_qwen_native_work.py` used the immutable `target_qwen_configs_cpu_1115gk.json` configuration and warmup 5. The default generated both cases. `--case tensor_parallel` generated exactly the same TP command as the two-case configuration, with eight ranks,15 iterations and eight microbatches per step. After source release, the native SDK dry-run verified one worker with 8 H800, 64 CPU and 256000 MiB and admission checks passed. The measured window is unchanged.

The existing `submit_target_qwen_native_work.py` submitted only `--case tensor_parallel` as exp-1118-195813-256423. The local submission receipt `target_qwen_tp_native_work_submission_20261118r.json` retains the exact expanded worker command and 1,669 source hashes from bfebfda. The live personal API confirmed 8 H800s, the local NFS source mount, image, creator and Starting phase. The owner log is `/data/ycfeng/tmp/sc26-qwen-tp-native-owner-20261118r.log`, session 27940. Expected result is 120 complete rank-steps with original sequence-parallel linear sends and receives, followed by exact CPU qualification. Native completion is pending.

## Complete Expert H800 strict fake

Ran `/data/ycfeng/tmp/sc26-launch-expert-strict-20261118p.py` in the personal Python RJob environment. It calls the existing `submit_target_qwen_fake_work.py` for eight isolated logical ranks, each on one H800/8 CPU/128 GB. Inputs are original native X and the CPU-qualified Expert D. All eight parent and rank business results passed with exact initial and per-step state. All owners exited 0. Independent CPU reader exp-1118-195545-951004 via `/data/ycfeng/tmp/sc26-submit-expert-strict-canonical-20261118s.py` checked cloud/local identities, rank reports and their original scope. Required/observed coverage was 120/120 rank-steps, 40,320/40,320 parallel replays, 960/960 pipeline receives, and 120/120 MoE operand snapshots. See [canonical verification](target_qwen_expert_strict_verified_20261118s.json) and [source release](target_qwen_expert_reader_release_20261118t.json). The run omits standalone validation and retains native training NaN detection. Timing was outside this strict diagnostic.

## Incremental migration skill verification

Ran `python3 /data/ycfeng/codex-home/skills/.system/skill-creator/scripts/quick_validate.py skills/megatron-capture-migration` from the active worktree. Expected valid skill frontmatter and layout. Observed `Skill is valid!`. A Python local Markdown link check confirmed that the skill and updated finding references resolve. `git diff --check` passed. The new findings cite the observed CPU and Expert GPU evidence. TP all-rank GPU and formal timing remain pending.

## Complete TP native recapture

PASS for native execution and communication capture in exp-1118-195813-256423. The one target TP case completed all 120 rank-steps on eight H800s, with 15 successful finite updates per rank. The expanded worker command exactly matches the previous TP capture with the new artifact directory. Rank 0–3 each recorded 881 communication boundaries per step. Rank 4–7 each recorded 913, up from 889. This matches three additional linear collectives for each of the eight microbatches and adds 1,440 boundaries, for 107,640 total. Intermediate CPU readers exp-1118-201450-487399 and exp-1118-202206-649408 observed those counts in the actual cloud manifests.

Owner 27940 exited 0. The personal Python runtime ran `/data/ycfeng/tmp/sc26-release-tp-native-20261118r.py 0`, which checked live creator, terminal state, saved container exit 0 and restart 0, exact image and source mount, eight worker-reported H800s and all 1,669 frozen hashes. The comparison also checks that reduction, pipeline and MoE counts match the previous window. See [release evidence](target_qwen_tp_native_release_20261118r.json).

The TP operand successor dry-run serialized 16 CPU, 64000 MiB and zero GPUs. Actual command from the worktree, with the personal submission interpreter selected by the existing RJob environment:

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
TASK=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
CLOUD=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112
"$STEPMIND_PYTHON" -u -B tests/integration/megatron_fidelity/submit_target_qwen_operands.py \
  --native-submission "$TASK/target_qwen_tp_native_work_submission_20261118r.json" \
  --native-work-report "$TASK/target_qwen_tp_native_work_business_20261118r.json" \
  --case tensor_parallel --cloud-directory "$CLOUD/target_qwen_tp_operands_20261118v" \
  --submission-report "$TASK/target_qwen_tp_operand_submission_20261118v.json" \
  --local-report "$TASK/target_qwen_tp_operands_20261118v.json" --threads 16 --chunk-elements 1048576
```

Job exp-1118-202320-936749 was Running under owner 54492. Expected exact reconstruction of 107,640 collective outputs, plus the original initialization, pipeline, MoE and reduction checks. The CPU worker reads the canonical cloud native business and records its hash for comparison with the local report. CPU result, TP GPU strict state and timing acceptance remain pending.
