# Ticket11 B.4 offline simulator smoke — 2026-12-07

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Verified the owned simulator CODE milestone, D1 three-CMD capture shape, exact retained full-size replays and reachable source closure; kept Ticket11 incomplete. |

## Result and scope

**Shared simulator CODE milestone: VERIFIED on CPU.** The final affected suite passed **123 tests in 7.34s**. This is the owned simulator/worker source candidate for integration into Ticket09/10's shared source checkpoint. It is not the integrated source freeze, formal measurement acceptance or whole Ticket11 completion.

**Ticket11: incomplete.** Actual simulator calls were made on both retained full-size profiles, in both the original and later rerun generations. All four calls failed; none established complete logical-rank consumption or no pending work. Two current-schema stage representatives and two worker representatives pass through the actual CPU simulator. They do not replace full-size capture evidence.

Every B.4 result in this report has `scope=single_gpu_fake_capture_stage_replicated_offline_sim_smoke` and `formal_timing_fidelity=false`. No pilot or historical capture is promoted to formal evidence. There is no native timing reference for these smoke projections, so full-size predicted/native absolute and relative timing errors are **not available**, rather than zero. If a later comparison has actual=0, relative error must be undefined.

## Assignment, implementation and ownership

The assignment is Ticket11 B.4 and review B1 in the shared worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`, HEAD `5b9b3bbe75e6ec7b33e2db3c9f27435168ba080c`. Requirements, the authoritative plan, progress, Ticket11 and `review_2026-12-07_vertical_tickets.md` were read. The three entry/worker files already contained uncommitted work; it was inspected, retained and refined. Only those three files, two focused B.4 test files and this report were edited by this slice. Shared task records, `context_readiness.py`, simulator engine and D1 capture code were not edited. No Git staging/reset, commit, push, other agent or advisor CLI was used.

| Owned path | Behavior and purpose |
| --- | --- |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | Select the complete first step through its post-DP-finalize update; keep resets and command UIDs; remap all admitted microbatches and backward bucket identities; retain independent optimizer counter IDs. Replay the two logical replicas with the existing no-pipelining strategy, select overlap from trace evidence, and check actual scheduled optimizer UID multiplicities and pending work. Bind reachable imported simulator sources. |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py` | Pass `expected["microbatches"]` into actual simulation; require overlap-on for the admitted overlap capture; require current single-chunk coarse counts, including three optimizer CMDs, while logical `optimizer_count` stays one. Keep fake gradient norms observational and apply exact B.4 scope to business results. |
| `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py` | Reuse `rank_sources()` for path-loaded capture dependencies, including `cp_primitives.py`, plus reachable simulator sources and existing pinned inputs; carry the exact B.4 scope and false timing claim. No submission was performed. |
| `tests/unit_tests/profiler/test_target_full_profile_offline_smoke.py` | Actual-engine stage0/last-stage, current and historical optimizer shapes, bucket identities, incomplete selection, worker orchestration, source closure and observed engine/capture incompatibilities. |
| `tests/unit_tests/profiler/test_target_full_profile_fake.py` | Update the existing B.4 validator fixture to current coarse counts; reject a missing optimizer reset in either trace or report. |

The two-replica stage projection keeps coarse captured parent durations and removes original-topology parent collective sub-operations. Otherwise an original MP scalar group such as `[0,896]` would incorrectly enter a two-rank projection. Original TP/EP/MP, pipeline traffic and full-size DP topology are outside this smoke. Bucket communication is projected to logical ranks `[0,1]`. No actual source file is rewritten.

The added `strategy` argument uses an existing engine strategy and preserves the original `1F1B-none_interleaved` defaults on both `simulate()` and `_run_scheduler()`; the latter also has direct existing callers. There are no new CLI flags, fallback engine, engine monkeypatch, synthetic replacement bucket or timing scale factor. Optimizer completion now compares the scheduled UID multiset with consumed compute UIDs, which supports one historical update CMD and the current reset/reset/update CMDs without dropping work.

## Current capture shape and positive CPU evidence

D1's current single-model-chunk capture emits buffer reset, optimizer `zero_grad`, and update as three distinct `optimizer_step` compute CMDs; only the update increments logical `optimizer_count`. The representative traces use the current `wait_flush_only` schema, actual bucket timing metadata, no bucket parent `batch_id`/`cmd_uid`, four nonzero microbatch IDs `100..103`, a separate DP finalize counter `25`, and optimizer counter IDs `0,1,2`. Backward trigger UID is preserved and its batch remaps `103 -> 3`; the wait UID is preserved. Both stage0 and last-stage go through `simulate_replicated_stage_smoke -> simulate -> SimulatorEngine`, with no mocked engine.

| Actual-engine fixture | Microbatches per logical rank | Optimizer CMDs per logical rank | Logical ranks | Completion / no pending | Result |
| --- | --- | --- | --- | --- | --- |
| Stage0, current reset/reset/update | 4 | 3 | `[0,1]` | true / true | PASS |
| Last-stage, current reset/reset/update | 4, plus 4 loss records | 3 | `[0,1]` | true / true | PASS |
| Stage0, historical single update shape | 4 | 1 | `[0,1]` | true / true | PASS |
| Last-stage, historical single update shape | 4, plus 4 loss records | 1 | `[0,1]` | true / true | PASS |

For each current optimizer CMD, captured fixture durations `[0.2,0.3,0.5] ms` equal simulated durations; absolute errors are `[0,0,0] ms`, relative errors `[0%,0%,0%]`. These are fixture-preservation checks, not measured GPU accuracy.

Worker orchestration tests mock only GPU runtime/capture execution and the local-output seam. They then execute real worker validation and the actual CPU simulator with synthetic admitted configurations. `gpt175b` stage0 passes 48 microbatches and **148 coarse records** (`3*48+1+3`); `qwen3_a30b` last-stage passes 32 and **132 coarse records** (`4*32+1+3`). The current full-profile formula gives stage0/last-stage counts of GPT **148/196**, Qwen **100/132**. Each retains three optimizer CMDs, one logical update, overlap-on, complete logical ranks `[0,1]`, and no pending work. These tests use reduced synthetic topology, not a fresh full-size GPU capture.

## Exact test command and observed results

Working directory is the shared worktree above. Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python **3.12.13**. CPU checks set `CUDA_VISIBLE_DEVICES=''`, `SIMULATOR_HARDWARE_TYPE=H800_SXM` and `PYTHONDONTWRITEBYTECODE=1`; hardware detection therefore does not require a GPU probe.

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -m pytest -q  tests/unit_tests/profiler/test_target_full_profile_offline_smoke.py  tests/unit_tests/profiler/test_target_full_profile_fake.py  tests/unit_tests/profiler/test_target_overlap_simulation.py  tests/unit_tests/profiler/test_target_dense_q6_launcher.py  tests/unit_tests/profiler/test_core020_capture_identity.py  --basetemp=/data/ycfeng/tmp/ticket11-offline-20261207/final-code  > /data/ycfeng/tmp/ticket11-offline-20261207/final-code.log 2>&1
```

Expected: every selected regression passes, including actual simulator consumption and negative cases rejecting invalid/incompatible evidence. Actual: **123 passed in 7.34s**, exit 0, no failures/errors/skips. The collection was independently recorded with the same file list and `--collect-only -q`: **123 tests collected in 1.80s**.

| Test file | Final passed nodes |
| --- | ---: |
| `test_target_full_profile_offline_smoke.py` | 15 |
| `test_target_full_profile_fake.py` | 24 |
| `test_target_overlap_simulation.py` | 53 |
| `test_target_dense_q6_launcher.py` | 24 |
| `test_core020_capture_identity.py` | 7 |

Relevant earlier iterations remain in scratch: pre-D1-shape combined baseline **108 passed in 5.42s** (`code-milestone.log`); D1 red **12 failed, 2 passed in 0.72s** (`d1-red-v2.log`); after selector change, **9 failed, 5 passed in 0.59s** exposed optimizer IDs incorrectly entering the microbatch mapping (`d1-green.log`); preserving the optimizer counter separately fixed that cause. Subsequent combinations passed **119 in 6.97s**, **119 in 7.67s**, and **120 in 7.76s** before the final current-schema/shared-test run above. An initial unqualified `python` executable was unavailable; no edit ran in that invocation, and all actual edits/checks then used the pinned interpreter. The final evidence supersedes earlier counts. A commentary message initially misreported the final count/time and was explicitly corrected to the actual log above.

## Retained full-size inputs, exact origins and actual replay

First, the locally retained original GPT recompute and Qwen pilot captures were tested. Then task receipts and the 2026-11-21 rerun report identified later captures with emitted bucket events. Under the user's explicit bounded read-only SSH authorization, exactly six files were downloaded from the two receipt directories. No remote simulation, platform query/submission, GPU operation, cloud write or deletion was performed.

| Generation/case | Original output directory under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/` | Receipt source commit | Local input directory |
| --- | --- | --- | --- |
| Original GPT | `b4_full_profile_fake_20261121/recompute_gpt175b_rank0` | `a5e101c2ea32c6ecaf75c27911f92ddbd8cf9aef` | `/data/ycfeng/tmp/b4-recompute-20261121` |
| Original Qwen | `b4_full_profile_fake_20261121/pilot_qwen3_a30b_rank0` | `a5e101c2ea32c6ecaf75c27911f92ddbd8cf9aef` | `/data/ycfeng/tmp/b4-recompute-20261121` |
| Rerun GPT | `b4_full_profile_fake_20261121/rerun_gpt175b_rank0` | `7358300783ed27233652a1aead898658eaa2e860` | `/data/ycfeng/tmp/ticket11-offline-20261207/retained-reruns` |
| Rerun Qwen | `b4_full_profile_fake_20261121/rerun_qwen3_a30b_rank0` | `7358300783ed27233652a1aead898658eaa2e860` | `/data/ycfeng/tmp/ticket11-offline-20261207/retained-reruns` |

Receipt files are `target_full_profile_fake_submission_20261121b4recompute_gpt_rank0.json`, `target_full_profile_fake_submission_20261121b4pilot_qwen_rank0.json`, and `target_full_profile_fake_submission_20261121b4rerun_{gpt,qwen}_rank0.json` in this task directory. All traces are representative source **rank0/stage0**; no retained full-size last-stage trace was obtained. Last-stage positive evidence above is a CPU schema fixture.

Remote inspection used `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng` and only `stat -c "%n %s"` plus `sha256sum` of `{rank0.txt,rank0.json,business.json}` within `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261121/{rerun_gpt175b_rank0,rerun_qwen3_a30b_rank0}`. Each file was copied with `ssh ... 'cat -- <exact-file>'` into a local exclusive-create file, then its SHA-256 was checked against the remote inspection. The six matches are recorded in `rerun-remote-identity.log`; all bytes remained unchanged after replay. The storage/SSH rules in `/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md` were consulted.

The final actual replay command is:

```sh
CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python  /data/ycfeng/tmp/ticket11-offline-20261207/replay_final_candidate.py  > /data/ycfeng/tmp/ticket11-offline-20261207/verified_actual_captures.log 2>&1
```

The script calls `simulate_replicated_stage_smoke(trace, output, source_rank=0, microbatches=48|32)` separately for all four inputs, with outputs `verified-{original,rerun}-{gpt175b,qwen3_a30b}` under the same scratch directory. It records original hashes/source identities, actual exceptions, and prepared input hashes in `candidate_actual_captures.json`. Caught simulator failures do not become PASS merely because the evidence script exits 0.

| Generation | Case | F/B microbatches | Bucket overlays / trigger | Original business | Actual simulator result |
| --- | --- | ---: | --- | --- | --- |
| Original | GPT-175B | 48/48 | 0 | FAIL, execution_completed=false | FAIL: `Incomplete simulated step for rank 0: Counter()` |
| Original | Qwen3-A30B | 32/32 | 0 | FAIL, execution_completed=false | FAIL: `Incomplete simulated step for rank 0: Counter()` |
| Rerun | GPT-175B | 48/48 | 38 / `dp_allreduce` | PASS, execution_completed=true | FAIL: unconsumed DDP overlay; trigger `cmd-9aa44c55aeef` |
| Rerun | Qwen3-A30B | 32/32 | 4 / `dp_allreduce` | PASS, execution_completed=true | FAIL: unconsumed DDP overlay; trigger `cmd-70374f8b13be` |

Both original rank reports themselves record completed F/B and one successful logical update. Their original business failures were `Full-profile optimizer gradient norm is not finite`; these results were not relabeled. The later rerun business results remain historical functional PASS. Their current offline simulation failures are new, separate observations. All four historical traces contain one optimizer CMD, not the current three-CMD shape.

Observed compatibility causes and limits:

1. In `megatron-sim-engine/src/core/simu_engine.py`, ordinary `no-pipelining` replay without trace-driven overlay reaches an unimplemented `pass` branch; the original captures therefore consume no compute commands. Negative actual-engine tests retain this failure.
2. The later rerun wait parents have `mg_state=finalize`, `op_semantics=None` and `finalize_base_duration_ms=None`; their buckets launch inside those wait parents. The current engine cannot associate these parents with its supported DDP wait semantics, so overlay records remain unconsumed. GPT wait duration is 8.78 ms, Qwen 3.53 ms; these are historical captured durations, not successful current predictions.
3. A separate current-schema negative test with `wait_flush_only` demonstrates the next engine limit: `no-pipelining replay does not support self-launched DDP overlay`. Thus adding a historical label would neither establish source compatibility nor complete this path. No historical metadata was patched to bypass either failure.

The authoritative next steps are: an engine owner must implement/verify required no-pipeline semantics; the lead must obtain or approve genuinely compatible source-bound full-size captures, with a fresh capture required for current-source acceptance after relevant capture changes; then both profiles must complete actual logical-rank replay with no pending work. GPU capture and engine edits are outside this assignment. No formal09/10 numerical gate is inferred from this smoke.

### Immutable input SHA-256

| Generation | Case | File | Bytes | SHA-256 |
| --- | --- | --- | ---: | --- |
| original | gpt175b | `gpt175b_rank0.txt` | 1130638 | `a1930e87944b28d87ecaabb10114a339a3df66a2b9d87bd4d53ab4ea0b53c0a8` |
| original | gpt175b | `gpt175b_rank0.json` | 2238370 | `0b2beeeaf10249015d3d9fce60794effa49ef70bb4cc9145e2df7eeb0de8c09e` |
| original | gpt175b | `gpt175b_business.json` | 4670 | `3b5e4e539845e2e492d0b2a15f7ed6a816f69893d8f045367c063c50f99c728b` |
| original | qwen3_a30b | `qwen3_a30b_rank0.txt` | 958774 | `b23ba4dc09b5e870e8aa5263242cd3ed3826a71367b680721b317323fa7e40ea` |
| original | qwen3_a30b | `qwen3_a30b_rank0.json` | 1911819 | `45171c881dfc6feb2439883bf89b442544169cd8d53fe598ba7f5930bb7df5a6` |
| original | qwen3_a30b | `qwen3_a30b_business.json` | 4671 | `5b1a614ddaa9def93a7718a6c849d15184fbf9a710be3dcbbf9f5c381b6d463a` |
| rerun | gpt175b | `gpt175b_rank0.txt` | 1167858 | `6840b7dd5b9ce3f756de5dfe5f758c0557a1a4f46e18a64e9ff5975bef743fd3` |
| rerun | gpt175b | `gpt175b_rank0.json` | 2297319 | `34a065941c89036f908e2cca8fe086f305f2b0e6ff08a3cec6c35f29ef58ca8a` |
| rerun | gpt175b | `gpt175b_business.json` | 2314549 | `5c28f1dc8d2c4468921c07cd966404f16e693b179c0676fe9003d3f7980bf835` |
| rerun | qwen3_a30b | `qwen3_a30b_rank0.txt` | 965815 | `603f5802d5caf98c39239627d70b1de72f839500e31a8b27066ad648a0488c63` |
| rerun | qwen3_a30b | `qwen3_a30b_rank0.json` | 1924153 | `d0d04dad4d75917e06a625f4014ef28cb49317dc24befd55d0ebfda865b7769a` |
| rerun | qwen3_a30b | `qwen3_a30b_business.json` | 1937257 | `f3826b96146f12f0f9f5ff8bb144370a1a8354a9d008af72e54cb5be99294e7f` |

### Capture source identity versus current simulator candidate

The original capture source paths remain under `.worktrees/trace-fidelity-b4-full-profile`; rerun capture paths remain under `.worktrees/trace-fidelity-target-reductions`. Those exact original paths and hashes are retained in each immutable rank report and in `candidate_actual_captures.json`. Only the comparison column maps repository-relative paths to the current worktree. Each generation differs from the current checkout in the following four capture sources. All three pinned target files (`pretrain_gpt.py`, `megatron/training/training.py`, `megatron/core/pipeline_parallel/schedules.py`) still match. Historical manifests do not bind the currently imported `cp_primitives.py`; that missing historical evidence cannot be recreated by assigning today's hash.

| Generation | Repository source | Historical capture SHA-256 | Current SHA-256 | Match |
| --- | --- | --- | --- | --- |
| original | `tests/integration/megatron_fidelity/capture_target_native.py` | `af6b75d3b43da9a67e3391e87727f5ad4fe0d89b7ae7ff3cf8fd47f51c3ac843` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` | false |
| original | `megatron/profiler/cmd.py` | `24724f6b4930acc3582eb1706377035d33ebdb63b74cefc7bb79ecd0f275e2ba` | `9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb` | false |
| original | `megatron/profiler/core020_capture.py` | `6e3cfb2b91b9f981acb60899fcc4d93b99c81d572f0655aa93641c8463364e71` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` | false |
| original | `megatron/profiler/core020_process_groups.py` | `503f3d24ec5e13a41b4e1fc766f144aeee6fa4ca5dd799351af8dc149c65abaa` | `7ac1ed7a99083003d106a0668e80920d9450b360d209382645f6ff1499d17a3b` | false |
| rerun | `tests/integration/megatron_fidelity/capture_target_native.py` | `d65ddac8c8db87607ad0ef656a9a3ffe3fba2774862c9b102390f65e59cc9775` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` | false |
| rerun | `megatron/profiler/cmd.py` | `24724f6b4930acc3582eb1706377035d33ebdb63b74cefc7bb79ecd0f275e2ba` | `9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb` | false |
| rerun | `megatron/profiler/core020_capture.py` | `217dfdab81d9a4bc01d00fd6f0aa40bd88ff7952058d6c4435693c6ff3e2fa0e` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` | false |
| rerun | `megatron/profiler/core020_process_groups.py` | `503f3d24ec5e13a41b4e1fc766f144aeee6fa4ca5dd799351af8dc149c65abaa` | `7ac1ed7a99083003d106a0668e80920d9450b360d209382645f6ff1499d17a3b` | false |

### Prepared full-size replay input SHA-256

These are projected inputs to unsuccessful actual simulator calls, not completed simulations.

| Generation | Case | Prepared input | SHA-256 |
| --- | --- | --- | --- |
| original | gpt175b | `verified-original-gpt175b/schedule/stage0_scheduling_plan.txt` | `8ab594f59329ab18e78745a2bda5029bc3c42cf65c9c3657c8dd24643f388523` |
| original | gpt175b | `verified-original-gpt175b/traces/rank0.txt` | `2bc7e92e0daa4fb016e3d45fbb7042542b4e318ee46cc13bf44cbf6a596392b2` |
| original | gpt175b | `verified-original-gpt175b/traces/rank1.txt` | `8c4df03253a9e1a11f67d544b20234d24c5ada26016656ab286bc6373fc14820` |
| original | qwen3_a30b | `verified-original-qwen3_a30b/schedule/stage0_scheduling_plan.txt` | `051ac4aec6ba49fe4befcae31a3af2d4faf08af24903a1dd54d72082e02c3952` |
| original | qwen3_a30b | `verified-original-qwen3_a30b/traces/rank0.txt` | `e8e6536ef57d5a4c78dcfe5b2ebc8079861c62b28e2ce72dba609afd528f5924` |
| original | qwen3_a30b | `verified-original-qwen3_a30b/traces/rank1.txt` | `67d0b01395e40d00640c62eed05ff3f126f29cdfecb04c0e275f1f6769b4ca28` |
| rerun | gpt175b | `verified-rerun-gpt175b/schedule/stage0_scheduling_plan.txt` | `9bb64a251e77f55c5f17591a33f184f64e2333a1e55e7ceb76485fae1b3e6eb2` |
| rerun | gpt175b | `verified-rerun-gpt175b/traces/rank0.txt` | `43a3a67b6c7aebf3aa287514131d68119649d8a2d85b1bf39f602d6756f3ba15` |
| rerun | gpt175b | `verified-rerun-gpt175b/traces/rank1.txt` | `38e3ea23b61532f3f43932549815abbbc27da9781a563f365a8c592b97eef37b` |
| rerun | qwen3_a30b | `verified-rerun-qwen3_a30b/schedule/stage0_scheduling_plan.txt` | `4916df4fe11c54f20c505b47b3ffe6944949dbc1d8ffc9400b809854fe3c0c62` |
| rerun | qwen3_a30b | `verified-rerun-qwen3_a30b/traces/rank0.txt` | `686f895dc5a83fcdeba10ff291ff39e4cd2809ef0440f651e103325c737e105a` |
| rerun | qwen3_a30b | `verified-rerun-qwen3_a30b/traces/rank1.txt` | `a9356427a9e4d745414fd0154e35e3456e3b43770548edf651f38b7fe70e0cc7` |

## Verified source candidate and manifest closure

`simulator_source_hashes()` binds modules actually imported from the local simulator source tree, including backend registry imports reached even by the analytical backend and lazy `sim_parallel_state`. The capture side reuses `capture_target_native.rank_sources()` to include path-loaded `cp_primitives.py`. The submission manifest retains existing target/configuration/qualification identities. No directory-wide profiler/simulator freeze was introduced. `context_readiness.py`, unused `simu_engine1.py` and approval-table membership are excluded.

A fresh process observed **29 simulator/source pins** and **48 submission pins**; both manifests were identical before and after all four actual simulator calls. A later file-hash comparison found zero changed pins. `candidate_sources.json` retains full absolute paths and hashes. The owned candidate SHA-256 values are:

| Owned source | SHA-256 |
| --- | --- |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | `83fbe19b414c6c4cbc322cf963d35825e16f1eab974ab2aa145803bfc7f6fcee` |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py` | `351022423b696801625e60dd172efa6a7166514ee6b6009d8f53433d37cd8c0a` |
| `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py` | `556a0978eb5510b724675915809f0fc3b212bbb2b76619ab8d08af0e5ed2f660` |
| `tests/unit_tests/profiler/test_target_full_profile_offline_smoke.py` | `03cf7dd81c79e0f3c3733afe09a4a4efd19ffc1aa61437fac2ce504f8556cfd1` |
| `tests/unit_tests/profiler/test_target_full_profile_fake.py` | `ce62ac29738c1f285945b9f8609d67159734b693b631f95873b1dada71feadc9` |

The full submission closure below is retained inline to keep the milestone source identity durable. The simulator column identifies the 29 simulator/source pins within the 48 total pins. Paths are relative to the shared worktree except the pinned external target source.

| Source/input | SHA-256 | Simulator pin |
| --- | --- | --- |
| `megatron-sim-engine/src/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | yes |
| `megatron-sim-engine/src/core/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | yes |
| `megatron-sim-engine/src/core/cc_backend/__init__.py` | `f0139443cca1a2312806e2ad682354ebc40c58f7d7330c760dad77139b9c880d` | yes |
| `megatron-sim-engine/src/core/cc_backend/analytical_backend.py` | `b993f04db097e506c9c1f52ab6a2352d0dc2526066b09b92b18ab15307489e81` | yes |
| `megatron-sim-engine/src/core/cc_backend/base.py` | `f30ca97590f4bef30a35e0733005bbd0459929284ad24cc1f9165236842920f6` | yes |
| `megatron-sim-engine/src/core/cc_backend/cc_estimator_backend.py` | `55d5f22d6f67434f40f7789787270c2d8ac5b929542c84d88fa361b970333a3c` | yes |
| `megatron-sim-engine/src/core/cc_backend/collective_sim_backend.py` | `72b4a08cfd00ff16d5a479e3f8464a8a083e4a1a03d99632249e070dac9289de` | yes |
| `megatron-sim-engine/src/core/cc_backend/op_mapping.py` | `b99b3996a6c7d89ab754dff8ed85b738229cce92380240af8c464fdbc311eef7` | yes |
| `megatron-sim-engine/src/core/cc_backend/profiling_backend.py` | `f0992bdcf1df30a18ffff96255bd106334b2fe830d9da91c544ff03cda087d87` | yes |
| `megatron-sim-engine/src/core/cc_backend/registry.py` | `a863cdaff9e903c1c98ac318a2499ff723588ffe28b88b4f60759b3638f4f3cf` | yes |
| `megatron-sim-engine/src/core/cc_backend/types.py` | `1d900e5189d7173a9ce3e207f2064ab52efa23dcf3d8917e1e2e51c33a265cb2` | yes |
| `megatron-sim-engine/src/core/comm_sim/__init__.py` | `9c0be7e0f51ac806daa59e85a02fec97d84f8a15509e714d4e3712cedd67725b` | yes |
| `megatron-sim-engine/src/core/comm_sim/nccl_comm.py` | `3e6574da44780be48f3915fd50f791b00c419ee0669cca8b0356ce4da2f04b36` | yes |
| `megatron-sim-engine/src/core/context_attention.py` | `11e5f39d29496a4a5c7d5e6a2f9dd3a5a8919deb7d21b8cd741fdf8cb6bc889d` | yes |
| `megatron-sim-engine/src/core/context_trace.py` | `09bde5e5eac9611836a14744aa1124f7c4d2baa305c4c893f8825e48e242ad31` | yes |
| `megatron-sim-engine/src/core/megatron_trace.py` | `4ac75c439d36ca944921fb3d0191db206737d47aa4a1c3388173cc2ccc80f48b` | yes |
| `megatron-sim-engine/src/core/simu_engine.py` | `d1ec151a7cbcdd9772a0d63f172244916f7af16c751f1e11ef7d0d0b0363b151` | yes |
| `megatron-sim-engine/src/core/simulator_config.py` | `324791a5a672c3abb2ce1a2ce4bf472fc4726591d51d816694de071ed6d1a4db` | yes |
| `megatron-sim-engine/src/core/static_graphs/__init__.py` | `a40a0104b26611eb7f8c19c92ba2412817e0338678c94f52f8d872e73e22de70` | yes |
| `megatron-sim-engine/src/core/static_graphs/parallel_group_manager.py` | `e70f6e19d4d9ee8be64081ca62a1febe71010ea9485c67bf2f8fd677c42cf9e3` | yes |
| `megatron-sim-engine/src/core/static_graphs/rank_manager.py` | `6d22fadf84010ad5f4cff1534813a8ea8f27d2199ebfc70a23a06a200212faac` | yes |
| `megatron-sim-engine/src/core/static_graphs/sim_parallel_state.py` | `9117aff1df3ba4baf7d732aaabe6bbacdc28e7b5b5d888e100a18352a405438b` | yes |
| `megatron-sim-engine/src/extensions/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | yes |
| `megatron-sim-engine/src/extensions/cc_estimator_integration.py` | `b5c23bdf4e7fda6d1a1b9f54fb543e62c3d00e77ed127f5c7f8823ec6da248e2` | yes |
| `megatron-sim-engine/src/extensions/slowdown_predictor.py` | `1c29f595e869a77a4223e187a1054443b60fafc5b9db910fcff4786dd88b9dd6` | yes |
| `megatron-sim-engine/src/utils/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | yes |
| `megatron-sim-engine/src/utils/message_size_calculator.py` | `90561be750926ff1ca8b9e2f22cb372ab6a5ff5c5261cdbef96e28529851bb88` | yes |
| `megatron/profiler/cmd.py` | `9da17c246538f2dffc8e969863c2f1fd9dd62e2a7aa806fdaf3b21729eeff0eb` |  |
| `megatron/profiler/core020_capture.py` | `33de01ef2cb0a939c3806f1031399ccb80d13ad2ff6eaba856e83e6cb9f264eb` |  |
| `megatron/profiler/core020_process_groups.py` | `7ac1ed7a99083003d106a0668e80920d9450b360d209382645f6ff1499d17a3b` |  |
| `megatron/profiler/cp_primitives.py` | `68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b` |  |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/full_model_target_configuration_20261121recompute.json` | `907d4e20d3f541ac8319261b9fe4c2028a4200d39748f017a90990dc01f7f4d4` |  |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_full_profile_cpu_qualification_20261121recompute.json` | `dcdcbb18ac60ac7c2680b14980c9aa732b9393e546684d31f200d273faf9e332` |  |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tp_native_work_submission_20261118r.json` | `f11e62386408e0d1d673fceacb59ae51f1ba0fb2431a79868b22842a08416599` |  |
| `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_source.json` | `46270ffa7a28baee3166f699b797796fd9d798dbc849a1a731e2f152b49cad1c` |  |
| `tests/integration/megatron_fidelity/capture_target_native.py` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` |  |
| `tests/integration/megatron_fidelity/run_target_full_profile_fake.py` | `351022423b696801625e60dd172efa6a7166514ee6b6009d8f53433d37cd8c0a` |  |
| `tests/integration/megatron_fidelity/simulate_trace_step.py` | `83fbe19b414c6c4cbc322cf963d35825e16f1eab974ab2aa145803bfc7f6fcee` | yes |
| `tests/integration/megatron_fidelity/submit_target_full_profile_fake.py` | `556a0978eb5510b724675915809f0fc3b212bbb2b76619ab8d08af0e5ed2f660` |  |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | `60ed5723d34960d770790148da07a93094e19033b220948e72bba94dbb8917f9` | yes |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/num_microbatches_calculator.py` | `a540540481321f233a23355bd5857854e3bfc86d36e69f611d1c7b66dd8d494f` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/parallel_state.py` | `600bb554fa23affb2a08025a406f4379418fd83683ad407963bfca49f86c9b1d` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py` | `4d1c5904df165b8917029602466ebb0f5409db591b912e6969f4561ecc385171` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/argument_utils.py` | `977593174e884b7ab344335c32d12f8a233290cccbca779fbfde9a205856f79c` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/arguments.py` | `6e17772e4c97caf2ad3ede1bbd7c14cbfc5d8f7b5c2e08d4204bdce7172ed486` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/global_vars.py` | `360fdd82650b8d0b23fa12812e67e72c5a052860bb60563bae5c965cd87a2e1c` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/training.py` | `8b00df47652bb8989b8f176d71c4c51fb63773f788f216c9d1c7a17fc6744de9` |  |
| `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py` | `ead299ef4e42cd444a931fe61d5778b274acae572d9fca3025de5549dd2c02f5` |  |

## Selected positive replay artifacts

All paths below are under `/data/ycfeng/tmp/ticket11-offline-20261207/final-code/`. Each simulation JSON records complete per-rank timelines, input/source hashes, `overlap_mode=on`, exact B.4 scope and false timing claim.

| Artifact | Source rank | Microbatches | Optimizer CMDs per replica | Completed ranks / no pending |
| --- | ---: | ---: | ---: | --- |
| `test_actual_stage_scheduler_co0/offline/simulation.json` | 0 | 4 | 1 | `[0, 1]` / true |
| `test_actual_stage_scheduler_co1/offline/simulation.json` | 2 | 4 | 1 | `[0, 1]` / true |
| `test_actual_stage_scheduler_co2/offline/simulation.json` | 0 | 4 | 3 | `[0, 1]` / true |
| `test_actual_stage_scheduler_co3/offline/simulation.json` | 2 | 4 | 3 | `[0, 1]` / true |
| `test_worker_passes_admitted_mi0/worker/offline_sim/simulation.json` | 0 | 48 | 3 | `[0, 1]` / true |
| `test_worker_passes_admitted_mi1/worker/offline_sim/simulation.json` | 2 | 32 | 3 | `[0, 1]` / true |

The source traces are unchanged in each positive test; three prepared files (two logical-rank traces and one schedule) are hashed in each JSON. These are CPU fixtures only. No measured native GPU step value or quantitative fidelity claim is attached.

## 1. 规划完成情况

**汇总：** PASS 6｜BLOCKED/FAILED/SKIPPED 1｜TODO 0（仅本次已授权 slice 的检查项；整票仍未完成）

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Ticket11 trigger/UID 与完整 microbatch 选择 | PASS | 原 UID 保留；拒绝部分选择与损坏的 trigger/wait identity。 |
| Ticket11 stage0/last-stage actual simulator 代表验证 | PASS | 两 stage、单/三 optimizer CMD 均完成两个 logical ranks，无 pending。 |
| Ticket11 两个 retained full-size actual replay | FAILED | original 与 rerun 共四次真实调用均失败，来源与异常完整保留。 |
| Ticket11 reachable capture/simulator closure | PASS | 29/48 pins；actual replay 前后相同；包括动态导入 cp_primitives。 |
| B1 worker 与 shared simulator CODE milestone | PASS | admitted 48/32 microbatches；最终123 tests passed；提供独立 CODE 里程碑。 |
| Ticket11 smoke scope / false timing claim | PASS | business 与 simulator smoke 结果明确声明范围。 |
| Ticket11 历史 source identity 与兼容性披露 | PASS | 原文件 SHA 不变；4个 repo source 不匹配，历史 manifest 缺 cp 来源证据。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次 compaction 续接至最终 CPU 验证｜**当前前沿：** Ticket11 CODE 交接与 retained full-size 兼容性证据。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | tests 直接验证 B1、最新 D1 steering 与实际 retained capture 失败；验证后收束。 |
| D2 细节反复重试 | CLEAR | selector 截断、optimizer counter domain、历史 wait semantics 均有具体假设与缩小原因的结果；不以反复改参数制造 PASS。 |
| D3 支线问题修补 | CLEAR | 仅修改指定三个 entry/worker 文件、B4 tests 与报告。 |
| D4 可并行任务停滞 | CLEAR | 09/10 与 D1 由 lead/其他 owner 并行推进；本 slice 禁止额外委派。 |
| D5 超范围镀金 | CLEAR | 复用 engine strategy/manifest；没有新 CLI flag、engine 改写或历史兼容 wrapper。 |
| D6 分析空转 | CLEAR | 已有123 tests passed 与四次实际 full-size simulator 调用；结论落入报告。 |
| D7 路线违背 | CLEAR | Phase C parked；只在后续明确授权下只读下载精确六个文件；无 GPU/提交/远端训练或仿真。 |

**文档检查：** S1–S6 均未发现明显缺陷。B1 已明确 CODE milestone 与整票依赖分开；full-size blocker 落在 Ticket11 验收项内，超出本执行者文件 ownership 的后续动作交 lead 分配。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. lead 集成本报告的 shared simulator CODE candidate 与09 source candidate → 完成标志：对实际整合源码重新核对 source hashes，并通过受影响的集成检查；不要求先关闭整个11。
2. Ticket11 engine owner 补齐 no-pipeline replay / finalize launch 能力，并处理 fresh capture 来源 → 完成标志：两个完整 full-size profiles 在匹配来源下消费全部 logical ranks 且 no pending。
3. 09/10 formal work 仍按各自 source/runtime/native prerequisites 与5%/10%协议执行；Phase M/MG/Phase C状态不由本次 CPU smoke 升级。

## 4. 最值得关注的 3 点

1. Shared simulator CODE milestone 已用123 tests验证，可交 lead 集成；它与 Ticket11 关闭分开。
2. 两份较晚真实 full-size traces 已取得并实际调用 simulator；均因历史 finalize wait schema 不兼容失败，不能报整票 PASS。
3. 当前 wait_flush_only 的 finalize 自己 launch bucket 仍被 engine 明确拒绝；engine 支持与匹配 source 的 full-size 重验是剩余必要条件。
