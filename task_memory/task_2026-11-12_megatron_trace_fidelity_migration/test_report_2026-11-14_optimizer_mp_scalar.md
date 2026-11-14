# Optimizer MP scalar trace and scheduler qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded reproduced omissions, production-call regressions, company CPU qualification and source release. |
| 2026-11-14 | Qualified MP profiling lookup and global collective-sim TP/PP participant mapping; retained unavailable historical-asset checks. |
| 2026-11-14 | Consumed full native3×5/10 scalar capture, exact norm integrity and345source release; started the strict fake comparison. |

## Scope and causal evidence

The native Dense CMD comparison (08beae7, `test_report_2026-11-14_dense_native_cmd.md`) retained optimizer scalar NCCL within the coarse optimizer elapsed span but did not represent it as communication suboperations. This prevents interpreting the native remainder as optimizer compute and omits MP arrival dependencies from fake simulation. It does not explain the remaining Dense backward error by itself.

The production optimizer callers now share `_all_reduce_optimizer_scalar`, decorated through the existing CMD interface with actual shape/dtype, `group=mp`, and `comm_func=allreduce`. The collective is always called so native execution and strict send-based replay retain their original behavior. L2/general norm SUM, infinity norm MAX, zero-count SUM and found-inf MAX are covered. No scaling, coarse operation, timer contract or trace schema changes are introduced.

The simulator uses existing `mp_groups` to parse the scalar suboperations, resolve communication participants and wait for their MP peers. The collective dispatcher now uses its existing collective-kind classification. An actual parser-to-scheduler regression reproduced zero backend requests before this final dispatch correction. Compute durations remain 3/4 ms in that regression; both scalar operations wait for MP arrivals.

## Commands and results

Local command (Python 3.12.13, existing CPU environment; PYTHONPATH points to integration scripts):

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_optimizer_scalar_trace.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_qwen_complete_replay.py tests/unit_tests/profiler/test_tensor_parallel_grad_norm.py tests/unit_tests/profiler/test_cmd_subop_sync_mode.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py
```

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Baseline caller and MP semantic reproduction | Missing caller subops and MP handling fail | 11 failed / 13 passed, 2.44 s | Expected failure reproduced |
| Intermediate caller/semantic correction | Related checks pass | 40 passed, 2.46 s | PASS within intermediate scope |
| Parser-to-scheduler regression | Two backend requests and MP arrival waits | Zero requests before dispatch correction | Expected failure reproduced |
| Complete affected local regression | All nine test files pass | 89 passed, 3.67 s | PASS |
| Same company-image CPU regression | All nine test files pass | 89 passed, 4.04 s | PASS |
| Actual company optimizer imports | Current worktree modules share the scalar function | Exact imported module path; same callable | PASS |
| Actual function probe | One underlying all_reduce; one MP FP32 scalar subop | `input__shape=[1]`, `input__dtype=torch.float32`, `group=mp`, duration 0.0; one call | PASS |
| Strict refusal regression | Original replay error propagates | One call, exception propagated, no success subop | PASS |
| Existing immutable Dense input checks | Published evidence/manifests unchanged; payload sizes valid | 60 manifests / 240 collective operands / 240 pipeline operands | PASS |
| Prepared matched GPU commands | Native 3 runs and fake 12 rank/runs; 5/10/3; CMD on; Nsight off | All commands prepared by actual company interpreter | PASS for preparation |
| Python 3.9 grammar and Git diff | All changed Python parses; no whitespace errors | 6 files parse; `git diff --check` clean | PASS |

Raw local logs: `/data/ycfeng/tmp/megatron-mp-scalar-{baseline-1114bf,corrected-1114bg,timeline-1114bh,timeline-1114bi,validated-1114bj}.log`.

Company job: `exp-1114-171811-650431`, 0 GPU / 8 CPU / 64 GB, codesign, creator i-fengyicheng. Python 3.9.18, Torch 2.1.2, image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Worker on node0406 ran 17:18:20–17:18:35 HKT. RJob/replica Succeeded; container exit 0/restart 0; launcher session17412 exited 0. Independent personal API verifies creator, exact image and local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. All 375 frozen source hashes independently match and their reader is released.

Receipts: `optimizer_mp_cpu_submission_1114bk.json`, `optimizer_mp_cpu_1114bk.json`, `ended_owner_verification_1114bl.json`. Cloud log and business: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/optimizer_mp_cpu_1114bk/{tests.log,business.json}`.

## Limits and next validation

This is CPU call-path and scheduling qualification, not formal timing acceptance. Actual Dense MP count/payload/group/order and all native/fake matched samples still need GPU verification. Analytical backend request coverage passes; collective-sim cannot yet infer MP domains, and profiling still assumes a single domain. Their needed MP integration remains unfinished. Existing Dense phase/total timing failures are retained. Default Qwen, formal timing, overlap, fixed-target migration, B/A and final experience-skill delivery remain incomplete.

## Backend MP integration (1114bo–1114bs)

The existing profiling domain table now has one MP entry; MP scalar lookup uses `allreduce|MP|<group_size>|4` instead of borrowing a TP record. Existing table schema and explicit cost entries are unchanged. Collective-sim expands MP into active TP plus its existing configured PP domain and uses the existing global participant mechanism. MP membership validation reads the existing `mp_groups`. TP2/PP2 participants [0,1,4,5] remain exact in a TP/DP scenario; Dense TP1/PP2 participants [0,2] remain exact in the PP domain. Missing PP mapping and a same-size incorrect MP group both fail explicitly. No physical timing cost is substituted.

The first local feedback loop had 6 failed / 4 passed: five failed before the actual mocked predictor because the historical P2P directory is absent. The membership fixture now explicitly disables that unrelated measured P2P option because these tests exercise the mocked predictor. This is a fixture correction; production defaults and missing-asset errors are unchanged. The resulting baseline is 3 failed / 7 passed (0.41 s), all exactly at MP domain inference. Minimal backend correction gives 10 passed (0.30 s); two membership/missing-mapping regressions subsequently pass.

Broader check of seven files: 5 failed / 36 passed (0.90 s). All five reach absent historical collective-sim/P2P assets (including the existing SimulatorEngine initializer selecting configured collective-sim). They are retained as unavailable checks, not fixed by introducing runtime fallbacks. The relevant six-file check excludes two asset-dependent pre-existing tests and passes 38 checks (0.41 s):

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q megatron-sim-engine/tests/unit/test_cc_backend_registry.py megatron-sim-engine/tests/unit/test_cc_backend_profiling.py megatron-sim-engine/tests/unit/test_cc_backend_collective_sim.py megatron-sim-engine/tests/unit/test_global_placement_fail_fast.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/integration/test_placement_aware_membership.py -k 'not test_default_config_uses_collective_sim_backend and not test_collective_sim_backend_fail_fast_on_nonzero_zero_duration'
```

Raw logs: `/data/ycfeng/tmp/megatron-mp-backend-{baseline-1114bo,baseline-1114bp,corrected-1114bq,regression-1114br,qualified-1114bs}.log`. Four changed Python files parse with Python3.9 grammar and the diff is clean. This qualifies adapter semantics and exact participant preservation with a mocked predictor, not external collective-sim latency. A multidimension MP scenario uses the supported global-placement path; the existing group-size-only multidimension limitation is retained. The AE documents identify collective-sim as optional historical infrastructure, absent from the vendored AE path (`SC26-AE/README.md`, pinned historical identity6e06e3f). Analytical measured Dense qualification remains the active P3 path.

## Actual native MP scalar capture (1114bm/1114bt)

Job `exp-1114-172231-497569`, owner10790 exit0, 4H800/32CPU/256GB/codesign on node0019. The exact prepared native command from `optimizer_mp_cpu_1114bk.json` executed three repetitions of five warmup and ten measured steps, all four physical ranks. Company image, Python3.9.18 and local NFS are unchanged. Business completion, RJob/replica Succeeded, containerexit0/restart0 and independent personal-API/source release are recorded in `dense_native_mp_cmd_submission_1114bm.json` and `ended_owner_verification_1114bt.json`. All345 hashes independently match.

Independent integrity command:

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/tmp/megatron-native-mp-integrity-1114bt.py
```

Actual PASS: 120measured rank-steps, 240MP scalar suboperations, complete4F/4B/1optimizer per rank-step. All180 warmup/measured optimizer norms exactly match the original immutable native inputs. Each measured optimizer records two `_all_reduce_optimizer_scalar` entries, FP32shape[1]/4bytes, `group=mp`, `comm_func=allreduce`, in increasing timestamp order. MP participant pairs [0,2]/[1,3] follow the actual TP1/PP2/DP2 topology and inspected production group lookup; the existing trace does not contain a separate runtime group-membership query.

Three native step medians:304.808820598/305.994460359/304.980475456ms. All scalar event spans retained:4.81–21.24ms. These spans include communication and possible arrival waits; they are not a measured4byte backend-latency table. Per rank/repetition optimizer elapsed minus scalar elapsed has median61.805–62.225ms. That remainder is reported separately from GPU-active time and cannot yet satisfy optimizer compute acceptance. Raw values and all samples: `dense_native_mp_integrity_1114bt.json`.

Fake submission initially failed on the local CPU before a receipt or GPU job was created: the launcher used a string prefix and erroneously included `megatron-sim-engine` when selecting qualified `megatron` source. Original error: `/data/ycfeng/tmp/megatron-dense-fake-mp-cmd-launch-1114bn.log`. Changing the source check to `Path.is_relative_to` makes the directory boundary test pass. No source digest or qualification result was relaxed. Successor owner96221 submitted `exp-1114-173019-582059`, oneH800/32CPU/256GB, exact prepared fake12commands/3×5/10/all4logicalranks, strict reductions and loss scale128. It reads343 frozen sources. Native-only runner and comparator are excluded after inspection showed the fake runner does not import them, allowing independent native launch/stream evidence preparation. Fake business/terminal/timing remains pending.
