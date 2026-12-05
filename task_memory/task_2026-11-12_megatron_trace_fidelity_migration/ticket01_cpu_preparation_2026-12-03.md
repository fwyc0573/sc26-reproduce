# Ticket 01 CPU and storage preparation — fresh short-case inputs

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Validated immutable local target/runtime assets and every required native mock sample without modifying shared inputs; established fresh-capture dependencies, historical-reference limits, and a separately approvable resource/storage proposal. |

## Result and scope

**The independent CPU asset slice is complete. Ticket 01 is not ready for GPU submission and is not complete.** The exact existing short-case mock cache is usable: no missing dataset files needed generation or publication. Both logical ranks loaded the native **60 train / 4 validation / 4 test** requests with unchanged frozen arguments, and all required sample contents and all index rows passed validation.

This advances the fresh-input route rather than repeating the accepted inventory of the deleted 447-GiB store, absent historical dataloader flags, and stale readiness. Those earlier findings remain the starting conditions. A new 15-step native operand recording, qualification, and source-bound readiness are still necessary.

Paths:

- `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`
- `T=C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`
- `H=C/tests/integration/megatron_fidelity`
- `S=/data/ycfeng/tmp/ticket01_cpu_preparation_20261203`
- `TARGET=/data/ycfeng/tmp/megatron-target-685fb8b`
- `CACHE=/data/ycfeng/tmp/megatron-core020-dense-te-cp1-cache`

Read-only Git inspection confirmed baseline and final observed HEAD `1810ac269fb951decbb2f1ef5d93d7274189e8f2`. Another executor changed the shared registry/readiness/analyzer and associated files during this slice. No final shared-source manifest was generated. This report is this slice's only repository write; all other new files are below `S`. No source, test, registry, receipt, prior report, Git index/ref, model, or shared cache was edited.

## 1. Actual mechanism and exact input requirements

The existing production route is:

```text
prepare_target_dense_overlap_timing_cpu.py
  -> prepare_target_overlap_cpu.py
     -> capture_target_native.py --prepare-only
  -> existing capture/constructor/replay CPU probes
submit_target_overlap_operands.py
  -> run_target_overlap_operands.py
     -> torch.distributed.run -> capture_target_native.py --audit-work
submit_target_dense_overlap_qualification.py
  -> qualify_target_dense_operands.py
source-bound strict units -> repetition units -> CPU attribution/simulation
```

No alternative builder is needed. `capture_target_native.py` uses the target's `pretrain_gpt.train_valid_test_datasets_provider`; that provider uses `BlendedMegatronDatasetBuilder(MockGPTDataset, ...)`. The actual target `get_train_valid_test_num_samples()` returned `(60,4,4)`, agreeing with the existing prepare-only path. The evaluation interval is 100000 and the training window is 15, so the target still requests one four-sample validation window and four test samples, not zero evaluation samples.

Frozen identity: `H/frozen_cases/dense_te_cp1.json`, SHA256 **`a5fb48f55ebb9b8b9f99d397ca5248fdd4df6313ab9770052f9477427e21235e`**. Target revision remains `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The exact argument array was read from that file, not reconstructed from a shortened command:

```text
--num-layers 32 --hidden-size 4096 --ffn-hidden-size 16384
--num-attention-heads 32 --seq-length 256 --max-position-embeddings 2048
--micro-batch-size 1 --global-batch-size 4 --train-iters 15
--lr 0.00015 --min-lr 0.00001 --lr-decay-iters 320000
--lr-decay-style cosine --weight-decay 0.01 --lr-warmup-fraction 0.01
--clip-grad 1.0 --bf16 --mock-data --dataloader-type cyclic
--tokenizer-type NullTokenizer --vocab-size 51200
--make-vocab-size-divisible-by 128 --log-interval 1
--eval-iters 1 --eval-interval 100000
--tensor-model-parallel-size 1 --pipeline-model-parallel-size 2
--transformer-impl transformer_engine
--data-cache-path /data/ycfeng/tmp/megatron-core020-dense-te-cp1-cache
--expert-model-parallel-size 1 --context-parallel-size 1
```

World size is two; there are four microbatches per rank-step, BF16/default TE attention, no SP/distributed optimizer/gradient overlap, and no deterministic-attention override. The CPU `--device-capability 9 0` option is the existing metadata fixture, not an observed GPU capability. No model was constructed.

For fresh formal capture, use the registered full window: **do not use `--pilot-steps` or `--recording-marker` to avoid changing the registry**. Those selectors serve separately identified short pilots/measurements; they are not a replacement for a new formal 15-step evidence identity. The lead must select fresh native/operand/readiness identifiers through the existing registry before recording readiness.

## 2. Immutable local assets: expected and observed

| Check | Expected | Actual / verdict |
| --- | --- | --- |
| Frozen target inventory | Preserve the historical qualified target, including its native dataset extension | **PASS:** all 1,653 target pins match: 1,652 Python files plus `helpers_cpp`; current Python inventory has no added or missing path. |
| Original native runtime recipe | Preserve every runtime file pinned by `target_dense_operand_submission_1115fk.json` | **PASS:** all 126 runtime pins match; total target/runtime comparison **1,779/1,779**. This is the exact historical inventory, not every installed binary. |
| Installed package identities | Match `T/target_runtime_packages.json` | **PASS:** all **68** recorded distributions have identical versions. Torch runtime is `2.11.0+cu130`; CUDA build `13.0`; TE `2.20.2`; NumPy `2.2.6`; Triton `3.6.0`. |
| Actual imports | Required target, TE and native extensions load from the intended locations | **PASS:** ten named modules/extensions imported, including TE Torch, target dataset helper, fused weight-gradient, fast/fused LayerNorm and both softmax extensions. All target module paths are under `TARGET`. |
| Native input helper | Both int32/int64 sample-index helpers return the existing exact fixture | **PASS:** `helper_calls_exact=2` on both rank preparations. |
| Registered mock cache | All twelve exact identity files present and unchanged | **PASS:** 12 files, **9,995,413 bytes**; hashes and mtimes unchanged before/after both native validations and runtime inspection. |
| Resolved short configuration | Both native argument parses match `expected_control(dense_te_cp1)` | **PASS:** exact resolved configuration and four microbatches on ranks 0 and 1. |
| CUDA isolation | No device initialization/model/GPU execution | **PASS:** `CUDA_VISIBLE_DEVICES=''`; `torch.cuda.is_initialized()` remained false. |
| Profiling CLI on local host | Required only if profiling is to run on this host | **NOT AVAILABLE:** `nsys` is not on local PATH. No installation attempted; replay/native profiling uses the company worker image, whose future CLI availability remains a worker prerequisite. |
| Full source-bound readiness | Final registration and all current producer/consumer pins | **BLOCKED / NOT RUN:** shared files are being edited; asset checks do not satisfy this gate. |

The original recipe receipt is at:

```text
/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/
  task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_submission_1115fk.json
```

Its SHA256 is `d54da1c4719805ff9434146a12695ca43983f4bb6bfacaefb8be64c7a327dc0d`. The current launcher explicitly reuses that receipt's installed runtime rather than its old operands. No source-wide readiness or release was inferred from the successful immutable subset.

Additional direct identities:

| Asset | SHA256 |
| --- | --- |
| Resolved P interpreter `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12` | `202c17d1671602a4ef1d43e9b2fdbef0769443f37bf5e51f6b603e0b2c27d9d8` |
| Target `helpers_cpp.cpython-312-x86_64-linux-gnu.so` (302,424 bytes) | `1b96587de5df965624478bfe98c1d363694196c43a9b7f02f99b4b415a4c658c` |
| TE `wheel_lib/transformer_engine_torch.cpython-312-x86_64-linux-gnu.so` (3,403,960 bytes) | `3746dca3c4f58b3a1473f830316e05e1652b2673045ab7f5abc2c2fb66489ad5` |

## 3. Full required cache-content validation

The validator reused the existing native prepare-only entry on each logical rank, reading `CACHE` directly with its existing cache override. A Python audit hook rejected attempted writes outside `S`; NumPy index mappings were read-only. A `sys.setprofile` observer retained the actual native provider return objects and actual target sample-count result. No provider, dataset method, model state, or CUDA implementation was replaced by this scratch validator.

| Split | Native requested / checked per rank | Cache identity | Available samples | Document / sample-boundary / shuffle rows |
| --- | ---: | --- | ---: | --- |
| Train | 60 / 60 | `f48acc898fb8e740bacb852b84980339` | 266,368 | 33,333 / 266,369 / 266,368 |
| Validation | 4 / 4 | `ed1cc4068d3c487f3e5bdff9da4511c7` | 266,248 | 33,334 / 266,249 / 266,248 |
| Test | 4 / 4 | `908fe2cf5f037165519c2635b6ab626b` | 266,746 | 33,333 / 266,747 / 266,746 |

**PASS:** for each rank, all 68 required samples were independently reconstructed from native mock-token arithmetic and document boundaries. Tokens and shifted labels, dtype/device, positions `0..255`, all-one loss masks, and the full boolean causal attention masks `[1,256,256]` matched exactly. Token/label bounds and repeated native reads passed. All 68 complete sample fingerprints agree across the two fresh processes.

**PASS:** every row of all index arrays was checked: 100,000 document indices, 799,365 sample boundaries, and 799,362 shuffle entries. Document membership, range/offset checks, exact 256-token boundary increments, complete shuffle permutations, and independent seeded document/shuffle permutation reconstruction all passed. Description text and native MD5 identity matched. The larger available lengths are a native full mock-document epoch, not permission to change requested sample counts. Validation did not iterate all 799,362 available sample contents; it validated every sample required by this exact workload and every index row.

`S/cache.sha256` contains the twelve filename/digest pairs; its SHA256 is **`19692192652f8f63c2ff3cfe3a0513938934634af9ab1dd02d13645a2a7846cc`**. Individual bytes, SHA256, mtime and mode are also in `S/immutable_assets.json` and both validation JSONs.

**New dataset artifacts: none.** No cache copy, generated model, regenerated index, or shared publication is needed. The two new `native-rank*/prepared.json` files are scratch diagnostic outputs from the existing CPU entry, not authoritative readiness receipts.

## 4. Commands, environment, artifacts, and failures

Actual working directory for executable Python checks: `S`, never the repository root. Interpreters:

```text
Q=/data/ycfeng/tmp/stepmind-env/bin/python                  # Python 3.10.6
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python        # Python 3.12.13
```

`S/run_cpu.sh` records the complete environment. It invokes each inspection with:

```bash
timeout 60s systemd-run --user --scope -p MemoryMax=30G "$P" -B ...
# Its Q selector uses the same limits and -B with Q instead of P.
```

Commands executed:

```bash
cd /data/ycfeng/tmp/ticket01_cpu_preparation_20261203
bash run_cpu.sh Q check_immutable_assets.py > immutable-assets.log 2>&1
bash run_cpu.sh validate_existing.py rank0 > validate-rank0.log 2>&1
bash run_cpu.sh validate_existing.py rank1 > validate-rank1.log 2>&1
bash run_cpu.sh validate_runtime.py > runtime-validation.log 2>&1
bash run_cpu.sh Q check_native_reference.py > native-reference.log 2>&1
```

The expanded unchanged native argv is retained in `S/native-rank{0,1}.cmd`. Both use `capture_target_native.py --target-source TARGET --output-directory S/native-rankN --warmup-steps 5 --timing-mode off --prepare-only --prepare-cache-directory CACHE --device-capability 9 0 --case dense_te_cp1`, followed by the exact frozen argument list above.

Essential environment, exported before interpreter startup:

- `PYTHONPATH=TARGET:H:C/megatron-sim-engine:C`; `PYTHONDONTWRITEBYTECODE=1`; `PYTHONNOUSERSITE=1`; CUDA hidden. No environment activation, local Megatron shadow, installation, or package change.
- The existing native recipe's CUDA compatibility, cu13, cuDNN, NCCL, NVSHMEM and cuSPARSELt library directories, plus `NVRTC_PATH`, `CURAND_PATH`, `CUDNN_PATH`, `TRITON_LIBCUDA_PATH`, and `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, world size two, rank selected per child, local rank zero, loopback master address. No nondeterministic-attention override was added.
- `HOME`, `XDG_CACHE_HOME`, `TMPDIR`, Triton/Inductor/Torch-extension cache paths all under `S`; HF/Transformers offline. No cache files appeared in these designated cache directories.

| Execution | Expected | Actual |
| --- | --- | --- |
| Immutable assets, Q | Exact pinned inputs, no additions/missing target Python | **PASS**, exit 0, 17.996 s. |
| Rank 0 native validation, P | Complete native preparation plus content result | **Artifact checks PASS**, measured script body 56.350 s. The outer tool's 60-second limit reported a timeout before an exit receipt was captured; process absent on inspection. Do not relabel that wrapper as a successful exit. |
| Rank 1 native validation, P | Same complete checks on rank 1 | **PASS**, exit 0, 6.412 s; all sample fingerprints match rank 0. Outer tool allowed 75 s while the child retained its 60-second limit. |
| Runtime and preservation, P | Imports/version match, no asset changes | **PASS**, exit 0, 8.529 s. Independently consumed both complete validation outputs and checked both resolved configurations. |
| Native-reference metadata, Q | Release/argv/target compatibility without timing values | **PASS for metadata only**, exit 0, 0.245 s. |

No rank-0 rerun was made merely to obtain a successful lifecycle label. Original log/output remain intact. Other read-only setup failures were a nonexistent version-suffixed Q path (corrected by the explicit user clarification), guessed nonexistent launcher filenames, and a guessed recipe receipt in `T` instead of the code's explicit `ORIGINAL` worktree. These were path-inspection failures, not native input failures; no fallback installation or source change followed. Optional `one_logger`/`absl.logging` warnings remained visible; the actual checks did not require installing them.

Selected scratch evidence identities:

| Path relative to S | Bytes | SHA256 |
| --- | ---: | --- |
| `immutable_assets.json` | 700820 | `5f8a2f9797d880e69f6843a83831db53bb6f294f5e8ff8d02149fa2a96bce6f7` |
| `validation-rank0.json` | 14091 | `db94e7ed9c95ff3a9b32b4f76e8a2eb8cb0af4abc3a42d1aaad0a2ebc3d65d3f` |
| `validation-rank1.json` | 14092 | `a3b36ced20837bef07d943c415819bacf72cc49f664c6a7c293e5ef7a08ab213` |
| `runtime_validation.json` | 11358 | `b80ef8b49a9fdf8e49c198b32ac78a4768fb29294c79d3839da89bbe921dd451` |
| `native_reference_metadata.json` | 5010 | `ced7005f09a11f3dfd4840630ebbfb6dfa784275297c67f7b4fa179f7a494579` |
| `run_cpu.sh` | 1683 | `0508417608ad805cae2d6f1d7ed442b0eb5e33afb6947e49330abb993328cfaa` |
| `validate_existing.py` | 10387 | `b902986f6a6ae8bf92d6f45fb74a264e78315881a95d458cfc6d2b3d240226de` |

Scripts `check_immutable_assets.py`, `validate_runtime.py`, and `check_native_reference.py`, their logs, exit files where captured, `historical_metadata.json`, and `check_progress.md` are also below `S`. Scratch size at closeout inspection was 989,219 bytes including directory entries. The lead owns retention/promotion; these scripts are task-scoped inspections, not new production/test mechanisms.

## 5. Can the old native timing reference genuinely be reused?

**Conditionally, for the historical short regression; not as newly independent held-out empirical acceptance.** The correct current behavior is not to reject it merely because unrelated harness files evolved, nor to call it fully ready because two target hashes match.

Metadata inspection of `T/target_dense_te_cp1_native_timing_{plan,submission,verified}_20261125cp1formal.json` established:

- Original owner `Succeeded`, exit 0, sources released; owner/plan digest and verifier/release linkage match.
- The business file's bytes were **stream-hashed only**, matching the verifier (`6b400e6ed6d8d9ecdb4a522897223733a3f73177e83b65985514aae07f2dd899`). This script never decoded its timing values. The required earlier inventory report already contains previously disclosed timing summaries; no new timing-array inspection was performed here.
- All **1,655 recorded target/runtime pins** in that timing submission match today: 1,653 target files and its two runtime source pins. Separately, the broader native recipe's 1,779 assets also passed. These inventory scopes are deliberately distinct.
- All six native commands contain the exact current frozen training arguments; both ranks, off/NVTX modes, three repetitions, and 5 warmup +10 measured steps match.

`target_dense_timing_matrix.py::target_source_drift` explicitly distinguishes immutable target drift from reported harness drift; `released_native_reference` preserves that distinction. The short registration still names `released_timing_marker="20261125cp1formal"`. This permits historical reuse in principle after fresh inputs and current readiness, with actual consumer admission and source-drift reporting.

What is **not** established: current full replay/analysis admission; current remote presence/integrity of the three `.nsys-rep` files; complete launch attribution under the final current sources; or a new measurement-independent prediction freeze. No cloud path or profile was opened. Prior native values have already been disclosed, so they cannot retroactively become unopened held-out data. The revised long-case empirical contract does not authorize borrowing this short case, and the design requires freeze/open discipline for CP1 as well. If the lead requires a fresh empirical claim for Ticket01 rather than its explicitly historical regression, obtain a new native off/NVTX reference **after the relevant method/prediction freeze**, under a separate budget. Do not silently reinterpret the old reference or substitute profiled step times for unprofiled times.

No full analyzer, `released_native_reference()` execution, SQLite scan, or stale-readiness retry was performed, because those would read acceptance data or fail the already-known moving-source prerequisite.

## 6. Concrete remaining work and resource/storage proposal

### Observed durations versus existing allowances

These durations come from retained **container start/finish timestamps**, not acceptance timing samples. They include the historical container's own work, exclude queue delay, and are not upper bounds for a new run.

| Work | Actual existing resource request | Historical observed container duration | Interpretation |
| --- | --- | ---: | --- |
| Short 15-step native operands | 2 H800, 16 CPU, `memory_gb=256` | **123 min 14 s** (7394 s; 246.467 GPU-min) | Native write/audit cost, not a replay unit. |
| Full CPU operand qualification | 0 GPU, 16 CPU, `memory_gb=64` | **37 min 46 s** (2266 s) | Reads/checks the captured operands; no fresh CPU qualification can precede that new store. |
| Six-window native off/NVTX reference | 2 H800, 16 CPU, `memory_gb=256` | **4 min 18 s** (258 s; 8.6 GPU-min) | Optional new-reference cost anchor only, not a current cap. |
| Two strict units | 1 H800/8 CPU/128000 MiB each | **55 min/unit registered allowance** | 110 GPU-min; historical 45.47-min observation plus 9.53-min allowance. |
| Six repetition units | 1 H800/8 CPU/128000 MiB each | **104 min/unit registered allowance** | 624 GPU-min; historical four cold-child budget 96 min plus 8-min allowance. |

**Correction to the retained inventory report:** actual old short native submission and current `submit_target_overlap_operands.py` both request `memory_gb=256`, not 128 GB. The report is preserved unchanged. StepMind's inspected adapter converts `mem_gb` to `memory_in_mb=mem_gb*1000`; the corresponding native request is 256000 MiB in the existing resource convention (250 GiB), while qualification is 64000 MiB. No platform query was performed.

The replay first-attempt total remains **734 GPU-min =12 h14 min**, not the all-in fresh-input cost. It covers two 15-step strict commands and 24 timed commands (two ranks ×three repetitions ×four modes), or 30 strict plus 360 timed rank-steps. No old partial unit is spliced into this new matrix. Repetitions depend on their own rank's released strict unit.

### Proposed spending ceilings — not measurements, not approvals

A concrete proposal for the lead to present, without changing workload arguments:

| Stage | Proposed one-attempt ceiling | GPU cost ceiling | Basis and limit |
| --- | --- | ---: | --- |
| Fresh native store | 2 H800 /16 CPU/256000 MiB, **150 worker minutes** | **300 GPU-min** | 123:14 historical observation plus an explicit, **unmeasured** 26:46 contingency. It is not a demonstrated completion bound. |
| Full CPU qualification | 16 CPU/64000 MiB, **60 worker minutes** | 0 | 37:46 historical observation plus an **unmeasured** 22:14 contingency. |
| Fresh strict/matrix | Eight existing one-H800 units, unchanged55/104-min bounds | **734 GPU-min** | Existing allowance, not a new runtime measurement. |
| CPU attribution/simulation | Existing zero-GPU4-CPU/64000-MiB route; propose **60 worker minutes** for the first complete analysis | 0 | Duration and temporary export footprint are **unmeasured** for this complete short matrix. |
| Only if a new native reference is required | 2 H800/16 CPU/256000 MiB, **15 worker minutes**, six unchanged windows | **30 GPU-min** | Historical4:18 plus **unmeasured**10:42 contingency; no new protocol or reduced samples. |

**Proposed GPU totals:** historical-reference route **1,034 GPU-min =17 h14 min**; fresh-reference route **1,064 GPU-min =17 h44 min**. These sums combine a proposed capture cap and registered replay allowances; they are neither predicted actual consumption nor approved spending. No retry is included. The known historical capture plus registered replay arithmetic is 980.467 GPU-min (16 h20 min28 s), also not a bound. A full duplicate replay allowance alone would add another734 GPU-min and is not authorized automatically.

Keep task peak at eight H800 or fewer. Capture itself uses two; parallel strict/repetition allocations remain subject to the existing node/host-isolation and release rules. These GPU-minute totals are **not elapsed completion time**: queueing, host release, CPU phases, and shared-storage contention are separate. Do not promise that concurrent cold reads preserve the historical104-minute bound.

**Material cap conflict:** the native historical run already exceeded the current105-minute allocation policy. The existing native operand launcher has no native wall-time/storage watchdog, and it submits non-preemptible jobs; the105-minute replay-unit guard does not enforce a150-minute native cap. The existing recorder also has no inspected resumable split-capture path. Therefore the proposed150-minute run requires an explicit, narrow native-capture cap decision and a lead-owned way to enforce/monitor that approved limit. If105 minutes must remain universal, this plan is blocked; shortening15 steps or merely labeling the run preemptible does not solve it. No such enforcement or route change was implemented here.

### Storage and I/O

- The old deleted native store's **447 GiB** is a historical recorded size accepted by the lead, not a fresh measurement. Initial state files alone totaled41,232,280,628 bytes in the retained publication. Current native code still writes initial model/optimizer/RNG state, per-step reduction sends, pipeline operands and audit identities; recording the small three-bit dataloader flag operand does not remove those dominant writes.
- Propose a **550-GiB native-store allowance plus50 GiB of durable replay/profile/qualification/analysis outputs =600 GiB peak new cloud storage** for one attempt. The103-GiB margin over historical447 and the50-GiB auxiliary allocation are explicit **unmeasured planning allowances**, not derived output-size guarantees. Require storage availability, fresh marker absence, monitored growth and a retention decision before launch. If measured growth exceeds the agreed cap, preserve truthful incomplete artifacts and seek the next decision rather than creating another store automatically.
- Nsight profiles/SQLite exports can need substantial worker-local scratch. Their complete short-matrix footprint is unmeasured here; propose reserving50 GiB for a serial analysis worker, then verify actual capacity before starting it. This is worker-local temporary space, separate from the600-GiB durable ceiling; do not put a full store or raw exports on this host.
- Local `/data` had **55,017,562,112 bytes available (~51.24 GiB),95% used** at inspection. It cannot hold the proposed native store. Large/durable outputs remain exclusively under `/mnt/codesign-exp/ycfeng/...`; no cloud capacity or artifact-presence claim is made by this CPU-only slice.
- Qualification and repeated singleton replay read the same fresh store; they do not each require another447-GiB durable copy. Actual traffic and concurrent-read effects are unmeasured. The twelve small local dataset files are already present and need no extra publication capacity.

## 7. Remaining gates and lead handoff

1. **Shared sources settle, then registration/readiness.** Select fresh formal native/operand/readiness identities first; run the existing complete CPU preparation after all relevant edits settle. Include all current source, interpreter/runtime and required dataset identities through the existing mechanisms. The scratch native-preparation outputs here do not replace constructor, capture-seam, replay-fixture or full-manifest admission.
2. **Approve and enforce the native recapture stage.** Decide the105-minute conflict, one-attempt GPU/time budget,600-GiB proposed storage ceiling/retention, and how the launcher will honor those limits. This is separate from the already accepted eight-H800 concurrency limit and from long-case spending.
3. **Capture exactly two ranks ×15 steps.** Require actual dataloader source/receive/effective flags, complete rank-step work/state and operands, runtime/target/source identity, finite native updates, successful owner/container completion and native source release. No invented flag qualification or restored old receipt can replace this.
4. **Qualify the actual fresh store on CPU.** Existing qualifier must read actual initial states/pipeline/reduction payloads, reconstruct inputs, and emit the real `dataloader_flags_sent`. Its full cloud-content checks cannot run on missing inputs or be replaced by this local mock-data validation.
5. **Readmit strict/replay against final sources and exact fresh inputs.** Both strict ranks must release before their respective repetition units. Preserve all failures and all samples; execute the eight first-attempt units only after their resource stage is approved.
6. **Set the native-reference claim explicitly.** Historical short regression can retain the old authenticated reference subject to current consumer/profile checks; new held-out empirical acceptance needs a genuinely new sealed reference and its separate30-GPU-minute proposed allowance. Freeze method/prediction before opening any new native acceptance values.
7. **Finish actual Ticket01 criteria on CPU outputs.** Formal simulator completion and native-send/native-receive/simulator payload-byte agreement; all-rank/repetition numerical report with absolute/relative errors; per-rank activity-minus-active-union attribution; truthful passing or measured-and-diagnosed classification. None was claimed by this slice.

## 8. Route self-check and limits

`S/check_progress.md` records the milestone self-check: independent asset/content and historical resource checks complete; shared source-bound readiness blocked for the real ownership reason; final Ticket01 work remains with the lead. No repeated stale-manifest loop, broad suite, full analyzer, SQLite scan, external adviser, cloud/auth/platform/SSH/GPU operation, model/store generation, installation, or Git mutation occurred. An intermediate slice completion is not overall task completion.

The only potential document correction discovered here is the old inventory's128-GB native-memory statement; it is explicitly corrected above without changing the original evidence. Package-count reporting was also reconciled to the actual **68** entries in the saved runtime record, superseding an erroneous72-count progress message. Final effective requirements were reread before writing this handoff.
