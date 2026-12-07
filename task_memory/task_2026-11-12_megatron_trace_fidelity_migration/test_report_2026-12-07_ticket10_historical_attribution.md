# Ticket10 historical Dense overlap native attribution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Retained actual per-step residual sequence/provenance summaries and separate warmup evidence; confirmed2,100measured activities without accepting a policy. |
| 2026-12-07 | Completed the inspected0GPU formal5 extraction; verified180rank-step coverage, original/raw/derived identities, terminal release and explicit missing-policy refusal. |

The historical diagnostic extraction **PASS** is separate from residual-policy qualification, which remains **unqualified**. Job `exp-1207-134542-687931`, UID `6fda9463-b598-4294-92ee-1ce569540daa`, creator `i-fengyicheng`, completed three existing formal5 native profiles on0GPU/4CPU/64000Mi in codesign. Platform/replica Succeeded, container exit0/restart0, started2026-12-07 13:45:45HKT and finished13:49:51HKT. The original native producer is exp-1125-172619-975101 at target685fb8bd970185e9ac3283fe32a5d6667bf4b268. No original capture or policy was overwritten.

## Execution and environment

Working tree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`; mounted current-machine NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. Fixed image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Worker Python3.12.13, controller Python3.10.6, no conda activation. Actual worker Nsight Systems2024.4.2.133-244234382004v0 at `/usr/local/bin/nsys`.

After the runbook personal-auth initialization, the exact submitted command was:

```bash
export PYTHONPATH=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/steptron
export PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM
/data/ycfeng/tmp/stepmind-env/bin/python -B -u /data/ycfeng/tmp/phase-m-qwen-qualification-20261207/launch_cpu.py /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json
```

The unchanged launcher invokes spawn_tasks with STEPMIND_BACKEND=rjob and keeps native wait lifecycle. Before submission the exact plan SHA `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e` and21/21 source pins matched, with no existing receipt/output. The worker reused observed_profile/analyze, exported each existing profile onCPU, preserved all15steps for provenance, and separately marked the original5warmup/10measured protocol. Selected scope is `historical_dense_overlap_formal5_native_launch_attribution_diagnostic`, formal_timing_fidelity=false and accepted_policy=false.

## Expected versus observed

| Check | Passing condition | Actual | Verdict |
| --- | --- | --- | --- |
| Profile extraction | Three original profiles export and parse | 3/3 completed | PASS |
| Coverage | Each rep4ranks x15steps, no missing/duplicate coordinates | 60/60 each;180/180 total | PASS |
| Correlation | No orphan correlation | Empty lists in all3reps | PASS |
| Input/analysis identity | Exact frozen21pins and unchanged original profiles | Rechecked unchanged; original/raw/derived digests retained | PASS |
| Terminal release | Personal owner, fixed image/local mount, exit0/restart0 | All confirmed by terminal replica and receipt | PASS |
| Accepted residual policy | Case-specific source/provenance and exact classifications | Missing; all steps retain explicit refusal | UNQUALIFIED |
| Current formal fidelity | Complete current-source matrices and5%/10% comparisons | Not attempted by this historical diagnostic | OPEN |

Measured unknown activity counts are identical in all3repetitions: rank0=160,rank1=160,rank2=190,rank3=190 over10measuredsteps each. These are observed activity counts, not estimated costs. Warmup activities remain retained separately and are not used as measured samples. There is no predicted/actual timing pair here; simulation absolute/relative error is not applicable.

## Retained evidence and limits

Durable cloud directory:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1
```

It retains the exact plan/worker, original submission/business/verified snapshots, preflight, three SQLite exports, launches JSONs, overlap ranges, unknown activities JSONL, export logs and summary. Local immutable small copies are target_dense_overlap_historical_attribution_20261207cpu1_{plan,submission,summary}.json in this task. Full stream paths and digests are in those documents; large files stay in personal cloud.

| Repetition | Raw profile SHA256 observed now | Derived SQLite SHA256 |
| --- | --- | --- |
| 0 | babaa587331c410fc7733965e36950486a2a808d0e2036e8f1e156b081fb4387 | 268cb5fa65de2cc2f1ff53b1a297d662b0b41b63b55241ea953e222ebeaa557d |
| 1 | 66c33baf9fba7063c150635fd2a3f0202acb117cd5a8511f8bd2f0eadb47db76 | 895d8a4b86e973e49cbf23abf32e28cc51b6e7659947e94f4fc843fa654cf525 |
| 2 | c87f6147476ad6a60d0d69bc2bb4f049abe8c9dbe2024bd7271e6e4a805f86e9 | 93052bb01e8157af195885ea29c0ed9a80a18452b3f08a4c5ee6e4783a4c7b27 |

The original business recorded profile size but no capture-time raw SHA. Newly computed SHA identifies the bytes read now; it does not establish an unavailable capture-time digest. Capture identity and current analyzer identity remain separate. Analysis qualified=false is expected while the case-specific residual policy is absent; successful extraction does not hide that refusal. Historical native/fake source drift and incomplete fake rank0 remain open. No fresh H800 timing,128allocation bounds,formal matrix,MG orPhaseC acceptance follows.


## Actual measured residual provenance

Carson completed bounded, read-only streaming of the three actual unknown-activity JSONL outputs. Every measured ordinal5–14 was checked individually: rank0/1each16 activities,rank2/3each19,with one identical complete sequence across30measured steps/rank. These are observed per-step results, not a division of aggregate counts. All120measured rank-steps total2,100activities =780kernel+1,320memcpy; eachrepetition700. Kernel scopes include zeros/zero_/fill_ before forward, fouradd_ kernels before optimizer, and onlaststage vstack/cat,sum,div after optimizer. Memcpy scopes include construction and scalar reads. Launch-thread,step/range containment and excluded autograd/CMD/I/O guards pass for measured rows. Exact examples/IDs/intervals/scopes remain in the retained measured JSON.

Warmup60rank-steps instead contain355,572activities,including186,768that fail measured provenance guards. They are retained separately and receive no16/19 allowance. Historical capture gates CMD NVTX atordinal>=5,consistent with the20rep0warmup boundaries examined. These observations do not establish semantic ownership of repeated scalar operations or applicability to current-source native/fake traces. accepted_policy=false,residual_qualified=false,formal_timing_fidelity=false remain unchanged.

Exact commands,source identities,full category table and read limits are in section10of test_report_2026-12-07_ticket10_residual_preparation.md. Selected small JSON evidence is now persistent in this task directory:

- `target_dense_overlap_historical_attribution_20261207cpu1_measured_unknowns.json` — SHA256 `16b6f14ea4f4950592b774f69e86ce96b41aa37fff64e365ec443fdea67af9de`.
- `target_dense_overlap_historical_attribution_20261207cpu1_warmup_unknowns.json` — SHA256 `cfb620e55d76fb5433c62cbefb9e767d67c201470948dd9ed305fa869e2c5b9c`.
- `target_dense_overlap_historical_attribution_20261207cpu1_step_boundaries.json` — SHA256 `3689aaa2911e3f739eecc01d7bf41f462a997a8e86a91d0a77eed9ae5ff1b3a5`.


## Required producer CLI blocker reproduced without platform calls

Lead reproduced the missingosbinding on the real imported `submit_target_overlap_operands.main()` in all three relevant branches: dry-run,submission(after synthetic local budget return),release. Each raises exactly `NameError: name 'os' is not defined` before platform imports/client construction. `prepare_plan` and budget evaluation are local mocks for this CLI seam; no real plan/input/budget execution or platform call occurred. This is a direct executable reproduction beyond isolated AST expression inspection,not evidence that a real budget passed.

Exact command environment: `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=tests/integration/megatron_fidelity timeout 60s /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -`,using standard-library unittest.mock to patchsys.argv,prepare_plan,andrequire_staged_budget,then callmain with--dry-run,normal submission,and--release-owner-exit-code0respectively. Output `/data/ycfeng/tmp/overlap-cli-import-20261207/reproduction.json`,SHA256 `81289bc487e3474597f453cd0ce68500b00d5c9c81da634f8123917f81ab692f`. Observed3/3expectedNameError; source remainsunchanged atSHA256871bbeaceb67c58128507726b3744aa316ff9d0e07d86bc390d8ffdecbf291b8. Corrective patch remains deferred until activeCPUsourcefreeze ends; thenrerun this seam expecting to reach the deliberately intercepted platform import,plus actual existingplan-onlycheck.
