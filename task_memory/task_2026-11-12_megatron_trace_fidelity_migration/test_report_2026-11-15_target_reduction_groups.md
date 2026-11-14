# Target Dense Native Reduction Membership and Ordering Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Removed superseded successful GE/FT CPU fixtures after full native input qualification; original failures and reports retained. |
| 2026-11-15 | Recorded native GPU metadata, actual Gloo4 red/green, retained-input verification and refreshed zero-GPU preflight. |

Target: `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. CPU interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13 / Torch 2.11.0+cu130. Runtime wrapper sets `TMPDIR=/data/ycfeng/tmp/megatron-target-min-runtime-1115fp` and the qualified CUDA library paths; bytecode writes disabled. Original native GPU diagnostic runs separately on four H800 and does not establish a timing result.

## Observed cause

Authenticated bounded metadata read `target_native_operand_metadata_1115fr.json` retains 58 original-send boundaries from native step 0, without copying large tensor payloads. Last pipeline ranks 2/3 each perform twelve singleton loss MAX/SUM calls before DP gradients. A shared embedding SUM is rank-local ordinal 1 on rank 0 and ordinal 13 on rank 2. A world group also performs a four-member int32 scalar SUM. Therefore cross-rank equality of global ordinals and an exclusively two-member group assumption are contradicted by the actual target run.

`qualify_target_dense_operands.py` now matches ordered calls within the same members, retains each original ordinal, verifies original raw and normalized input hashes, and reconstructs singleton/two-member reductions plus the observed four-member integer scalar SUM. SUM/MAX/MIN remain in the operation table. Floating four-member reductions remain unqualified; no guessed floating reduction tree or result tensor is substituted.

## Native Gloo4 red and green

Exact script and invocation for both runs:

```bash
bash /data/ycfeng/tmp/megatron-target-reduction-groups-runtime-1115fs.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/megatron-target-reduction-groups-red-1115fs --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_reduction_groups_red_1115fs.json
bash /data/ycfeng/tmp/megatron-target-reduction-groups-runtime-1115fs.sh --target-source /data/ycfeng/tmp/megatron-target-685fb8b --directory /data/ycfeng/tmp/megatron-target-reduction-groups-green-1115ft --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_reduction_groups_green_1115ft.json
```

The probe uses four actual Gloo processes, observed group sizes/asymmetric singleton calls, and target `logical_and_across_model_parallel_group`; only its CUDA tensor allocation is replaced with CPU allocation. Expected: every original input hash and completed native output exactly equals input-only reconstruction.

Red owner 56855 exited 1: three reductions qualified; nine refusals reproduced singleton rejection and wrong peer ordinal selection. Green owner 27378 exited 0: all twelve reductions exact, no errors. Reports preserve actual native rank-local records and peer ordinals. Native output identity equality is the numerical passing condition, rather than a successful exit alone.

## Independent retained-input verification

```bash
bash /data/ycfeng/tmp/megatron-target-reduction-groups-verification-1115fv.sh
```

Script: `/data/ycfeng/tmp/megatron-target-reduction-groups-verification-1115fv.py`. Owner 23377 exited 0. `target_reduction_groups_verification_1115fv.json` records 22 original Gloo inputs raw/normalized exact, twelve native reductions exact, and forty native GPU metadata group calls matched. Missing peer calls and unqualified floating four-member SUM both refused as expected. GPU metadata matching is structural only; GPU reduction numeric equality remains pending.

## CPU submission preflight

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-qualification-launch-1115fo.py --dry-run
```

Owner 17044 exited 0. Actual SDK payload has one replica, zero GPU, eight CPU, 32000Mi, company image/local NFS and personal cloud mount. OMP/MKL thread counts are eight. Refreshed `target_dense_operand_qualification_preflight_1115fo.json` binds current launcher/worker/qualifier hashes and the actual dry-run payload. Real submission remains dependent on native Succeeded/container 0/owner 0/source release and all sixty published rank-steps.

## Limits

No complete GPU initialization/operand/state, target fake, CUDA arithmetic, instrumentation bias or formal timing PASS is claimed. Relative timing error is not applicable to these identity checks. Original Dense forward 7.121255760% and default step 15.589188276% failures remain open.

Cleanup1115jn retains this report and original failed CPU fixtures. Superseded successful GE/FT generated tensors and manifests were removed after complete actual native qualification. Exact paths, sizes and retained report hashes are in successful_cpu_fixture_cleanup_1115jn.json.
