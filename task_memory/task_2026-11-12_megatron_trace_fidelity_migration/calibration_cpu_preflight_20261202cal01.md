# CPU preflight: `20261202cal01` (Track B, calibration only)

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded CPU preparation and lead-only launch prerequisites; preserved the executor's pre-publication HOLD below. Final disposition is in the independent review. |

**HOLD — prepared, not authorized or submitted.** The exact r20 verifier did not close; its replay-diagnostic and historical fixture failures require lead disposition and the closure review before the live command. This is the independent R8-style clock measurement for `dense_te_cp2_s4096_pp4_det`, not a lane decision, clean screen, acceptance run or spending release. Do not substitute an ordinary late-peer job. Ticket 05 Criterion 7 is open.

## What the local preflight established

- `submit_late_peer.py --calibration-only --plan-only` printed 339,036 bytes, SHA-256 `a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842`. This is the hash of **CLI stdout**, not the digest to insert in the owner's release receipt. `--plan-only` returns before the platform imports; it does not claim the marker. The three reserved local paths (`plan_path`, `receipt_path`, `local_report`) did not exist. Cloud availability and live admission were not checked.
- The plan binds `purpose=native-late-peer-calibration`, run `cc26b659885e5b75801a487f89239900`, `registered_policy_eligible=false`. `verify_design(plan, allow_calibration=True)` accepted; `verify_design(plan)` refused with `calibration-only plan is not eligible for policy`. The 48 forward slots cover four CP pairs `[0,1] [2,3] [4,5] [6,7]`, microbatch 0, invocation indices `1,3,5,7`. Steps 0–4 warm up, step 5 is undisturbed, step 6 has the 25 ms late peer and step 7 the sham. Both peers contribute: 12 endpoint observations per rank, 96 in all if complete. Liveness timeout 30 s, control tolerance 1.5 ms.
- Local input: frozen spec `tests/integration/megatron_fidelity/frozen_cases/late_peer_s4096_pp4_det.json` (`e9cf9cbfc621a81a3ae04e8836c1b3961d056ca37540d41966abd567bee7764f`); frozen training configuration `876741af4e4a07818cbe91ab01923a5b8c66d75b388f78d46abea9350a1750c5`. The released structural recipe is `target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json` in the **consolidation worktree's** task directory, `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`, job `exp-1128-163014-810934`, Succeeded, owner rc 0, source hashes unchanged, freeze released. `prepare()` compares any other copies found by `receipt_roots()`. No matched acceptance timings or peer operand store are needed. `20261126cp2s4096pp4detformal` is excluded by run identity.
- **Exact dataset: built and read back in scratch, NOT installed at the registered path.** The 32-layer BF16 TP1/PP4/CP2 job uses `--mock-data --tokenizer-type NullTokenizer`. No external model, corpus or tokenizer download. `8 train-iters × global batch 4 = 32` train samples, plus 4 valid and 4 test. The mere presence of the registered cache is insufficient: its existing train identities are for 8 and 60 samples. At inspection all four `cd7b1a02b1212f87fbddc0e807a8fc6a-MockGPTDataset-train-*` files were **absent**. The 8 valid/test files were already correct. Do not allocate to build indices or copy/rename a different identity. Use the pinned Megatron target `685fb8bd970185e9ac3283fe32a5d6667bf4b268`; do not pull code on allocation.
- All **1,845/1,845** source files rehashed and passed the actual worker readability/parent traversal check. The plan contains 1,653 target pins, 132 environment pins, and 60 worktree/evidence pins, including the 51 reader module paths. The pinned worker uses `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13), TE 2.20.2, cu130 Torch, CUDA compat and NVIDIA library directories from the released recipe. Generated worker settings include `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `OMP_NUM_THREADS=MKL_NUM_THREADS=8`, and unset `TORCH_NCCL_BLOCKING_WAIT`/`NCCL_BLOCKING_WAIT`. Preserve absolute paths and bytes of **both worktrees**, target, installed runtime and evidence through worker exit, release and offline extraction.
- Local SDK import check with sockets disabled: the exact `Task`, `ResourceConfig`, `RJob`, `get_rjob_client`, `spawn_tasks`, `RJobWorkers` imports resolved on Q (3.10.6, brainpp 2.8.6, Torch 2.1.0+cu121 on this launcher). No client constructed, credentials printed, job serialized for live admission, or GPU used. Paramiko deprecation and host environment warnings at SDK import were nonfatal. This check does not authenticate the personal principal.

## Exact CPU dataset preparation

`D=/data/ycfeng/tmp/codex-implement/6f3fd124-eb87-4913-8016-735642889f9e/r20`. Ran `cd "$D"; export WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer TARGET=/data/ycfeng/tmp/megatron-target-685fb8b; python3 -B prepare_exact.py build` and then `python3 -B prepare_exact.py readback`, both rc 0. Driver SHA-256 `a4300f75965f322eca3cb315fb6cb243b8adfc2766bde80d08443517697fb9e6`. `exact-inputs/{build,readback}.cmd` contain the expanded commands: P `capture_target_native.py --target-source "$TARGET" --output-directory "$DEST" --warmup-steps 5 --timing-mode off --prepare-only --prepare-cache-directory "$D/exact-inputs/cache" --device-capability 9 0` followed by the **unmodified calibration plan's full `arguments` array**. This uses the generic native dataset preparation path, not a named 15-step operand qualification and not `--late-peer-plan`. Logical rank 0/world 8, local CPU Gloo, no CUDA device/model training. The driver checked both exact helper calls and native target sample content/shape for **32 train + 4 valid + 4 test**; readback logged `Load … indices` for all 3 splits with no rebuild. Both `prepared.json` files have SHA-256 `acbd2c06b2ae8b29595ddbaa4e721c31d28c0b901f497338ded567924131141f`. The scratch cache has 12 validated files. **No external cache writes.**

The authorized cache owner must publish just the four missing train32 files from `$D/exact-inputs/cache` to the existing registered cache **without replacing existing content**, check worker readability and directory traversal, then verify all 12 file hashes there. `$D/exact-inputs/train32.sha256` hashes to `f4419e5ea6fdbeb0d7d3a49667696bad681f972eb0f19c5e213eb5cf16dbae3e`. `$D/exact-inputs/all.sha256` hashes to `6138d2b00cd871c52ad16bcdeb295f64448e890c0f2a14e67440e26d53429d51`. These manifests are relative to the cache, not the worktree. The prepare-only override is for CPU staging only; do not redirect the worker to private scratch.

## Lead-only command

Use the **personal host** launcher only after closure and the lead's one designated review (requested `xhigh`; record the actual effort). Use the established personal environment for `i-fengyicheng`. The access/secret environment variables must already be exported securely. Never dump the environment or use a group/default principal. Commands below are Bash; `--plan-only` is the offline preflight. **`--dry-run` queries the platform** and is not an offline substitute. This executor ran neither the platform dry run nor the submit command.

```bash
set -euo pipefail
WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer
H=$WB/tests/integration/megatron_fidelity
TARGET=/data/ycfeng/tmp/megatron-target-685fb8b
Q=/data/ycfeng/tmp/stepmind-env/bin/python
QV=/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages
M=20261202cal01
cd "$H"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' no_proxy='*' STEPMIND_BACKEND=rjob
export PINNED_MEGATRON="$TARGET" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/data/ycfeng/steptron:$TARGET:$H:$WB/megatron-sim-engine:$WB/tests/performance:$QV"
args=("$H/submit_late_peer.py" --spec "$H/frozen_cases/late_peer_s4096_pp4_det.json" --marker "$M" --calibration-only)
# Offline check; does not publish a plan in the task directory.
plan_line=$("$Q" -Bu "${args[@]}" --plan-only | sha256sum)
[[ "${plan_line%% *}" == a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842 ]] || { echo 'Calibration plan changed; stop for review.' >&2; exit 1; }
```

**Not part of preflight.** Only in the same shell, after the lead resolves the verification hold and accepts the closure review:

```bash
# Fail closed if the worker-path cache has not been published or changed.
D=/data/ycfeng/tmp/codex-implement/6f3fd124-eb87-4913-8016-735642889f9e/r20
CACHE=/data/ycfeng/tmp/megatron-core020-dense-te-cp2-s4096-pp4-det-cache
printf '%s  %s\n' 6138d2b00cd871c52ad16bcdeb295f64448e890c0f2a14e67440e26d53429d51 "$D/exact-inputs/all.sha256" | sha256sum -c -
(cd "$CACHE" && sha256sum --quiet -c "$D/exact-inputs/all.sha256")
: "${BRAINPP_ACCESS_KEY:?personal auth required}" "${BRAINPP_SECRET_KEY:?personal auth required}"
# Optional platform admission preview, also lead-only: "$Q" -Bu "${args[@]}" --dry-run
# Actual submission (one call, no --execute flag); keep the owner running through release.
"$Q" -Bu "${args[@]}"
```

**Live prerequisites (not certified by CPU checks).** Recheck that Track A released the shared quota and there is no competing task GPU job. The local `h800_1128f` owner log records success and stop; it is not a current cluster query. `submit_target_native_timing.execute` rehashes sources, calls `account_gpus` across worktree receipts, enforces the aggregate eight-GPU limit and node exclusions, then writes the local plan and submission exclusively. Require no admission blockers, the personal `codesign` charge, a single critical replica, **8 H800 on one node, 64 CPU, `mem_gb=256`, `preemptible=False`**. Preserve worker visibility of `/data/ycfeng`, the recipe's mounts and Nsight CUDA/NVTX profile/export support. The image is digest-pinned (`sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`). Check private worker scratch (`/tmp/cp-cc26b659`) and cloud free space for **eight** concurrent rank captures and sequential SQL exports; the short-case planning range in `LATE_PEER.md` is not a measured long-case allocation bound. Cloud output must not already exist: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261202cal01`. Cloud checks/reads belong on the authorized worker route. Never delete or overwrite a marker to get past these checks.

## How to interpret the resulting clocks

The v1 `clock_error_ns=1000` is **not a pass condition for collecting or retaining the independent calibration measurement**. It stays in the frozen spec and remains binding wherever `late_peer_rule` would draw a budget-dependent conclusion. There is no flag to bypass a provenance or structural refusal. `late_peer_profile.clock_evidence` / `measured_bounds` return the observed per-endpoint same-device, host/GPU and isolation bounds where justified, without clipping to 1,000 ns. The private stream sampler issues `cuda._sleep(1)` markers; an independent stream fence, training/held-out markers and RAW brackets support those bounds. `device_observation` and `interval_decision` still refuse over-budget conclusions. The calibration purpose itself bars even a perfectly resolved witness from price, regime, or policy admission. **Do not change the JSON now.** 250,000 ns is provisional, not an observation; a missing bound is unknown, not zero.

Require a Succeeded, released owner receipt with unchanged pins, locally sealed inventory, and original `.nsys-rep`, SQL, child JSON/text trace and PID-specific NCCL logs for all 8 ranks. The three local files will have stem `target_dense_te_cp2_s4096_pp4_det_late_peer_{plan,submission,profiles}_20261202cal01.json`. From the pinned reader, on CPU, after an intact authorized copy is available, use `report_late_peer.py --plan "$PLAN" --profiles "$LOCAL_COPY" --output "$NEW_WITNESS"` and `report_late_peer.py --recompute "$NEW_WITNESS"` with P. Inspect every rank/slot for ownership, coverage, held-out residuals, same-device, host/GPU and cross-rank error or recorded refusal. Keep the raw evidence and the refusal inventory. Only a reviewed measurement can justify a separately versioned cap compatible with `4*error < tolerance < delay`. New, independent formal late-peer and matched native/replay clean captures remain necessary for Criterion 7. Later A+B+C integration must reconcile the actual Track A caller (F031).
