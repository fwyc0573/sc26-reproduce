# CPU preflight: calibration 20261203cal02

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Prepared the reviewed I005 successor with unchanged workload/resources, exact old input identity and a fresh marker; no measured clock acceptance is claimed. |

## Decision

**CPU/CODE READY**, following `review_calibration_runtime_resolution_2026-12-03.md` (`dffade09`, no_findings). P's three affected tests pass in 0.54 s; independent Q's three pass in 0.60 s using the previously installed pytest path. Actual CPU single/dual-runtime probes resolve Torch's CUDA-13 symbols. This is not GPU stream/Nsight/calibration validation.

The failed `20261202cal01` remains unchanged and failed. Its exact job/replica/owner are terminal; all 1,845 original source hashes were verified before the repair. The fresh marker is **`20261203cal02`**, run **`17e280b63d2d5480aae695fe0cc3d12c`**. No duplicate of the failed marker is created.

## Exact plan/input checks

Plan-only command, with the same Q interpreter and explicit pinned-target/integration/simulator/pytest paths as the existing launcher:

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -Bu \
  /data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer/tests/integration/megatron_fidelity/submit_late_peer.py \
  --spec /data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer/tests/integration/megatron_fidelity/frozen_cases/late_peer_s4096_pp4_det.json \
  --marker 20261203cal02 --calibration-only --plan-only
```

Expected and actual: exactly **339,036 bytes**, stdout SHA-256 **`07124e1aa438878895ef33c74f00ed8aec615a0243e0e1d932e927f5682ce39c`**. This is stdout identity, not the future owner plan-file digest. Private plan/check receipt: `/data/ycfeng/tmp/calibration_20261203cal02/{plan-only.json,preflight.json}`.

Comparison to the original plan verifies identical workload arguments, spec, 48 trials, warmup/step counts, attention environment, purpose, calibration-only eligibility, eight H800, CPU64, memory250GiB, pinned image and nonpreemptible intent. Of 1,845 source entries, only `late_peer_native.py` has changed, to the reviewed resolver hash `be7c05949c09cb84c4e4c6dd33d5e8f0d05f47acf79695f02caa109a4831d91f`. All current hashes match the new plan. No measured rule/clock version or approval registry was changed.

The registered native 32/4/4 inputs are reused. All **12/12** cache file sizes/hashes match the independently validated registered-input receipt; no preparation was rerun and no cache file changed.

### Retained prerequisite exceptions

- A first concurrency guard expected zero C-worktree pins and refused. Inspection shows exactly **one immutable historical C receipt**, not C integration code:
  `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp2_s4096_pp4_det_exchanges_submission_20261126cp2s4096pp4detinputs.json`, SHA-256 `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`. C consolidation may not alter this file. Every other B pin must likewise remain frozen during execution.
- The former Codex-implementation request scratch directory is now absent; the cleanup cause is unknown and the lead did not delete it. Its old `all.sha256` therefore could not be read. The independent registered native-validation receipt remains intact at `/data/ycfeng/tmp/calibration_cpu_inputs_20261203/validation-registered.json`. Reconstructing the twelve standard checksum lines from that retained evidence yielded **byte-identical** original manifest content: 1,646 bytes, SHA-256 `6138d2b00cd871c52ad16bcdeb295f64448e890c0f2a14e67440e26d53429d51`, exactly matching the prior independent receipt/publication record. The reconstructed manifest is retained in the new scratch directory; `sha256sum --quiet -c` passes. This does not recreate or claim availability of other old scratch logs.

## Remaining live gates

Before submission, the lead must verify current serial task commitments and local NFS identity, absence of the fresh local/cloud marker, and readable unchanged prepared inputs. Use the existing local personal StepMind Python submitter only; keep the owner alive through terminal release. Queue capacity does not authorize resource reduction or a duplicate submission. Preserve the one C receipt while integrating unrelated C code.

After submission, verify exact creator/resources/source mount, worker and business evidence, terminal exit/release, and genuine measurements. Criterion 7, clock-v2 and spending approval remain open regardless of this CPU preflight.
