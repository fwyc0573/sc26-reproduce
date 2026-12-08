# Ticket 09: Dense rank 0, repetition 0 four-mode diagnostic preparation

| Date | Modification History |
| --- | --- |
| 2026-12-08 | Recorded three independent live admissions and distinct Dense nodes. |
| 2026-12-08 | Recorded the three comparable rank-specific Dense control budgets. |
| 2026-12-08 | Prepared and SDK-serialized three remaining rank controls with zero new allocations. |
| 2026-12-08 | Independently verified all four modes and the terminal resource record. |
| 2026-12-08 | Verified the single-attempt constraint and exact historical source-set difference after review. |
| 2026-12-08 | Reopened the source-bound plan, inputs, prior measured fit and two dry-run receipts. |

The frozen executor prepared `off`, `on`, `nvtx`, `on_nvtx`, 15 steps per mode. This is a proposal for **one** rank and repetition. No platform submission or budget registration took place. The plan, proposed cap and individual evidence files carry marker `20261208host1modes0`.

| Check | Expectation and observation | Result |
| --- | --- | --- |
| Source and workload | 1,773 pins, canonical plan `16aba07b60347c526982976ce1d3dfc8a35a1a366cc7661445a112d14910952b`, 60 native pipeline inputs, initialization metadata and native business SHA matched. Four mode verdicts would require 3, 3, 4, 4 originals, including two native profiles. | PASS (preparation) |
| Destinations and authorization | Five local destinations and exclusive personal cloud directory vacant at inspection; real gate refused an unregistered budget. | PASS (expected refusal) |
| SDK and final mount | Local Python 3.10.6 StepMind config and controller interception serialized the frozen image, 1 H800, 8 CPU, 128000 MiB, NFS `100.96.128.195:/data/ycfeng:/data/ycfeng` and cloud volume. Preview requested aggregate 2/8 task GPUs at that instant. No job was created. | PASS (dry runs) |
| Measured basis | Prior independent two-mode fits: 1,544–1,955 container seconds. Rank 0: 1,955 s, 25,992,722 bytes. Twice that rank's two-mode result is **3,910 s / 51,985,444 bytes**, a planning estimate only. `off`/`nvtx` have no comparable cold measurements. | Four-mode runtime and size unmeasured |

Commands executed on the local host (exclusive paths; do not overwrite or repeat the recorded run). The launcher uses `/data/ycfeng/tmp/stepmind-env/bin/python` with the frozen executor and personal SDK environment:

```bash
S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT
L=$S/fit-executor/launch.bash
E=$S/strict-r0/execution
B=$S/dense-modes-r0
bash "$L" "$E/dense_rep_preparation.py"
bash "$L" "$B/check.py"
bash "$L" "$B/sdk.py"
bash "$L" "$B/mount.py"
```

The proposed cap is 105 GPU-min, 840 CPU-core-min, 16 GiB across the exclusive directory, one attempt. A fresh live admission and the new four-mode spending decision are required. A successful run would supply one observed duration; it cannot establish 16 conservative per-unit bounds or the matched native numerical gates. Machine results: `validation_2026-12-08_phase_m/20261208host1modes0_rank0_rep0_{local,sdk,mount}.json`.

Post-review: `PYTHONPATH="$F/tests/integration/megatron_fidelity" python3 -B "$B/decision-check.py"` (with `T` exported to the delivery task directory, `F` the frozen executor). An in-memory one-attempt policy rejected attempt 1 while the production registry remained unmodified. Reopened qualification SHA, listed all file-set differences (10 added, 3 removed, all 1,763 common hashes equal), checked `fake` residual policy is absent and `fresh_qualification_release_asserted=false`. Full evidence in `validation_2026-12-08_phase_m/20261208host1modes0_rank0_rep0_budget_checks.json`.

## Authorized execution

At 2026-12-08T13:18:35.879667+00:00 the independent watcher observed Running, `exp-1208-211810-497309` / UID `fc8c1579-9e65-4b69-bcc3-c50ab3357647`. `phase_m_allocation_measurement_dense_20261208host1modes0_rank0_rep0_start.json` binds SDK, owner and physical placement. Rebuilt complete plan equal; five destinations vacant; qualification/native/audit and 60 pipeline sizes matched; attempt 1 refused. Whole exclusive cloud marker monitoring and owner remained attached. Platform and worker H800, 8 CPU, 128000 MiB, personal owner and NFS matched. Terminal and original-readback criteria remain pending. Source: `/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-fit-release`; owner Python 3.10.6, worker 3.12.13. Exact commands (run once in order):

```bash
B=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-modes-r0/execution
L=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/fit-executor/launch.bash
bash "$L" "$B/register.py"
bash "$L" "$B/mount.py"
bash "$B/start.bash"
# Separate verifier, waiting for terminal receipts:
bash "$B/verify-after.bash"
```

## Released four-mode diagnostic

PASS for this rank and repetition. `exp-1208-211810-497309`, UID `fc8c1579-9e65-4b69-bcc3-c50ab3357647`: one H800, successful job and replica, owner/container exit 0 and no restarts. `bash "$B/verify-after.bash"` independently reopened 14 original files (two profiles), checked four full 15-step windows, each with 10 measured steps and 15 strict reductions. Final whole-directory size 51,511,259 bytes. Container 3,504 s (58.40 GPU-min; 467.2 CPU-core-min), scheduled to finish 3,525 s, worker 3,503.700 s, observed Running 3,500.421 s. The original journal partitions the worker interval with 0.885 s unassigned. All remained within the 105-minute / 16 GiB spending limit. See `phase_m_allocation_measurement_dense_20261208host1modes0_rank0_rep0_verified.json` for source identities, all mode predicates, clock definitions and original hashes. This is one observation, not a bound for 16 cells.

The untouched selectors defined before these profiles were opened matched 10/10 `nvtx` and 10/10 `on_nvtx` measured rank-zero samples. These tests do not register the candidate or establish the 5%/10% gates.

## Prospective controls for ranks 1–3

`Z=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-peer-modes`; `bash "$Z/env.bash" "$Z/prepare.py"`, `bash "$Z/env.bash" "$Z/proposal.py"`. Real `prepare_plan` and SDK serialization to a local controller interception only. Each new rep0 rank plan has 1,773 pins, original initial-state identity, historical native business digest, matching audit JSON and 60 pipeline operands over 15 steps. Under the working-tree relocation, precisely two host-only sources changed from the prior strict plan: the admission timer/receipt classifier and GPU accounting; the six residual selector source digests match. No changes to the role-based four-mode sequence. Per-rank source and destination records, exact canonical/file hashes, CPU/memory, local NFS, company image and one-H800 template are in `phase_m_dense_20261208_peer_mode_proposal.json`. Three independent budgets proposed: 105 minutes, 840 CPU-core-min, 16 GiB and one attempt per rank. No conservative bound. No concurrent use with the eight-H800 Qwen diagnostic.

## Three peer budgets and review disposition

The rank-zero success milestone AGY review (420 s) and rank 1–3 spending AGY review (440 s), both Gemini 4 Carbon Medium, exited 124 with empty stdout and `error: interrupted`. Neither supplied an independent verdict; neither was resubmitted. The executor reopened rank zero’s bound 14 originals inventory and both prospective 10/10 selector results, checked three different marker/plan/file identities and all 1,773 source hashes per rank, confirmed 60 input rows per rank, and checked native and wrapped `require_admission` immediately before reservation under the same repository lock. Each plan has one H800, eight CPUs, 128000 MiB, 105 running minutes and 16 GiB across the whole directory. The three source/plan/approval pairs and exact local controls are in `phase_m_dense_20261208_peer_mode_decision.json`.

Host check: `bash /data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-peer-modes/env.bash /data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-peer-modes/registered-check.py` on the personal StepMind CPU environment. All three actual registrations returned their own approval SHA, exact limits and an explicit refusal of attempt 1. This is admission evidence only, not a terminal result. Subsequent under-lock checks require live Qwen terminal identity, peer placement, node exclusion, output vacancy and a live independent watcher. The two per-rank prospective profiles must be compared without changing the selector.

At independent first Running observations, rank 1 `exp-1208-223027-906984` ran on `gpu-h800-0390`, rank 2 `exp-1208-223247-937018` on `gpu-h800-0195`, rank 3 `exp-1208-223502-861920` on `gpu-h800-0550`. Exact UID, replica, image, local NFS, resources, input checks, refusal of attempt 1 and under-lock task accounting are in the three `phase_m_allocation_measurement_dense_20261208pctrl*_start.json` snapshots. Active owner and monitor remain independent per unit; terminal validation and the two frozen selectors per rank are pending.
