# Strict Dense Reduction Replay Prerequisites

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Verified exact local-plus-remote reduction replay, native capture boundary selection, full-state comparison rejection and five-command dry-run. |
| 2026-11-12 | Verified completed native capture and fake rank0 two-step local/reduced operands and full numerical state equality; other ranks remain running/pending. |
| 2026-11-13 | Verified all four fake ranks, all32 collectives and8/8 rank-steps; platform/replica Succeeded and container/launcher exit0. |

## Problem and implementation

Previously verified local pre-DP gradients and scaling are insufficient for native optimizer/model state equality. Native post-reduction tensors alone cannot reconstruct true remote inputs independently. This experiment captures actual scaled DP operands, shared-embedding operands after DP, and model-parallel scalar MAX/SUM inputs and reduced-output identities. It filters by actual process-group identity, excluding loss-reporting scalar reductions. Real arithmetic remains unchanged.

Fake replay first compares the entire actual local input tensor with its corresponding native operand. If it differs, replay refuses before modifying that tensor. With equal local work it adds the actual remote input for SUM, or applies MAX, and checks the result against the native output fingerprint. It never copies a saved reduced tensor or scales an input to force equality. DP, shared-embedding and optimizer scalar replay execute at the existing actual call sites; transfer/reduction work is explicitly marked with the existing scaling_replay_io scope.

The experiment is restricted to the approved Dense TP1/PP2/DP2 topology with overlap off and two-member groups. It does not qualify Qwen, larger groups, overlap, capture perturbation, or timing. Full-state comparison requires complete rank/step work, batches, pipeline tensors, pre-DP/post-DP/pre-optimizer gradients, optimizer scalar behavior, FP32 main weights and Adam state, model weights, scheduler state, and every strict reduction. Successful exits or matching final gradients alone cannot qualify it.

## CPU verification

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_dense_reduction_replay.py tests/unit_tests/profiler/test_dense_state_comparison.py tests/unit_tests/profiler/test_dense_capture_steps.py tests/unit_tests/performance/test_active_compute_trace.py tests/unit_tests/profiler/test_cmd_trace_controls.py
python3 tests/integration/megatron_fidelity/run_old_dense_reduction_replay.py --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_reduction_inputs_1112a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_reduction_inputs_1112a.json --dry-run
```

Python3.12.13/Torch2.11.0+cu130/pytest8.3.5:50/50 PASS in2.37s. Checks cover SUM/MAX with both ranks, rejection of wrong local work before mutation, wrong collective/order, unconsumed collectives, evidence overwrite, wrong remote operand, actual native hook selection of DP/DP-with-CP/shared gradients and model scalars, exclusion of loss scalars, and full-state mismatch/incomplete-replay rejection. Python3.10.6 AST/dry-run:PASS for one four-process native command plus four sequential fake rank commands, two steps, loss scale128, trace off, exact pipeline replay and optimizer-state fingerprints. Official Torch2.1.2 distributed source confirms get_process_group_ranks exists; selected source excerpt:/data/ycfeng/tmp/megatron-torch212-process-group-ranks.txt.

## GPU expectations and limits

Use four H800/codesign GPUs with the qualified company image and its /opt/conda/envs/megatron_env/bin/python3.9.18/Torch2.1.2+cu121. Capture native first, then replay fake ranks0/1/2/3 in order on one GPU so existing shared-weight cache dependencies are met. This allocation is required by native PP2/DP2. The other original native state job remains separate; combined task commitment is at most8GPUs.

Expected each native/fake step:4F/4B, one optimizer, finite successful update. Expected captured reduction sequence:DP SUM, shared-embedding SUM, optimizer nonfinite MAX, model norm SUM; all logical groups have two members. Every local operand and reduced output must match, and complete optimizer/model/scheduler state must be exact on every rank and both steps. Large operand files remain in the personal cloud directory; only selected metrics/paths stay locally. Tensor copies and replay reductions perturb execution, so no elapsed-time acceptance is claimed. GPU submission:exp-1112-230128-180401 at23:01:28HKT, source91555b9,4H800/codesign, launcher25334. Personal creator/charged group/local NFS verified; native initialization observed in cloud log. Original capture exp-1112-224742-549175 completed Succeeded/exit0; current commitment4GPUs. Strict native capture and fake rank0 completed; fake ranks1/2/3 and the all-rank state verdict remain pending. Exact start record:old_dense_reduction_inputs_1112a_start.json.


## Observed first fake-rank result

Native four-rank capture returned0 with two finite steps. Fake rank0 returned0 and produced its full audit plus completed reduction_replay.json; the job then started fake rank1. Comparing the actual retained native/fake/replay artifacts through the unchanged `compare_dense_state.compare_state` gives **rank0,2/2 steps exact**. Every step matches4F/4B, batch/pipeline identities, pre-DP/post-DP/optimizer-input gradients, FP32 main weights and Adam state, model weights, scheduler state and required optimizer scalars. Successful finite update checks pass.

All eight strict rank0 collectives pass full local operand equality before mutation and reduced-output fingerprint checks: DP SUM on[0,1], shared-embedding SUM on[0,2], optimizer nonfinite MAX on[0,2], model norm SUM on[0,2], repeated for both steps. The code adds actual remote inputs; it does not copy native reduced gradients.

| Step | Native norm | Fake norm | Absolute error | Relative error | Full numerical state |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 588.0741077874454 | 588.0741077874454 | 0 | 0 | PASS |
| 1 | 587.8770332731157 | 587.8770332731157 | 0 | 0 | PASS |

Selected result: `old_dense_reduction_rank0_state_result.json`. Large operands and full audits remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_reduction_inputs_1112a/`; exact compared inputs are native_audit/rank0.json, fake_rank0_audit/rank0.json and fake_rank0_audit/reduction_replay.json. The personal-cloud JSON inputs were read through55s/MemoryMax30G SSH scope into `/data/ycfeng/tmp/megatron-first-fake-state-inputs.json`, then checked with Python3.12.13 on the CPU host using:

```bash
TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python - <<'PY_CHECK'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('tests/integration/megatron_fidelity').resolve()))
from compare_dense_state import compare_state
inputs = json.loads(Path('/data/ycfeng/tmp/megatron-first-fake-state-inputs.json').read_text())
result = compare_state(inputs['native'], inputs['fake'], inputs['replay'])
print(json.dumps(result, indent=2))
PY_CHECK
```

This first-rank result establishes exact numerical qualification only for Dense TP1/PP2/DP2, overlap off, rank0 and these two steps. It does not substitute for ranks1/2/3, the formal5/10/3 timing matrix, Qwen, overlap, target migration or A-stage accuracy. The native measurement launcher26624 waits for the all-rank successful state verdict and released containers before submitting its four-GPU controls; no native measurement RJob has been submitted yet.

## Additional ranks verified on November 13

The existing strict job completed fake ranks1 and2 with returncode0. Bounded personal-cloud reads retained their exact native/fake/replay JSON inputs in `/data/ycfeng/tmp/megatron-next-fake-state-inputs.json`. The unchanged `compare_dense_state.compare_state` reported all thirteen required checks true on both steps for both ranks: forward/backward counts, batches, pipeline, pre-DP/post-DP/pre-optimizer gradients, full optimizer/model/scheduler state, optimizer scalar behavior, successful finite updates and strict collectives. Selected results: `old_dense_reduction_ranks1_2_state_result.json`.

Exact command: the Python3.12.13 comparator command from the first-rank check above, using the new input array and calling `compare_state(row['native'], row['fake'], row['replay'])` for ranks1 and2. Expected each result `exact=True`; actual2/2 ranks and4/4 rank-steps exact: **PASS**. The result covers Dense TP1/PP2/DP2 with overlap off and the retained two steps only. Total verified progress is6/8 rank-steps including rank0. Rank3 has completed its first optimizer step but no completed audit exists yet. Timing, Nsight perturbation, Qwen, overlap and migration remain unverified. The exact job remains Running, launcher25334/conditional launcher26624 remain alive; no duplicate submission was made.

## Final all-rank result on November 13

Strict job `exp-1112-230128-180401` completed with native plus fake ranks0/1/2/3 all returning0. The driver used the unchanged full-state comparator on each completed rank and reported `execution_completed=True`, `state_exact=True`: **4/4 ranks,8/8 rank-steps and104/104 required checks PASS**. All32 collective replays verified local inputs before mutation and reduced outputs afterward. For each rank and step, the native and fake gradient norms match588.0741077874454 /587.8770332731157, absolute and relative error0. FP32 main weights, Adam moments, model weights, scheduler and optimizer scalars all agree exactly.

Personal local Python inspection confirms platform and replica Succeeded on gpu-h800-0566, container Completed exit0/restart0, finished at2026-11-12T16:18:46Z (November13,00:18:46HKT). Launcher25334 exited0. Native measurement launcher26624 checked full state_exact and released containers, then submitted `exp-1113-001906-468817` with4H800/codesign at00:19:06HKT. It remains alive. There was no duplicate or overlapping state/timing submission.

Selected completed evidence: `old_dense_reduction_all_rank_state_result.json`, full driver report `old_dense_reduction_inputs_1112a.json`, submission and status JSONs. Large operands/full audits remain in the same personal cloud directory. Read commands are the bounded personal-cloud JSON query described above and `/data/ycfeng/tmp/megatron-inspect-strict-native-controls.py` with personal Python RJobClient initialized by the authoritative runbook. Complete numerical state equality is established for the retained two-step Dense overlap-off case only. Formal timing, profiler uncertainty, Qwen, overlap and target migration remain pending.
