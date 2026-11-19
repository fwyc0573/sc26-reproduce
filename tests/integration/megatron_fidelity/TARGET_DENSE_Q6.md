# Target Dense Q6 analysis

The shared case registry now also drives Qwen timing matrices, native references,
attribution and eight-rank simulation assembly. See `TARGET_TIMING_CASES.md` for
the Qwen entries, unknown-residual qualification rule and lead-owned dry-runs.
Dense formal2 commands, protocol, arithmetic and residual policy remain intact.

This executor reproduces the old formal Dense active-compute and complete-step
comparison on target captures. It does not modify the simulator, capture sources,
thresholds, scaling, or any existing receipt. It allocates no GPU.

## Quantities and verdicts

- Compute: fake `on_nvtx` GPU-active union versus native `dw` GPU-active union,
  independently for total, forward, backward, and optimizer, on every rank and
  repetition, with a 5% limit.
- Step: `event_on` simulation versus the maximum corresponding `ac` trace-off
  rank completion, with a 10% limit. Fake repetition/sample pair with the same
  native repetition/sample.
- A verdict uses each ten-sample within-repetition median. All individual sample
  errors and min/max/range remain visible. The median of three repetition
  medians and its min/max/range are descriptive only, never a substitute verdict.
- Relative error is undefined at actual zero; that cell cannot pass.
- `nvtx` versus `on_nvtx` active time and `on` CMD event elapsed versus active
  time are explanatory only. `active_on_nvtx` and `event_on_nvtx` simulations
  are diagnostic only. No Nsight host stall or other sample is trimmed.

Phase membership is shared directly with `analyze_old_dense_native_controls`:

| Phase | Operations |
| --- | --- |
| forward | get_batch, forward_step, loss_func |
| backward | backward_step, dp_allreduce, ep_allreduce, tp_allreduce, finalize_model_grads |
| optimizer | optimizer_step |

Total uses the complete-step interval union independently, not summed phase
medians. Communications and replay I/O retain their existing provenance-based
separation. Simulator stage schedules come from rank `2 * stage`, after checking
same-stage rank signatures; all four sample traces pass through
`rebase_step_trace`. The simulator remains PP2/TP1/EP1, four ranks, four
microbatches, H800_SXM, analytical NCCL, overlap off.

## Native residual qualification

The generic analyzer now retains enclosing NVTX ranges on the actual launch
thread for unknown activities, plus complete-step boundaries and thread identity.
The target analyzer opts into `target_dense_residuals.explain_native`; legacy
callers keep their zero-unknown qualification behavior.

The native allowance uses activity kind, enclosing ATen/NVTX scopes, main-thread
launch provenance, forward/optimizer boundaries, source-established call order,
and exact per-group counts. Kernel names are never inspected. GPU execution may
outlive the host scope; ownership follows launch provenance, not clipping.

| Native group | Exact count per sample |
| --- | --- |
| token initialization | 1 kernel before forward, inside zeros/zero_/fill_ |
| token accumulation | 4 kernels, one add_ after each forward |
| loss reporting | 0 kernels on ranks 0/1; ordered cat/sum/div on ranks 2/3 |
| rerun decision | constructor/read, 2 memcpy before optimizer |
| samples seen | constructor/read, 2 memcpy before optimizer |
| observer norm | one scalar read, 1 memcpy after optimizer |
| update success | constructor/read, 2 memcpy after optimizer |
| norm statistic | read/constructor/read/read, 4 memcpy after optimizer |

This is exactly 5 kernels + 11 memcpy on ranks 0/1, and 8 kernels + 11 memcpy on
ranks 2/3. Every group must match its counts. Missing, extra, misplaced,
wrong-thread, or unprovenanced activities remain unqualified. Every residual
group records count, activity-kind counts, summed GPU time, interval union, and
full launch evidence. Residual time is never added to phases or compute total.

Sources and historical evidence are the residual table in
`test_report_2026-11-19_target_native_attribution.md`, the `zzau`/`zzbe` JSONs,
and, if present, the `dm` JSON. The historical capture also has 20 batch copies,
8 late loss-scale kernels on the last stage, and a second observer norm read;
these are not allowances in the corrected `dw` capture.

## Fake residuals: separate evidence, fail closed

Native counts are **not** applied to fake captures. Without an independent fake
policy, a fake capture with any out-of-CMD activity stays unqualified. Its full
launch-thread provenance, counts, and GPU time are retained in
`unexplained_by_provenance` and `unexplained_activities`, so investigation does
not require discarding or moving work into a neighboring CMD.

If fake residuals are present, the lead must establish their fake source paths
and exact counts from these outputs and supply `--fake-residual-policy` to a
fresh analysis marker. Example schema (illustrative counts/source, **not an
approved policy**):

```json
{
  "capture_kind": "fake",
  "evidence": "path and explanation of independently inspected fake capture/source evidence",
  "source_sha256": {"/absolute/source/path.py": "source-sha256"},
  "groups": [{
    "group": "independently_identified_fake_group",
    "source": "source/path.py:line and call-site explanation",
    "counts_by_rank": {
      "0": {"kernel": 1}, "1": {"kernel": 1},
      "2": {"kernel": 1}, "3": {"kernel": 1}
    },
    "selector": {
      "activity": "kernel",
      "required_ranges": ["aten::zeros", "aten::zero_", "aten::fill_"],
      "position": "before_forward"
    }
  }]
}
```

Positions are `before_forward`, `before_optimizer`, `after_optimizer`, or `step`.
Ambiguous selectors, incorrect exact counts, unbound/changed sources, or absent
provenance fail qualification. Policies do not create CMD names or change the
simulator. Active conversion refuses unqualified steps and reports NOT_RUN for
the entire affected diagnostic repetition, rather than using a partial median.
Simulator refusals retain logs, inputs, successful sample outputs, and exact
failure records; incomplete windows never receive a passing verdict.

## CPU launcher (lead executor only)

Load the established personal StepMind environment; use its Python interpreter
and `STEPMIND_BACKEND=rjob`. Commands below are intended for the lead executor,
not evidence that this implementation session ran a platform dry-run.

```sh
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --kind native --marker 20261119nativeq6 --dry-run
"$STEPMIND_PYTHON" -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --kind formal --marker 20261119formalq6 --dry-run
```

Invoke with absolute script paths if the environment setup changes the cwd.
After reviewing a successful dry-run, omit `--dry-run` under the lead's existing
submission authorization. Use a fresh marker for every actual attempt; existing
local evidence is never overwritten. Formal submission refuses until all four
rank receipts are terminal, released, successful, correct-rank, and
source-unchanged. Native `dw` must also be terminal, released, and successful.

Resources are one 4-CPU/64-GB/0-GPU worker, no H800 tag, the exact company image
digest used by `dl`, local `/data/ycfeng` NFS, and the dynamic personal cloud mount
`juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp`. Serialized CPU/GPU
and replica counts are checked before submission. All exports, projections,
traces, schedules, simulation logs, timelines, and JSON/Markdown comparisons are
written only into a new `target_dense_q6_<marker>` personal cloud directory.

The launcher binds the analysis/import dependency closure, simulator sources and
configuration, native residual sources, prerequisite receipts, matrix, and
evidence by SHA256. Its worker command also binds the exact newly written job
plan bytes. Worker sources must be world-readable and directories traversable.
The submitter waits for terminal completion and then independently checks the
personal creator, image/NFS/cloud mounts, zero GPU resources, one terminal
unrestarted container, owner/container exit consistency, unchanged plan/sources,
and successful analysis publication before releasing the new receipt's freeze.
Release failures keep `freeze_released=false` and retain their evidence.

At implementation time the pre-existing `dw` and `dl` submission receipts have
mode 0600. The launcher therefore refuses their world-readable-source guard.
They were not changed. The lead must authorize/perform permission correction
for those two exact files before a real native dry-run/submission.

## Outputs and local preview

Each job writes `analysis.json` and `analysis.md` in its new cloud output root,
and a new `target_dense_q6_analysis_<marker>.json` in the task directory. The
launcher separately creates new plan/submission JSONs in that directory. JSON
contains source/input hashes, complete per-rank/per-sample residual attribution,
48 compute verdict cells, 96 explanatory comparison cells, 90 sample simulation
records when all diagnostic conversions qualify, and descriptive medians with
spreads. Markdown follows the old report's compute/step table layout, but keeps
all repetition verdicts separate.

Local preview needs no cloud access or platform operations:

```sh
TMPDIR=/data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb CUDA_VISIBLE_DEVICES= /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/analyze_target_dense_q6.py --kind preview --partial-formal --output-directory /data/ycfeng/tmp/codex-implement/b538918a-dc60-4670-8a65-eb99861681eb/preview-new-marker
```

It verifies the staged manifest, all native `ac` rank-report hashes and maximum
rank completions, and runs all ten `zzdj` samples against native repetition 0.
It retains `dl` as explicitly unqualified diagnostic compute evidence. If all
four formal repetition-0 `on` directories are present locally, it additionally
runs a separately labelled partial preview; otherwise it records NOT_RUN.
Neither preview can establish formal Q6 acceptance.
