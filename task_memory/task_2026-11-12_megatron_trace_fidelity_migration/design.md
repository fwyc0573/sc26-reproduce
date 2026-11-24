# Design notes

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | First version: the overlap trace contract between the capture and the simulator, and what milestone 2b therefore has to build. |

## Overlap trace contract: capture to simulator

Read from source on 2026-11-21 at `69168d7`, to fix the acceptance criteria for the `dense_overlap` Q6 work (milestone 2b) before the GPU evidence arrives.

### What the capture emits

`megatron/profiler/core020_capture.py` publishes one `ddp_grad_comm` sub-operation per DDP bucket reduction, with these fields (`CoarseCapture._overlap_gradient_buckets` and `CoarseCapture._emit_finished_gradient_buckets`):

| Field | Meaning |
| --- | --- |
| `comm_uid` | unique per bucket reduction (`ddpcomm-<hex>`) |
| `trigger_cmd_uid` | the `cmd_uid` of the command in scope when the reduction was launched, normally a `backward_step` |
| `buffer_id`, `bucket_id` | DDP buffer and bucket identity |
| `bucket_numel`, `bucket_numel_unpadded`, `grad_dtype` | payload for the communication backend |
| `group_ranks`, `data_parallel_world_size` | the actual participating ranks |
| `launch_timestamp_ms`, `completion_observed_timestamp_ms`, `duration` | observed asynchronous launch and completion |
| `timing_domain`, `metadata_only` | `metadata_only` under the fake scaling mode, `actual` in native runs (lines 309–310) |

### What the simulator requires

`megatron-sim-engine/src/core/simu_engine.py` already implements the consuming side; nothing new is needed there for the baseline overlap path:

- `TimelinesManager._apply_trace_overlap_policy` accepts `OverlapConfig(mode=...)` of `auto`, `on` or `off`, and **raises** when overlap metadata is present and the mode is `off`.
- `TimelinesManager._add_trace_driven_async_ddp_overlap_comm` is the MODE_SIMULATE path. Without slowdown it: requires `metadata_only` true; computes `launch_offset_ms = launch_timestamp_ms - trigger recorded start`; rejects a negative offset beyond −0.05 ms and an offset past the trigger's duration beyond +0.05 ms; places the comm at `trigger.join_time + launch_offset_ms`, but not earlier than this rank's previous asynchronous comm finish (`async_ddp_comm_available_by_rank`, so same-rank bucket reductions serialize); and takes the duration from the communication backend, not from the trace.
- The MODE_PROFILE replay path (`TimelinesManager._get_profile_recorded_start_ms` and `TimelinesManager._replay_profile_no_pipelining`) instead uses the recorded `launch_timestamp_ms` and `completion_observed_timestamp_ms` and requires `timing_domain == "actual"`.
- With slowdown enabled, `TimelinesManager._initialize_slowdown_runtime` requires `trigger_cmd_uid` on every overlay record and a `backward_kernel_blueprints` entry for each trigger `cmd_uid`.

The two sides therefore already agree field for field. The fake matrix supplies the `metadata_only` records that MODE_SIMULATE needs, and the native timing run supplies the `actual` records; `submit_target_native_timing.py` already requires `ddp_grad_comm_timing_domain == "actual"`.

### What milestone 2b has to do

1. `tests/integration/megatron_fidelity/simulate_trace_step.py::simulate` forces `OverlapConfig(mode="off")`. Because the engine raises when overlap metadata is present under `off`, the harness currently cannot simulate an overlap trace at all. The mode has to follow the case being simulated.
2. The Q6 comparison (`target_dense_q6.py`, `analyze_target_dense_q6.py`) is already case-parameterized through the registry, so `dense_overlap` enters it by case name. What it does not yet do is compare overlap structure: per-rank bucket counts, launch offsets inside the triggering backward, same-rank serialization, and the share of each bucket reduction hidden behind compute.
3. The per-rank bucket asymmetry is native behaviour and must not be averaged away. `megatron/core/distributed/distributed_data_parallel.py:176` disables bucketing when `pp_rank > 0`, so the measured Dense case has 65 buckets on ranks 0–1 and a single 3,431,800,832-element bucket on ranks 2–3. A non-first pipeline stage has one whole-stage gradient collective and no bucket-level overlap.

### Slowdown is a separate, currently unsatisfiable input

`megatron-sim-engine/src/extensions/slowdown_predictor.py` loads `manifest.json`, `kernel_features.json` and `backward_kernel_blueprints.json` from an assets directory. The only such directories in the repository are `SC26-AE/evidence/gpt175b/task3_fresh/slowdown_assets` and `SC26-AE/evidence/qwen3_a30b/task3_fresh/slowdown_assets`. Their blueprints are keyed by the `cmd_uid`s of those two models, so the small four-rank `dense_overlap` case has no blueprint and `_initialize_slowdown_runtime` would raise.

Consequence: the first overlap acceptance runs with slowdown disabled, which is what `plan.md` already allows — missing or unqualified slowdown artifacts affect overlap acceptance, not the baseline overlap measurement. Collecting slowdown assets for the measured case is separate work and needs its own resource decision; do not fabricate assets to make the path run.

## What `expert_replicas_overlap` still needs

Read from source on 2026-11-21 at `07d4fe6`, to size the Qwen overlap slice before the Dense chain finishes. Codex reported that the case "is not ready by registry data alone"; these are the exact places, with what each one actually needs.

**Already ready — the native capture path.** `capture_target_native.py` resolves the case through `NATIVE_WORK_AUDITS[args.num_experts]` and forwards `overlap_case`, and `target_qwen_work_audit.py::NativeQwenWorkAudit` accepts and validates it (lines 24–47: it checks the resolved arguments against the case's `overlap_grad_reduce` and `ddp_bucket_size`, and publishes `case`/`overlap_grad_reduce` in the report). `prepare_target_overlap_cpu.py --case expert_replicas_overlap` already passes on HOST at world 8 with one `--overlap-grad-reduce` and `--ddp-bucket-size 40000000`, and `submit_target_overlap_operands.py` already sizes the case at 8 H800. So the 8-H800 Qwen overlap operand capture needs no new code.

**Gap 1 — matrix routing is ordered wrongly.** In `target_dense_timing_matrix.py` the per-row branch tests `if case.overlap_grad_reduce:` before `elif case.family != "dense":`, so a Qwen overlap case is routed to `target_dense_fake_work.py`. The family has to be decided first. The downstream entry point is already registry-driven: `target_qwen_fake_work.py` accepts `--case` for every Qwen-family case in the registry, which includes `expert_replicas_overlap`, and only needs the overlap arguments passed through.

**Gap 2 — the Qwen operand qualifier has a literal case list.** `qualify_target_qwen_operands.py::main` declares `choices=("expert_replicas", "tensor_parallel")`. Besides admitting the new name, it needs the overlap-specific reconstruction the Dense qualifier gained: the per-bucket layout binding and the scalar schedule that the overlap replay path requires.

**Gap 3 — CPU readiness is pinned to one case.** `prepare_target_dense_overlap_timing_cpu.py::prepare` asserts `case.name == "dense_overlap"`, and its probes are the Dense gradient-bucket and Dense replay fixtures. Qwen needs the equivalent probes over the Qwen replay path.

**Classification note.** All three gaps are caller-side branches keyed on `overlap_grad_reduce` alone, when the real classification is family plus overlap. Adding `expert_replicas_overlap` should cost one registry entry, not three caller edits; the overlap work should move that decision into the registry or a table so the next case is a data change. The already-correct example is `target_qwen_fake_work.py`, whose `--case` choices are derived from the registry by family.
