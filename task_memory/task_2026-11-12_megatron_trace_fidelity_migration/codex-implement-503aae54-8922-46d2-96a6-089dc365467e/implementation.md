**Implemented.** Audited all 264 Markdown records present at final verification under `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/`. Corrected 196 citation locators in 28 records. Another 438 locators were already consistent with their text. I left 13 imprecise pinned-target citations and six unavailable Gloo source citations unchanged and identified each below.

The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, branch `trace-fidelity-target-reductions`, HEAD `84f3115`. Project edits were confined to existing Markdown in the task directory, excluding `requirements.md`. No project files or directories were created by this assignment. `plan.md` needed no edit; there was no `summary.md`. The 24 edited tracked records matched HEAD before this assignment. Three edited briefs under `codex/` were already untracked. A separate executor produced a fourth untracked Markdown file and its `execution.json` during the audit; I captured their incoming state, checked the completed review, corrected only its citation text, and verified its receipt remained byte-identical.

**Coverage and preservation.** A filename followed by a range or comma/slash list counts as one locator. Separately written shorthand, prose, symbol, and commit-qualified references count separately. A historical traceback retained alongside a new current location counts as repaired. Several locators could be repaired in one substitution: 183 substitutions account for the 196 repaired locators.

| Locator type | Repaired | Already correct | Pinned, flagged | Source unavailable | Total |
|---|---:|---:|---:|---:|---:|
| Filename-bearing | 148 | 301 | 11 | 6 | 466 |
| Contextual, including `SIM`, `CAP`, `TORCH`, and shorthand | 48 | 137 | 2 | 0 | 187 |
| **Total** | **196** | **438** | **13** | **6** | **653** |

**Change table.** Record lines below are unchanged by the edits. A four-character hexadecimal record ID means the unique `codex-implement-<prefix>*/implementation.md`; `R5544` is `codex-review-55449a92-6cc1-462f-9287-e09cbacc3413/review.md`. `Bubble`, `Citations`, and `BubbleReview` are `codex/assignment_bubble_span.md`, `codex/assignment_record_citations_1124.md`, and `codex/review_request_bubble_reduction_1124.md`. `Gate` and `Qwen` are `codex_assignment_2026-11-24_overlap_capture_and_gate_scope.md` and `codex_assignment_2026-11-24_qwen_overlap_corrections.md`. `T/<date>_<name>` means `test_report_2026-<date>_<name>.md`. Other record stems denote the `.md` of that name. In the source column, `CAP` is `megatron/profiler/core020_capture.py`, `SIM` is `megatron-sim-engine/src/core/simu_engine.py`, and `CMD` is `megatron/profiler/cmd.py`. In symbol names, `CC` expands to `CoarseCapture`, `TM` to `TimelinesManager`, and `SE` to `SimulatorEngine`. A symbol in the new column names the implementation in the same source file. Semicolon-separated entries in the old and new columns correspond in order. The [literal change table](/data/ycfeng/tmp/codex-implement/503aae54-8922-46d2-96a6-089dc365467e/citation-changes.md) also contains all 183 substitutions with full paths and exact replacement text.

| Record:line | Cited source | Old locator | New locator | Reason |
|---|---|---|---|---|
| progress:1114 | analyze_old_dense_native_controls.py | 105 | 105 plus current 148–151 | Preserve reported exception; identify current site |
| progress:6140; T/11-19_target_dense_timing_replay:69 | target_dense_fake_work.py | 212 | 246 | Empty-trace newline write |
| progress:6417 | host_executor.py | 20–21,53–54 | 20–21,53–54,68 | Include environment-to-session lookup |
| progress:6454 | CAP | 193–210,383 | `CC.gradient_buckets`, `CC.reduction_phase` | Bucket wrapper and enclosing reduction span |
| progress:6486 | submit_target_dense_q6_analysis.py | 108 | `source_files` | Owner of the historical source-path defect |
| progress:6554 | nccl_comm.py | 658 | `get_across_comm_type_and_comm_func` | Collective spelling dispatch |
| progress:6867; design:40 | simulate_trace_step.py | 75 | `simulate` | Case-dependent overlap selection |
| progress:6955; Qwen:83 | target_qwen_fake_work.py | 250 | `main` | Replay entry point |
| progress:6956; Qwen:83 | qualify_target_qwen_operands.py | 274 | `main` | Qualifier entry point |
| progress:6966; Qwen:28 | target_dense_timing_matrix.py | 248–252 | 265–270 | CPU source admission |
| progress:7113; review:178 | test_target_dense_timing_matrix.py | 188 | `test_overlap_matrix_uses_published_layout_and_formal_protocol` | Test now compares the registry marker |
| progress:7140 | CAP | 227 | `CC._overlap_gradient_buckets` | Current-command guard |
| progress:7155; Bubble:50 | SIM | 1339–1371 | `TM._add_trace_driven_async_ddp_overlap_comm` | Trigger and launch-offset checks |
| progress:7175; Bubble:64 | probe_target_capture.py | 230 | 241 | Reduction phase-count assertion |
| progress:7245; Bubble:46 | SIM | 5689 | 5731–5746 | Overlay collection branch |
| progress:7249; BubbleReview:85 | CAP | 302–303 | 309–310 | Timing-domain and metadata-only fields |
| review:121 | target_dense_timing_matrix.py at `d7c1fba` | 317,342 | 317 | In that commit the Qwen branch returns before the Dense fallback at 342 |
| check_progress_2026-11-20_qwen_stage_b2_checkpoint:35 | plan.md | 279,302,313 | 165–170,356 | B.2 release and overlap ordering |
| Bubble:47 | SIM | 6077–6088 | `SE._validate_trace_overlay_state_consumed` | Leftover-overlay check |
| Bubble:142 | CAP | 581–582 | `CC.reduction_phase` | Callback wrapping moved into the context manager |
| Bubble:143 | SIM | 1720–1728 | 1761–1769 | Wait-handler dispatch |
| Citations:28,29,30 | SIM | 400; 5318; 231 | 415; 5329; 233 | Actual definitions of `TimelinesManager`, `SimulatorEngine`, and `SubOperation.__init__` |
| Gate:12,14,17 | CAP | 219–223; 541–545; 76–86 | `CC._overlap_gradient_buckets`; `CC.installed.step`; `CC.operation` | Guard, hook installation, and active-command lifetime |
| Gate:69 | target_dense_timing_matrix.py | 320–322 | 353–356 | Scoped native-capture gate |
| Gate:71 | target_dense_timing_matrix.py | 276–278 and 308–309 | `target_source_drift` | Shared target hash policy |
| Gate:84 | CAP | 196–197 | 198–205 | Non-overlap CMD lookup |
| Qwen:41 | target_dense_timing_matrix.py | 316 | 246–249 | Release lifecycle check |
| Qwen:44,45 | submit_target_dense_overlap_qualification.py | 50; 56 | 22; 65–68 | Worker selection and frozen worker sources |
| Qwen:94,146 | prepare_target_dense_overlap_timing_cpu.py | 105; 112 | `prepare`; `prepare` | Readiness preparation and family dispatch |
| Qwen:109 | target_dense_timing_matrix.py | 293–322 | `prerequisites` | Admission logic |
| Qwen:128,143 | qualify_target_qwen_operands.py | 196,205; 127 | `qualify_reductions`; `qualify_reductions` | Scalar and overlap reduction qualification |
| Qwen:141,142 | prepare_target_dense_overlap_timing_cpu.py | 38; 109 | `source_paths`; 129 | Source freezing and configuration read |
| Qwen:144 | target_qwen_parallel_replay.py | 568,609 | `replay_qwen_timed_steps` | Replay owner |
| Qwen:145 | target_dense_timing_matrix.py | 85–86 | `rank_commands` | Family routing |
| design:15,25 | CAP | 226–291; 254–255 | `CC._overlap_gradient_buckets` and `CC._emit_finished_gradient_buckets`; 309–310 | Bucket publication and timing-domain fields |
| design:31,32 | SIM | `_apply_trace_overlap_policy` at 457; `_add_trace_driven_async_ddp_overlap_comm` at 1304 | `TM._apply_trace_overlap_policy`; `TM._add_trace_driven_async_ddp_overlap_comm` | Policy and simulation owners |
| design:33 | SIM | 760–800,1460–1491 | `TM._get_profile_recorded_start_ms`, `TM._replay_profile_no_pipelining` | Recorded-start and replay logic |
| design:34 | SIM | `_initialize_slowdown_runtime` at 484 | `TM._initialize_slowdown_runtime` | Slowdown setup |
| design:58 | qualify_target_qwen_operands.py | 228 | `main` | CLI case admission |
| design:60 | prepare_target_dense_overlap_timing_cpu.py | 43 | `prepare` | Readiness preparation |
| notes:22 | package_info.py | 4 | 4–7 | All version components |
| notes:29 | CMD | 317,339,369 | `CMD.__enter__`, `CMD.__exit__` | Event boundaries |
| notes:30 | CMD | 540,589 | `CMD.get_trace_decorator` | Sub-operation timing |
| notes:31 | CMD | 499,575 | `CMD._is_scaling_metadata_only_comm`, `CMD.get_trace_decorator` | Metadata timing path |
| notes:32 | megatron/training/training.py | 438,559 | 410,522 | Fake-rank metadata and scaling loop |
| notes:34 | CMD | 157,219 | `CMD._is_kernel_ground_truth_enabled`, `CMD._build_kernel_ground_truth_nvtx_label` | NVTX enablement and labels |
| notes:34 | megatron/training/arguments.py | 1900 | 1922–1925 | Boundary-sync default |
| notes:38 | SC26-AE/evidence/INDEX.md | 165 | 183–185 | Evidence scope |
| notes:78 | SC26-AE/setup-gpu.sh | 16 | 22–28 | Version declarations |
| notes:124,144 | tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh | 19; 19 | 18–33; 24–28 | Run settings and model dimensions, respectively |
| notes:169 | parallel_state.py | 270 | 685 | Independent expert data-parallel group creation |
| notes:170 | distributed_data_parallel.py | 194 | 199–203 | Expert buffer group |
| notes:170 | megatron/training/training.py | 1166 | 1053–1057 | DDP group arguments |
| notes:202 | compare_qwen_nsys_compute_only.py | 330,362 | 329–338,361–363 | Reducer and kernel-scope defaults |
| notes:228 | megatron/training/training.py | 1841; 1929 | 1746; 1834 | Training-loop enablement and file-writing gate |
| T/11-13_formal_dense_capture:64 | dense_reduction_replay.py | 77 | `DenseReductionReplay.all_reduce` | Reduction replay |
| T/11-13_formal_dense_capture:64 | replay_old_dense_reductions.py | 61 | 63 | Strict reduction call |
| T/11-13_formal_dense_capture:64 | megatron/training/training.py | 696 | 698–701 | CMD enclosing `finish_grad_sync` |
| T/11-13_native_compute_attribution:54 | analyze_nsys_launches.py | 27–36,146–173 | `summarize`, `analyze` | Names common to cited revision and HEAD |
| T/11-13_native_compute_attribution:54 | CMD | 298–306,380–444 | `CMD.phase_range`, `CMD.__enter__`, `CMD.__exit__` | Names common to both revisions |
| T/11-13_native_startup_recovery:14 | megatron/training/training.py | 1170 | 1170 plus current 1173–1180 | Preserve original traceback |
| T/11-14_qwen_tp2_entry:11 | replay_qwen_expert_receives.py | 77 | 77 plus current 77–78 | Preserve original traceback |
| T/11-19_target_dense_formal_q6:113 | CAP | 345 | 560 | Observer’s norm conversion |
| T/11-19_target_dense_formal_q6:290 | CAP | `#L118-L123`; `#L359-L363` | `#L128-L133`; `#L574-L578` | Observer wrapper and installation |
| T/11-21_b4_full_profile_pilots:61 | CAP | 320–324 | `CC.finish_gradient_buckets` | First-batch finish handling |
| 0881:20,21 | CAP | 98; 304 | `CC._backward_provenance`; `CC.installed.backward` | Graph provenance and backward wrapper |
| 0881:73 | analyze_nsys_launches.py | 91 and 98 | 117–127 | Projection from autograd node to engine evaluation |
| 0881:79,82 | CAP | 355; 348 and 349 | 571; `CC.installed.step.optimizer_step` | `get_batch` installation and norm observer |
| 2640:23 | CAP | 317,345 | `CC.finish_gradient_buckets`, `CC._emit_finished_gradient_buckets` | Post-call pop and shared event emission |
| 2640:24 | probe_target_gradient_buckets.py | 14 | `check_first_and_later_batches` | First/later-batch probe |
| 2640:30 | capture_target_native.py | 96,135 | 100,141–152 | Configuration check and audit forwarding |
| 2640:31 | target_timing_cases.py | 114,142 | 121,149 | Overlap registry and training arguments |
| 2640:37 | submit_target_native_timing.py | 109 | `execute` | Execution owner |
| 2640:39 | test_target_overlap_operands.py | 132,175 | 134,177 | Corresponding test definitions |
| 339e:19,20,21,22 | submit_target_dense_timing_matrix.py | 29; 127; 149; 159 | `account_gpus`; `excluded_node_templates`; `exclusions_serialized`; `main` | GPU accounting, template selection, serialization, and CLI |
| 339e:23 | target_dense_timing_matrix.py | 213 | `prepare_matrix` | Matrix preparation |
| 339e:24,25,26 | test_target_dense_timing_matrix.py | 140; 294; 396 | `test_absent_jobs_count_zero_but_other_query_errors_refuse`; `test_launcher_wraps_templates_preserves_h800_and_records_absent_jobs`; `test_template_exclusions_preserve_every_term_and_restore_original` | Corresponding regression tests |
| 5c60:22 | target_dense_timing_matrix.py | 45 | `expected_counts` | Expected command counts |
| 5c60:23 | submit_target_dense_timing_matrix.py | 28 | `account_gpus` | GPU accounting |
| 5c60:24 | run_target_dense_timing_matrix.py | 16 | `run_commands` | Matrix runner |
| 5c60:25 | release_target_dense_timing_matrix.py | 13 | `verify_release` | Release verification |
| 5c60:27 | target_dense_timing_plan_20261119formal.json | line 4295 | `submission_preflight` | Stable key for the preflight; historical status is superseded |
| 5c60:219 | stepmind.py | 488 | `RJob.add` | Job construction |
| a01c:13 | submit_target_native_timing.py | 44 | `prepare_plan` | Native plan preparation |
| a01c:14 | run_target_native_timing.py | 17 | `run_windows` | Timing-window runner |
| a01c:22 | run_target_dense_timing_matrix.py | 17 | `run_commands` | Matrix runner |
| a01c:24 | target_qwen_fake_work.py | 134 | `main` | Fake worker entry point |
| a01c:25 | target_dense_residuals.py | 197 | `explain_case` | Case residual attribution |
| a01c:27 | target_dense_q6.py | 51 | `compare_compute` | Compute comparison |
| a01c:28 | analyze_target_dense_q6.py | 83 | `native_steps` | Native step observations |
| a01c:29 | submit_target_dense_q6_analysis.py | 113; 239 | `prepare_plan`; 245–248 | Plan preparation and non-dry-run prerequisite check |
| a01c:30 | simulate_trace_step.py | 22 | `exact_measured_configuration` | Measured configuration lookup |
| a01c:72 | CAP | 184; 213; 236 | `CC.gradient_buckets`; `CC.finalization_allreduce`; `CC.parallel_collectives` | Respective capture wrappers |
| a01c:187 | TARGET_TIMING_CASES.md | 69 | 102 | Independent release retry |
| a5a8:35 | nccl_comm.py | 701; 730 | `get_comm_op_exc_time`; 735 | Singleton policy owner and measured lookup call |
| af24:45,56 | SIM | 1653; 2349 | `TM._add_operation_to_timeline`; `TM._calculate_comm_duration` | Timeline placement and communication pricing |
| b538:26 | analyze_nsys_launches.py | 40 | `analyze` | Launch analysis |
| b538:44,65 | target_dense_residuals.py | 89; 154 | `explain_native`; `explain_fake` | Native and fake attribution |
| b538:83 | submit_target_dense_q6_analysis.py | 87 | `prepare_plan` | Analysis plan preparation |
| ccf7:17 | simulate_trace_step.py | prose line 122 | 124 | `--case` CLI argument |
| ccf7:19 | target_dense_q6.py | prose line 315 | 317–320 | Overlap structure table |
| R5544:7 | plan.md | 128 | 129 | Measured 65/65/1/1 layout |
| R5544:15 | run_target_native_timing.py | 76 | 68–71 | Worker invocation, rather than the return-code check |
| R5544:21 | analyze_target_dense_q6.py | 409 | 412 | `on`/`on_nvtx` trace selection |
| R5544:24 | megatron/training/training.py | 692 | 693 | Emitted `metadata_placeholder` literal |
| R5544:26 | target_timing_cases.py | 122 | 124 | Formal marker literal |
| R5544:30 | CAP | 409 | 411 | `finish_grad_sync_return` source assignment |
| R5544:32 | probe_target_gradient_buckets.py | 410 | 412–414 | Injected replay I/O |
| R5544:36 | SIM | 2161 | 2164 | Latest collective participant |
| R5544:38 | SIM | 1404; 887; 748 | 1408–1409; 889; 749–750 | Keyed finish storage, wait pop, and queue exit |
| R5544:40 | SIM | 1475; 1421 | 1476; 1421–1423 | Finish maximum and quoted docstring claim |
| R5544:50 | CAP | 93 | 96 | Append to the command sample |
| R5544:52 | prepare_target_overlap_cpu.py | 62 | 63 | Union of child source hashes |
| R5544:54 | SIM | 612 | 612–619 | PP1 dispatch condition and call |
| R5544:56 | prepare_target_dense_overlap_timing_cpu.py | 86 | 87–89 | Three individual set comparisons |
| R5544:93 | target_dense_timing_matrix.py | 271 | 271–274 | Selected hash subset and acceptance predicate |
| R5544:93 | prepare_target_dense_overlap_timing_cpu.py | 128 | 126–133 | Readiness source selection and digest map |

The following 27 changed citations were absolute Markdown link destinations in two neighboring worktrees. The old column is the `:line` under `trace-fidelity-overlap-simulation` for `ccf7`, or `trace-fidelity-overlap-timing` for `ed3c`. The new column is the `#L` anchor on a relative link to the same named file in **this** checkout. This fixes the destination even where the line number was already right.

| Record:line | Cited file | Old | New | Reason |
|---|---|---:|---|---|
| ccf7:17 | simulate_trace_step.py | 64 | #L64 | Checkout |
| ccf7:18 | analyze_target_dense_q6.py | 177 | #L177 | Checkout |
| ccf7:19 | target_dense_q6.py | 120 | #L120 | Checkout |
| ccf7:20 | submit_target_dense_q6_analysis.py | 33 | #L33 | Checkout |
| ccf7:21 | test_target_overlap_simulation.py | 32 | #L48 | Checkout and relocated test code |
| ed3c:9 | capture_target_native.py | 34 | #L34 | Checkout |
| ed3c:9 | capture_target_native_timing.py | 21 | #L21 | Checkout |
| ed3c:9 | core020_capture.py | 219 | #L274 | Checkout and relocated bucket capture |
| ed3c:11 | dense_reduction_replay.py | 230 | #L230 | Checkout |
| ed3c:11 | prepare_target_dense_overlap_timing_cpu.py | 41 | #L35 | Checkout and relocated preparation |
| ed3c:11 | probe_target_gradient_buckets.py | 15 | #L46 | Checkout and relocated probe |
| ed3c:11 | qualify_target_dense_operands.py | 57 | #L57 | Checkout |
| ed3c:11 | run_target_dense_overlap_qualification.py | 1 | #L1 | Checkout |
| ed3c:11 | submit_target_dense_overlap_qualification.py | 19 | #L19 | Checkout |
| ed3c:11 | target_dense_fake_work.py | 13 | #L13 | Checkout |
| ed3c:11 | target_dense_replay.py | 148 | #L148 | Checkout |
| ed3c:13 | run_target_dense_timing_matrix.py | 17 | #L17 | Checkout |
| ed3c:13 | submit_target_dense_timing_matrix.py | 182 | #L182 | Checkout |
| ed3c:13 | target_dense_timing_matrix.py | 48 | #L48 | Checkout |
| ed3c:13 | target_timing_cases.py | 74 | #L74 | Checkout |
| ed3c:15 | codex_checkpoint_2026-11-21_b3m2a.md | 1 | #L1 | Same task’s checkpoint |
| ed3c:15 | run_target_native_timing.py | 18 | #L18 | Checkout |
| ed3c:15 | submit_target_native_timing.py | 47 | #L47 | Checkout |
| ed3c:15 | test_dense_reduction_replay.py | 72 | #L72 | Checkout |
| ed3c:15 | test_target_dense_timing_matrix.py | 132 | #L172 | Checkout and relocated test code |
| ed3c:15 | test_target_overlap_operands.py | 215 | #L216 | Checkout and relocated test code |
| ed3c:15 | test_target_timing_cases.py | 515 | #L515 | Checkout |

**Pinned-target exceptions — unchanged.** I used `/data/ycfeng/tmp/megatron-target-685fb8b`, not the local Megatron fork. The extracted checkout has no `.git`; its recorded commit is `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. All 22 distinct pinned source files used in the audit matched their SHA-256 entries in `target_dense_overlap_timing_cpu_20261121b3formal3.json`. No cited target file was missing. The following lines exist but do not precisely establish the stated operation. `training.py:4844-4847` and `schedules.py:2300`, the two examples in the assignment, both resolved correctly.

| Record | Recorded sentence or table context | What the pinned source shows |
|---|---|---|
| 0881:14 | “The assignment cites loss scaling at `schedules.py:573–574`.” | This is an accurate quotation of the old assignment but an incorrect source location. The same paragraph already gives the correct guard/call at 570–571. |
| codex_assignment_2026-11-19_native_residual_attribution.md:7 | “Confirmed case: `schedules.backward_step` (target `megatron/core/pipeline_parallel/schedules.py:573-574`) calls `config.grad_scale_func(output_tensor[0])` on the last stage.” | 573–574 are comments; the call is at 571. |
| progress:6227 | “source inspection: pinned schedules.backward_step:573–574 invokes config.grad_scale_func after the current capture has traversed the unscaled output graph.” | Same mismatch; 570–571 contain the guard and call. |
| progress:5613 | “The TP2 native argument validator calls get_device_arch_version, which performs torch.cuda.get_device_properties at arguments.py:1380.” | 1380 calls the helper; `megatron/training/utils/common_utils.py:623` performs the device lookup. |
| progress:5706 | “inspected target training.train_step lines3532–3534 calls actual logical_and_across_model_parallel_group; common_utils.py lines388–408 issues two-member torch.int32 ReduceOp.MIN.” | Caller is `training.py:3531`; 3534 handles `grad_norm`. The helper range does contain MIN. |
| progress:7125 | “`megatron/training/training.py:4844` sets `config.grad_sync_func = model_chunk.start_grad_sync` whenever `overlap_grad_reduce` and `align_grad_reduce` are on” | 4844 is the alignment guard; 4845–4847 install and unwrap the callbacks. |
| progress:7134 | “`register_grad_ready` never dispatches (`param_and_grad_buffer.py:938-947` requires `is_last_microbatch`)” | The `is_last_microbatch` guard is at 937, immediately before the cited range. |
| target_compatibility.md:23 | “`pretrain_gpt.py:570` parses/validates arguments, constructs model/full config, initializes services and resolves vocabulary before pretrain.” | 570 is a restart comment; the startup sequence is at 573–589. |
| T/11-15_target_fake_backend_cpu:20 | “Inspected target `arguments.py:1114` disables checks for fp16 dynamic loss scaling when `loss_scale` is unset” | 1114 sets the dtype; 1117–1118 disable the check. |
| T/11-15_target_qwen_datasets:28 | “Current Qwen native AlltoAll constructor creates a CUDA stream even under meta initialization (`token_dispatcher.py:482`).” | Stream creation is at 478; 482 begins `cudagraph_attrs`. |
| T/11-19_target_dense_formal_q6:112 | `fake_post_optimizer_scalar_construct` row: `common_utils.py:381,402` for `aten::to`, `aten::_to_copy`, `aten::copy_`. | 402 constructs a tensor; 381 reads `.item()`. The norm tensor is constructed at 379. The policy-derived row was retained. |
| T/11-19_target_dense_formal_q6:113 | `fake_post_optimizer_scalar_read` row: `common_utils.py:379,385,404` for `aten::item`, `aten::_local_scalar_dense`. | 385 and 404 are explicit reads. 379 constructs a tensor and may involve conversion; the explicit read at 381 is absent. No source-based reattribution or change to measured evidence was made. |
| R5544:92 | “normal pinned registration supplies a finalizer (`TARGET/megatron/training/training.py:4853`).” | 4853 checks for `None`; 4854 assigns the finalizer. |

**Unavailable source — six occurrences, all unchanged.** The Gloo message itself is corroborated by `/data/ycfeng/tmp/sc26-target-parallel-metadata-20261119zzaw.log`. The matching compiled dependency’s `gloo/transport/tcp/device.cc` source was unavailable locally, so the text of line 186 could not be verified. No other source file remained unresolved.

| Record | Surrounding sentence or table cell |
|---|---|
| progress:6812 | “`prepare_target_overlap_cpu.py` for both cases -> FAIL in the lead namespace only: gloo `init_process_group` raises `device.cc:186 ... Operation not permitted`, and a one-line gloo init fails the same way with the sandbox disabled.” |
| progress:7066–7068 | “Step 1, CPU readiness at the new marker, had to go to Pi because this session's network namespace refuses gloo's TCP device (`gloo/transport/tcp/device.cc:186 Operation not permitted` from `init_process_group`).” |
| progress:7402–7406 | “The full readiness entry point itself cannot run in the lead namespace: `prepare_target_overlap_cpu.py` fails in `init_process_group("gloo", ...)` with `gloo/transport/tcp/device.cc:186 ... Operation not permitted`, the same namespace limit that keeps the two gloo tests red, so the end-to-end readiness run stays on the HOST executor.” |
| review:162–164 | “Its first probe calls `init_process_group("gloo", ...)`, which this session's network namespace refuses (`gloo/transport/tcp/device.cc:186 Operation not permitted`).” |
| T/11-19_target_parallel_metadata:35 | “Local Gloo initialization failed before transport with `gloo/transport/tcp/device.cc:186: Operation not permitted`; log `/data/ycfeng/tmp/sc26-target-parallel-metadata-20261119zzaw.log`.” |
| T/11-21_b4_reruns_and_dense_overlap_native_attempt1:134 | “blocked locally: gloo cannot bind in this session's network namespace (`gloo/transport/tcp/device.cc:186 ... Operation not permitted`)” |

**Findings about historical claims.** These are observations about differences from HEAD. The claims and their evidence were not rewritten.

- `a5a8:35` says broadcast is excluded from the singleton shortcut. `nccl_comm.py:701-702` applies the shortcut to any `gpu_num == 1`; `test_nccl_comm_broadcast.py:50` explicitly tests singleton broadcast following that rule.
- `design.md:32-40` describes simulation as metadata-only, profile replay as actual-only, and the harness as forcing overlap off. The current asynchronous dispatch admits native records; the no-pipelining replay predicts metadata durations and consumes observed completion for actual records (`SIM:1511-1520`). `simulate_trace_step.py:68,82` selects the mode from the case. Q6 now performs an overlap comparison. The earlier Qwen routing, fixed qualifier choices, and readiness gaps described later in `design.md` are also superseded by family- and registry-aware code.
- The earlier off-mode capture failure, backward-only overlay collection, and separate finalizer wrapping described in the bubble and gate records are historical. `CC.reduction_phase` now spans launch and finalize, is installed inside `step`, and the simulator also collects overlays on labelled wait commands. The examples in the brief were slightly off: `reduction_phase` has its decorator at 226 and definition at 227, installation is at 601, the simulator classes start at 415 and 5329, and the constructors are at 110 and 233.
- `progress.md:7113` and `review.md:178` describe a literal marker assertion; the test now checks `case.marker`. `progress.md:6554` describes a reduce-scatter spelling not recognized by the then-current code; the current dispatcher accepts both spellings. The non-overlap capture’s communication phase also now includes coalescing-context exit.
- The old duplicated norm-read attribution and always-on CMD description no longer describe the implementation: the observer caches one `float(norm)` at `core020_capture.py:560`; CMD timing and ground-truth ranges have their own enablement predicates. The historical counts and measured rows remain unchanged.
- `5c60:27` describes a blocked preflight. The retained JSON now exposes a successful preflight at `submission_preflight`; the historical blocked result was not recreated or substituted.

**Verification.** Executed with `python3` 3.10.6 and `-B` from the stated working root. The scripts are extensionless scratch artifacts. Set `S=/data/ycfeng/tmp/codex-implement/503aae54-8922-46d2-96a6-089dc365467e` for the commands below.

| Check | Command | Observed |
|---|---|---|
| Citation inventory and source inspection | `python3 -B "$S/inventory"` before editing; `python3 -B "$S/resolve"`; `python3 -B "$S/new-review"`; `python3 -B "$S/companions"` | **PASS with the reported exceptions.** Read source text and enclosing definitions; disambiguated target, local fork, installed dependency, archived logs, and historical commit. `old_dense_autograd_threads.json:620 rank0 kernels` is a measurement after a colon, not a line citation. Do not rerun the initial inventory into the saved baseline. |
| Original Markdown and repaired links | `python3 -B "$S/edits" verify`; `GIT_OPTIONAL_LOCKS=0 python3 -B "$S/check"` | **PASS.** All 263 initial Markdown files matched reconstructed expected bytes. Reversing the substitutions recovered their originals exactly; repaired symbols, link destinations, numeric anchors, and original fenced blocks checked. |
| Incoming review and final scope | `python3 -B "$S/incoming-edits"`; `GIT_OPTIONAL_LOCKS=0 python3 -B "$S/final-check"` | **PASS.** Incoming Markdown also reversed exactly; 351 fenced blocks unchanged across the complete corpus. All 898 worktree Python files, 1,468 original task JSONs, `requirements.md`, and the incoming receipt matched their baseline digests. No baseline file disappeared. All 22 pinned source digests matched. |
| Initial strict snapshot comparison | `python3 -B "$S/snapshot" after` | **FAIL on concurrent additions only** after a separate executor published `R5544` and its `execution.json`. The final check explicitly allows exactly those two arrivals and independently checks the review edits and receipt digest. |
| Requested Git checks | `GIT_OPTIONAL_LOCKS=0 git status --short -- '*.py'`; `GIT_OPTIONAL_LOCKS=0 git diff --stat`; `GIT_OPTIONAL_LOCKS=0 git diff --check`; `GIT_OPTIONAL_LOCKS=0 git diff --cached --name-only` | **PASS.** Python status, whitespace check, and cached diff were empty. Tracked diff: 24 permitted Markdown files, 122 insertions and 122 deletions. The four untracked Markdown edits were verified against saved bytes separately. |
| Runtime and remote freeze | Product tests, GPU submission, remote 1,690-entry verifier | **NOT_RUN.** No executable code changed. The 898-file check covers Python in this worktree; it is not a claim that the remote submission manifest was reverified. |

**Review handoff.** No implementation action remains. For acceptance, inspect the historical traceback annotations, the `d7c1fba` locator, and the untracked briefs and incoming review that `git diff --stat` cannot show. Rerun `python3 -B "$S/check"`, `python3 -B "$S/final-check"`, and the requested Git checks before committing. The only outstanding source prerequisite is the matching Gloo dependency source if independent verification of `device.cc:186` is required. Pinned citation corrections or changes to historical claims would be separate decisions for Claude.
