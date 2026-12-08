# Ticket 10: Qwen native prefix and device-order evidence

| Date | Modification History |
| --- | --- |
| 2026-12-08 | Recorded the failed single-use Qwen run and the wrapped-model CPU regression. |
| 2026-12-08 | Recorded independent Running observation, UID and live reservation. |
| 2026-12-08 | Resolved the conditional spending review before registration. |
| 2026-12-08 | Bound the Qwen CPU preparation and a single profile-inclusive spending proposal. |
| 2026-12-08 | Confirmed the actual eight-process launcher instruments only rank zero. |
| 2026-12-08 | Bound the EP and DDP backend methods and checked the recorded NCCL source branches against the installed binary. |
| 2026-12-08 | Verified the historical eight-rank identities, six-step CPU path, native argument parser and scope of the old H800 export. |

The diagnostic retains the 15-step native training and LR schedule. It exits through Megatron at the end of step index 5. On rank 0 only, it opens the profiler at the last backward and closes it at step return, before reading the FC2 or EP tensors back. No eight-GPU replay or formal timing has been run.

| Check | Expected and observed | Result |
| --- | --- | --- |
| Native sources | Reopened the historical native business and eight audit digests; all eight had 15 completed native ordinals and successful optimizer updates for the prefix. Saved distinct original weights, optimizer, scheduler and RNG identities for initialization and the selected step. Weights/optimizer after update 4 use its native callback **before** the scheduler mutates the optimizer param group; scheduler/RNG use entry 5. | PASS for historical inputs; physical reproduction untested |
| CPU entry and state | Three original target module SHAs matched. Real Megatron parser on a CPU fixture reporting H800 capability accepted world 8, train 15, decay 15, exit 6. Four state fields matched a real CPU model/optimizer and a changed weight was rejected. Eight rank fixtures completed 0–5, no collection on 0–4; three incorrect exit cases refused. | PASS (CPU) |
| Host range | Real DDP CPU post-hook: 55 arrivals, one reduction of the expected gradient buffer; FC2 readback after stop. EP 321 and adjacent 322 have different ranges. With the changed observers, real two-process Gloo, four TE dispatch cases and CPU DDP results remained byte-identical to their previously published JSON. | PASS (CPU; FC2 boundary/transport in the window fixture are doubles) |
| Device reader | In controlled SQLite only: two matching record/wait instances, plus same-stream order when the producer was placed on the consumer stream. Adjacent 322 did not imply an edge. Missing/reused instance, missing wait, wrong stream/context/group/count/run and duplicate launches/GEMMs refused. Raw manifest, both operand identities, process, context, streams and host/GPU correlation are checked. | PASS (injected device rows, no hardware claim) |
| Real H800 export negative control | Opened the 44,761,088-byte historical Dense SQLite read-only, SHA `0c3a90d3c67eb43ce16ab2d80ea352a99e16f88567005849230200461d58d036`. With a synthetic Qwen report the reader returned `unknown`: no matching window. Of 13,106 flagged records, **zero** had event activities; corresponding counts were 7,531/7,531 for plain records and 10,733/10,733 for waits. Neither table supplied recording-instance IDs. The paired original `.nsys-rep` alone was 14,681,614 bytes. | PASS (exclusion and tool-limit check only) |

CPU host/Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2, no visible GPUs. Retained results: `qwen_ep_bucket_20261208_{prefix,window_cpu,device_fixture,export_schema}.json`. Historical source: `target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json`, `qwen_ep_bucket_20261208_rank0_step5.json` and the pinned native EP manifest. Commands, with exclusive output names replaced by fresh names for reproduction:

```bash
S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT
X=$S/qwen-profile-4nju
source "$X/env"  # PY, D, T, O, R, E, pinned PYTHONPATH and CPU runtime
cd "$D"
"$PY" -B "$E/check-native-cli.py" "$T" "$E"
"$PY" -B probe_qwen_profile_window.py --native-plan "$T/target_qwen_expert_replicas_overlap_native_inputs_20261121b3inputsb_plan.json" --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --prefix "$O/$R/qwen_ep_bucket_20261208_prefix.json" --manifest "$E/qwen-ep-manifest.json" --output "$X/window.check.json"
"$PY" -B probe_qwen_profile_edges.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --fc2-operands "$O/$R/qwen_ep_bucket_20261208_fc2_operands.json" --prefix "$O/$R/qwen_ep_bucket_20261208_prefix.json" --manifest "$E/qwen-ep-manifest.json" --historical-profile "$X/original.sqlite" --output "$X/edges.check.json"
ssh -o BatchMode=yes shai-ycfeng 'python3 -' < "$E/nsys-native-schema.py"
```

The Gloo/TE/DDP commands are in `test_report_2026-12-08_qwen_fc2_exchange.md`, repeated here with outputs `$X/{gloo,te,ddp}.json` rather than `$E/*.check.json`. All three `cmp` checks passed. The temporary profile was read from the personal cloud path in `qwen_ep_bucket_20261208_export_schema.json`, without changing the source. No CPU fixture estimates a device duration. Device order on the same stream does not identify an input value dependency; a local cross-stream event does not identify the complete bucket wait set or peer completion. A separate observation method and new profile-inclusive budget are required before spending on Qwen.

## Native group methods and remaining recording requirement

The retained rank-0 manifest gives EP 321 and 322 `async_op=false` and inverse split sizes `[612,412] / [612,624]`. The installed Torch `2.11.0+cu130` reports Git commit `70d99e998b4955e0049d13a98d77ae1b14db1f45`. The matching upstream `torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp` (file SHA `1811985ad18a4b51bf2a27d763be56ebf627bf7cda81ebdbce86c32de846f1e3`, local `$X/ProcessGroupNCCL.cpp`) passes the option into the unequal-split `alltoall_base` at lines 5313–5361. Its synchronous collective uses the current stream and returns no Work (3691–3697, 3835); installed `distributed_c10d.py:4829–4838` only waits on a non-null Work. A Python `Work.wait` hook alone therefore cannot establish this EP edge on NCCL. Whether the FC2 GEMM really ran on that same device stream must still be observed.

The pinned Megatron DDP group queues one tensor inside `_coalescing_manager` (`param_and_grad_buffer.py:767–795`); on scope exit Python calls `ProcessGroup.allreduce_coalesced` with `asyncOp=true`. In the matching C++ source (4528–4578, 3894–3901, 199–205), `syncStream` records on the current stream and blocks the NCCL stream on that same event object. The installed `libtorch_cuda.so` build ID is `d5a8ca54ade703f346f36090e67116f56c5e3a64`; the local unstripped symbol table contains this function and disassembly shows the record call and `cudaStreamWaitEvent`. This predicts a specific DDP input handoff; source alone cannot establish the observed recording instance, exclude concurrent event reuse, or prove that the wgrad was on the producer stream.

The capture now places separate NVTX ranges around **the actual two c10d backend methods**. It checks process group, options, split sizes, operand/bucket object and records the calling host thread, current CUDA stream handle and device without introducing a wait. The reader requires the corresponding inner ranges within the correct outer ranges, live CUDA device and threads, and the expected method, backend and return semantics. The coalesced DDP method must start after the public Python submission returns. A raw CUDA stream handle is not compared directly to an Nsight stream ID. Unknown event recording identities still yield `unknown`.

Two real CPU Gloo ranks passed `probe_qwen_process_group_calls.py` while using the native Torch group methods. The synchronous Gloo EP call returns a Work; that verified control is explicitly distinct from the predicted NCCL return. The DDP backend call occurred after the public call returned, the original bucket was summed to `[3,6]`, and a same-size different tensor was rejected. The device fixture also rejected a Gloo backend, unexpected Work, wrong TID and wrong device. The existing EP and scoped backward CPU regressions were repeated and remained byte-identical. The temporary initial native mapping fixture selected CUDA on the CPU-only host; using the existing CPU device fixture distinguished that preparation error from backend behavior (`$X/dispatch{,-cpu}.log`). No GPU job was required.

```bash
source /data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-profile-4nju/env
cd "$D"
"$PY" -B -m torch.distributed.run --standalone --nproc-per-node=2 probe_qwen_process_group_calls.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --manifest "$E/qwen-ep-manifest.json" --output "$X/dispatch.check.json"
curl -fsSL 'https://raw.githubusercontent.com/pytorch/pytorch/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp' -o "$X/ProcessGroupNCCL.check.cpp"
sha256sum "$X/ProcessGroupNCCL.check.cpp"
lib=/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so
readelf -n "$lib" | rg 'Build ID'
nm -S -C "$lib" | rg ' (t|T) c10d::\(anonymous namespace\)::syncStream\('
objdump -d -C --start-address=0xef7a40 --stop-address=0xef7ba2 "$lib"
```

The old SQLite metadata identifies Nsight Systems `2024.4.2.133`, schema `3.11.3`, `SHOW_BACKTRACE=false`; none of the three event API classes has a non-null `callchainId` and there is no driver API table. The NVIDIA 2024.4 User Guide documents `--cudabacktrace` and its CPU sampling requirement (downloaded as `$X/nsys-guide.html`). Exact native call-site attribution is a narrower candidate than wrapping every CUDA API, but API stacks, recording identity, overwrite exclusion and the device stream mapping still need a demonstrable witness. No stacks were recovered from the old capture. Do not use host adjacency or a bare event ID to promote an edge or spend eight GPUs to test profiler capability.

## Rank selection and collection interval

`run_qwen_bucket_profile.py` launches all native ranks with no elastic restart. Only rank zero executes the pinned `nsys profile` with `--capture-range=cudaProfilerApi --capture-range-end=stop`; the existing native code starts the range at the selected backward and exits it after train_step, before offline operand checks. The profiler's own `--help` states that `stop` ends collection without terminating the application. The seven other ranks run the native command directly. If the model finishes but the collector produces no report, the device edge remains unknown.

Actual CPU role check (`Y=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-window`, `C` = consolidation worktree): `C="$C" TMPDIR="$Y" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH="$C/tests/integration/megatron_fidelity" /data/ycfeng/envs/megatron-core020-cu130/bin/python -B "$Y/roles.py"`. Eight CPU payloads ran with the production rank selection, real torchrun and pinned Nsight. Exactly rank 0 had `nsys-launcher` as parent and the CUPTI injection environment; ranks 1–7 had `pt_elastic` and no injection. See `validation_2026-12-08_phase_m/20261208_qwen_profile_rank_selection.json`. This check does not measure a model, GPU time, performance or the actual device edge.

## Eight-rank diagnostic preparation

`20261208qwenwindow1`, canonical plan `52fce5268b7a58402380522f60008c9c5189c28190a48e4541510faf883aa9a2`. Reopened the published archive (`091b2db2…`): all 3,510 regular source files matched byte for byte. Five predeclared archive links were not extracted. The only non-cache addition, the compiled dataset extension, matched the historical and new plan pin. All 1,726 plan pins matched, including the 1,653 native pins. The historical cloud business (330,710 bytes) and rank-zero EP manifest (392,284 bytes) matched the canonical inputs. The eight prefix identities matched the historical rank-report digests. No new GPU work in this check.

`Y=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-window`. `python3 -B "$Y/inputs.py"`; `bash "$Y/cli.bash"`; `bash "$Y/env.bash" "$Y/mount.py"`; `bash "$Y/env.bash" "$Y/propose.py"`. Native Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2 parsed the real rank 0/world 8 arguments: TP1/PP2/EP2, six of 15 iterations, global batch 32. Full native validation reached the CUDA device capability query, which correctly cannot execute on this CPU host. No GPU result is inferred. The SDK used Python 3.10, serialized one H800-tagged replica, 8 GPUs, 64 CPU and 256000 MiB, the pinned company image, local NFS and personal volume; its worker command uses the mounted 3.12 interpreter. Dry run observed 1+8/8 denied; its accounting snapshot started before the matched Dense submission and is not a current admission. No job was created.

The proposal includes the original rank-zero Nsight report. The prior 15-iteration operand job took 526 container seconds. Neither its time, the old unrelated 14,681,614-byte raw trace, nor the 69,097-byte CUDA toy is an upper bound. Proposed: one 15-minute attempt, 120 GPU-min, 960 CPU-core-min, 256 MiB across all files. Only a fresh 0+8/8 under the lock permits submission. Missing or ambiguous device evidence remains `unknown`. The complete CPU record is `validation_2026-12-08_phase_m/20261208qwenwindow1_cpu.json`.

## Conditional spending decision

AGY `gemini-4-carbon-medium` read the proposal, input source map, prior physical capability, Ticket 10 and host code. Exit 0: **conditional support**. Full local output `$Y/review.md`, hash in `qwen_bucket_profile_20261208qwenwindow1_decision.json`. Executor disposition:

- F1: accepted pinning and both live identity checks. The actual native executor passes `requested=8` to `account_gpus`; the single-GPU helper cited in review is not on this path. The task ledger must be empty, irrespective of bookings by unrelated tenants. The original `require_admission` runs under the repository lock, then the same lock protects the actual cloud vacancy and watcher check, budget reservation and exclusive receipt writes. Both monitors verify the bound UID and creator before a stop; the name-based stop API cannot make this check atomic. The approved personal path is `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_bucket_profile_20261208qwenwindow1`.
- F2: all 73 local reader sources are fixed separately, including `late_peer_profile.py` and 19 other previously absent files. All 26 host controls, SDK implementations, stop tools, and the reader list are hashed in the decision; the owner and watcher compare against the committed decision. Keep the mounted inputs and Nsight binaries until offline reading finishes. The host executor verifies the workload pins; worker checks receipt identity, devices and profiler version.
- F3: actual `write_json` serialized a separate file byte for byte like the proposal; raw SHA `db9da244…`, canonical SHA `52fce526…`. Native receipt computes its matrix digest from the file it actually wrote. Independent CPU inventory includes NCCL logs and all other files, verifies business digests, and requires two matching final inventories. Last terminal poll and final byte count are kept separately. The rank-zero CLI selection probe is separate from the native rank-zero original.
- F4: the storage watcher samples every 12 s plus read time; stop and publication can lag. The elapsed budget starts at first observed Running; report container, scheduled and monitored times. The 526 s historical run is not a forecast or upper bound.

`bash "$Y/env.bash" "$Y/decision.py"` verified all 1,726 workload hashes, 73 reader hashes, raw serializer, approved directory vacancy and no existing local plan/receipt/business. Initial inspection of the decorated SDK client raised `TypeError` before any registry or platform write; `inspect.unwrap` identified its defining file. Actual command output: `$Y/decision-unwrapped.log`. No numerical gate or full-bucket evidence follows from this decision.

At 22:18:52 HKT the real native admission under lock saw 0+8/8, no blockers, and an absent cloud directory. `bash "$Y/start.bash"` (gated on the four-mode owner and watcher exiting successfully) created only `exp-1208-221900-185833`, UID `5b117968-4294-4133-8838-9d70f09c134d`. First independent Running poll 22:19:25 HKT on gpu-h800-0326, resource/creator/mount checks passed. Attempt 1 was refused. See `qwen_bucket_profile_20261208qwenwindow1_start.json`. Independent CPU verification: `bash "$Y/after.bash"`.

## Attempt 0 failure and CPU regression

The exact job `exp-1208-221900-185833` and replica `931ad7ce-3ab5-4721-82b3-bc4fa77341bd` both failed. The container ran from 14:19:16 to 14:20:23 UTC (67 seconds), exit 1, zero restarts. The rank-zero observer failed before the sixth step's backward at `names[name]`: `KeyError: 'decoder.layers.5.mlp.experts.linear_fc2.weight15'`. The training setup places `Float16Module` between DDP and the model; its registration of a child called `module` prefixes its parameter names. Historical operand names come from the unwrapped model. The other seven ranks received SIGTERM after this traceback. Nsight reported no generated report. The entire final directory contained the capture log (124,870 B), partial rank-zero JSON (3,040 B) and seven empty rank files: 127,910 B total. Rank zero recorded steps 0–4, initial and prefix fields, but no selected backward or exchange; eight-rank equivalence and device dependency are **unknown**. The worker sources remain frozen in the original execution checkout. No replacement or verified receipt.

The independent platform collector returned the exact objects, one RJob and four replica live events, one historical RJob event and no historical replica events, 39 incident log entries and no existing DeepScan. Both all-operation audit reads timed out at 35 seconds; no manual stop actor is inferred. The job's system cleanup annotation follows the application error. The redacted inventory, hashes, source-freeze flags and CPU observations are in `qwen_bucket_profile_20261208qwenwindow1_failure.json`.

With the real target BF16 wrapper in the CPU fixture, the pre-fix observer raised the identical KeyError. The observer now uses native `unwrap_model` for both bucket name lookup and FC2; DDP owns the original buffer and hook, and object identity/order checks remain strict. Both post-fix probes passed with Python 3.12.13, Torch 2.11.0+cu130, target 685fb8b and `CUDA_VISIBLE_DEVICES=''`. All 55 BF16 weights accumulated the exact expected gradients in FP32, produced 55 registrations and one synchronization. The FC2 fixture resolved the canonical layer and its actual parameter objects, all eight prefix-control fixtures reached six steps, and early, nonzero and missing native exits were rejected. No GPU/device ordering inference follows from these CPU tests.

```bash
Y=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-window
bash "$Y/probe.bash" before autograd_bucket  # pre-fix: exit 1, matching KeyError
bash "$Y/probe.bash" after autograd_bucket   # fixed: exit 0
bash "$Y/probe.bash" after profile_window   # fixed: exit 0
```

For reproduction use fresh output names. The script executes the existing integration probes in the consolidation checkout against `/data/ycfeng/tmp/megatron-target-685fb8b` with `/data/ycfeng/envs/megatron-core020-cu130/bin/python`; source and results are bound to the failure record.
