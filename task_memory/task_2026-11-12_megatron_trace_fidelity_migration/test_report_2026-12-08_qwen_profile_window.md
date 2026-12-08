# Ticket 10: Qwen native prefix and device-order evidence

| Date | Modification History |
| --- | --- |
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
