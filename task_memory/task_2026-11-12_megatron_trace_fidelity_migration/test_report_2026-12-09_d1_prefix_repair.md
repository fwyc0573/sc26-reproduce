# Ticket 09: D1 round 2 — reuse elapsed CUDA segments at command exit

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-09 | Verified the native execution source reader against both released owners and separately priced six new plans. |
| 2026-12-09 | Verified CPU equivalence, four rank-one preparations, and the independent native source-matching refusal. |

On fixed event inputs, the second and final D1 implementation preserves every serialized command and both invalid bucket errors. Each CUDA command now computes each completed replay segment once after the existing synchronization. Each marker retains its original event pair for the final segment and the original left-to-right floating-point addition order. Candidate `megatron/profiler/cmd.py` SHA `002237bd759720c90759d3233fadbb50919881359e502b21dd4934f5feb5adf1`, old SHA `faac77e41697224df8d5c4d9947b8dfbc0ab7aa317ee1e5f997446ceece4e5ec`. The original checkout and pending freezes are unchanged. Source base `279ca99e18d012f63771aa89d6afc6fe822589b4`.

| rank 1, rep0, measured ordinal 5–14 | Old/new elapsed-time calls on synthetic event values per step | Predicted completion CUDA queries per step (old → new) | Corrected GPU queries / wall |
| --- | ---: | ---: | --- |
| TP | 28,524 → 1,924 | 57,048 → 3,848 | unmeasured |
| Expert | 4,172 → 736 | 8,344 → 1,472 | unmeasured |

The input marker positions came from the [original GPU traces](test_report_2026-12-09_rank1_capture_cost.md). Each of the 560 command texts matched between implementations; the two intentionally invalid bucket errors also matched. Re-execution produced the identical per-ordinal SHA file. Mixed bucket/marker offsets, one read per completed segment, synchronization order, and rounded values are covered by the CMD regression. The focused suite passed 41 tests in 1.87 s; a separate glob covering all four CMD test modules passed 44 in 1.90 s. The gradient bucket probe passed 16 scenarios. During fixture development the original pytest selection named a nonexistent file; the equivalence constructor omitted `trace_start`, and the relocated test omitted `batch_id`. Only fixtures were corrected. No device time is derived from these events.

The old readiness failed both actual strict preparations with `Dense CPU readiness: source inventory or digest differs from current checkout or target`. The final shared run after case registry selection passed 110/110 tests, 7/7 probes, 1,726 source pins, no refrozen or unobserved sources. The Gloo run matched 40 native/replay boundaries, 8 mapping and 12 linear boundaries. Sixteen metadata cases observed 88 native / 80 captured calls. The [new readiness receipt](target_qwen_timing_replay_cpu_20261209d1prefix1.json) has SHA `a418a75744040fae5b1e1d854285233a579fcbf045072c3cd8513064b289a013`. The only separately refrozen static dependency in the four prospective plans is the digest consumer `qwen_operand_archive.py`; no unobserved file remains.

| Case | Unit | Plan canonical SHA-256 | Pins |
| --- | --- | --- | ---: |
| tensor_parallel | strict | `4665a3a8bf87ea3fc2e3ff2133d24ef7c36d0faaed8ab66115f29c227874b455` | 1841 |
| tensor_parallel | rep0 | `9aa08fd2b20ef29fb4ffc90f43e4e4f08cec880923cfb766ad7e74fae5510375` | 1841 |
| expert_replicas | strict | `2d2a166a52350d6e531523a7018c2ea3466f6764c73f9b52c444912473863580` | 1842 |
| expert_replicas | rep0 | `6db6ee9dac4000efe9e2ec9941c4c71bbe747a16257d06175c8a69eab32caa7e` | 1842 |

All four plans were prepared and checked, not registered or submitted. Their output and task-record paths are fixed in the archive. Both released native owners (TP `00c142c3-2a05-495f-877d-a90fdebfde47`, Expert `ef31152d-9814-42ba-8e96-316a32fcf87d`) fail `require_current_capture_sources` for `cmd.py`. Both fresh eight-card native previews also fail this exact downstream check: six prospective child commands select the candidate checkout, but the input qualification separately pins the historical checkout's `cmd.py`. All source files still match their own recorded hashes. Registering these previews cannot solve this reader refusal. This is independent of the measured CPU behavior. Keep the two reader inputs, their original SHA and the no-spend disposition intact.

Local CPU reproduction from `Y=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-d1-replay-prefix`; `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. Python 3.12.13 (`/data/ycfeng/envs/megatron-core020-cu130/bin/python`); target `/data/ycfeng/tmp/megatron-target-685fb8b`. Exclusive writers require previously absent output paths; original outputs are retained. Producer commands and comparison commands:

```bash
D=tests/integration/megatron_fidelity
R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
F=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/qwen-native-budget/tp-fake-rank2
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
TARGET=/data/ycfeng/tmp/megatron-target-685fb8b
export PYTHONPATH="$PWD/$D" CUDA_VISIBLE_DEVICES='' TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1
"$PY" -B "$D/probe_qwen_capture_prefixes.py" "$C/megatron/profiler/cmd.py" megatron/profiler/cmd.py "$R/phase_m_qwen_nonoverlap_20261209_rank1_capture_cost.json.gz" > "$F/resume-equivalence.json"
cmp "$F/resume-equivalence.json" "$F/prefix-equivalence-verified.json"
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B -m pytest -q --noconftest --disable-warnings tests/unit_tests/profiler/test_cmd*.py
"$PY" -B "$D/probe_target_gradient_buckets.py" --target-source "$TARGET" --output "$F/prefix-buckets.json"
"$PY" -B "$D/probe_target_qwen_parallel_replay.py" --target-source "$TARGET" --output-directory "$F/prefix-gloo" --report "$F/prefix-gloo.json"
"$PY" -B "$D/probe_target_parallel_metadata.py" --target-source "$TARGET" --output-directory "$F/prefix-meta" --report "$F/prefix-meta.json"
"$PY" -B "$D/dense_cpu_readiness.py" --case dense --output-directory "$F/prefix-registered-shared"
"$PY" -B "$F/prefix-publish-readiness.py"
for c in tensor_parallel expert_replicas; do for u in strict rep0; do "$PY" -B "$F/prefix-final-plans.py" "$c" "$u"; done; "$PY" -B "$F/prefix-native-check.py" "$c"; done
```

[CPU evidence, prospective plans, original refusal and review outputs](phase_m_qwen_20261209_d1_prefix_cpu.tar.gz), SHA `fda60cf72eddc1958b3159bd4b6502427b9ef5e48e4702b493b34d72936f5bb4`. AGY independent design decision for the prefix implementation: Gemini 4 Carbon Medium, plan mode, 180 s, exit 124, stderr `error: interrupted`, empty report; no verdict or resubmission. This does not close Ticket 09, numerical accuracy, MG or Phase C. No third D1 production repair.

**Native source reader and pricing.** The new reader for the two registered Qwen cases reconstructs the six torchrun commands and checks the exact entry scripts, execution root and profiler pins. The historical CPU qualification has a separately digest-registered plan: its original profiler files must still exist with their original bytes. Any third source or missing executed capture source is rejected. Both formal matrix and native analysis use this reader. Every prospective plan now uses the existing integration task directory for the budget and separate candidate scripts for execution. The candidate's own development preview is not the registered plan. The old native owners still fail for `cmd.py`. Five altered identities per case (missing executed CMD, swapped CMD, changed archive pin, unknown extra root, mixed entrypoints) were rejected. All three statically refrozen readiness dependencies are recorded; none was observed by the original CPU probes and no source was left unobserved in the new plan. No third change to D1 timing semantics.

| Case | Native plan / pins | Native limit from prior container + longest profile | Rank 1 strict observed / limit | Rank 1 rep0 observed / limit |
| --- | --- | --- | --- | --- |
| tensor_parallel | `5a669b227937579ba4aa6503d19e6324e0e2bf4dd21bce1ec2fcf916e9f0d89a`, 1841 | 2371 + 676.356 s → 55 min; 8 GiB | 863 s, 43,098,865 B / 20 min, 64 MiB | 547 s, 322,518,928 B / 25 min, 512 MiB |
| expert_replicas | `cab3e7e02473f5b331ea69396449d1d60cb6ae63e0d4a2652283d371a45973d7`, 1842 | 2120 + 607.320 s → 50 min; 6 GiB | 322 s, 24,163,479 B / 20 min, 64 MiB | 446 s, 188,625,106 B / 25 min, 512 MiB |

Canonical plans and prices: [raw verification, scripts and complete six plan previews](phase_m_qwen_20261209_d1_native_reader_cpu.tar.gz). The native limits are stop prices, not guarantees. Only attempt 0 per plan. As with the previous eight-card pair, release one at a time; rep0 remains conditional on its own strict verification. From the candidate directory, with the environment above: `$PY -B "$F/prefix-read-native.py" tensor_parallel` and the same command with `expert_replicas`. From the integration directory: `python3 -B "$F/prefix-prices.py"`. Compared original plan/business/verification/owner and verified totals; the prices use final recursive inventory, not last polled storage. `--basetemp="$F/prefix-native-public-tests" $TEST` is a worker-traversable directory (`$TEST=tests/unit_tests/profiler/test_target_native_reference_identity.py`); `timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B -m pytest -q --noconftest --disable-warnings --basetemp="$F/prefix-native-public-tests" "$TEST"`: 13 tests passed in 0.16 s. Initially 11 passed and two failed: one Dense fixture looked in the empty output directory for source records and asserted a superseded directory; the other used private pytest ancestors. Bound the fixture to the original records for this checkout and supplied a traversable temporary parent. No production fallback added. AGY read-only native-reader design review (180 s, exit 124, empty stdout, stderr `error: interrupted`); no verdict or repeat.

Integration delivery: candidate `32947a131e53d431bab870f11af4e90533658a43`, base `279ca99e18d012f63771aa89d6afc6fe822589b4`. [Five-file source patch](phase_m_qwen_20261209_d1_prefix_source.patch) SHA `159178f5e138f300fbb8cc46c75a6a22111aaef33d6f27e864cd3f10b73d93c8`. Applying to an isolated Git index initialized at the base reproduced the candidate `tests/` and `megatron/` trees exactly. The integration checkout keeps its original capture source.

Reader delivery `2c5547fca8eeb0438f72245d55dde64a900c4314` on `32947a131e53d431bab870f11af4e90533658a43`: [four-file source/fixture patch](phase_m_qwen_20261209_native_capture_checkout.patch), SHA `9b5b5385c069aec04add0a17bdc2af89d7cf97f229179fb3af6ddde813c944b4`. Reapplying the patch recreated the candidate tests tree exactly.
