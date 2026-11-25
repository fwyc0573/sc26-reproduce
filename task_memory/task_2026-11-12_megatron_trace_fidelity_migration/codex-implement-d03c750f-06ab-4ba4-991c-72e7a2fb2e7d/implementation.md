**Replay-consumption verification: PASS on all seven acceptance criteria.** All four reported defects reproduced against `ff15c82`. The identical 23 regression cases gave **19 failed, 4 passed** before and **23 passed** after. The four cases that already passed are valid admission forms. Complete rank timelines were byte-identical for hook-triggered metadata (**49.34 ms** on both sides) and clean non-overlap (**49.83 ms** on both sides). No control required a source correction.

**Scope and comparison.** The working root was `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-fidelity`, branch `trace-fidelity-replay-fidelity`. Authorized project paths were `megatron-sim-engine/`, `tests/`, and `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/` for the report. This verification made no project-file changes. The four source/test edits, the two untracked assignment briefs, and the previous executor’s task directory were already present. Neither protected sibling worktree was used. The supplied round-trip script hardcodes one of those siblings, so I used the repository’s own `synthetic_traces`, `prepare_sample`, and real scheduler instead.

`before` was a separate detached checkout of `ff15c823efd8084938c259b2539c6e87b67f3651` under private scratch; `after` was the uncommitted working tree. The direct controls verified the loaded simulator’s source path. Both sides read the same 67 prepared input files. The baseline source and inputs were filesystem read-only for the per-item runs. The input SHA-256 manifest matched after replay, and the baseline checkout remained clean.

**Commands and environment.** These variables identify the exact runner, logs and timeline files:

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-fidelity
S=/data/ycfeng/tmp/codex-implement/d03c750f-06ab-4ba4-991c-72e7a2fb2e7d/verification
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
```

`$S/run.sh` uses `"$P" -B` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=`, `PYTHONDONTWRITEBYTECODE=1`, `MASTER_ADDR=127.0.0.1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, and `TMPDIR="$S/tmp"`. The baseline was created with `git -c gc.auto=0 clone --quiet --local --shared --no-checkout -- "$W" "$S/before"` followed by `git -C "$S/before" -c advice.detachedHead=false checkout --quiet --detach ff15c823efd8084938c259b2539c6e87b67f3651`. No Git state was changed in the working tree. `sh "$S/run.sh" after prepare` produced the shared inputs once.

For each item below the exact commands were `sh "$S/run.sh" before N` and `sh "$S/run.sh" after N`, with `N` equal to the item number. Full stdout and stderr are in `$S/transcripts/{before,after}-N.{out,err}`; the raw scheduler logs are under `$S/output/{before,after}/`. The direct probe prints the observed result, including expected exceptions. The separate pytest runs assert the required behavior.

**1. PP1 no-pipelining refusal — PASS.** In `megatron-sim-engine/src/core/simu_engine.py:5823`, schedule construction detects buckets triggered by the PP1 wait before it collects them. It names the unsupported strategy instead of attaching records the dispatcher cannot replay. This preserves the decision not to add a second dispatcher.

| Control (`N=1`) | Before: observed output | After: observed output |
|---|---|---|
| Three hook buckets plus one self-launch per rank | `completed (emitted,still_attached)=[(3, 1), (3, 1)]` | `ValueError: no-pipelining replay does not support self-launched DDP overlay records on rank 0, trigger_cmd_uid=wait-r0` |
| Self-launch only | `ValueError: dp_allreduce wait op wait-r0 has no paired DDP overlap comm records` | `ValueError: no-pipelining replay does not support self-launched DDP overlay records on rank 0, trigger_cmd_uid=wait-r0` |

Both before-side construction tests failed with `DID NOT RAISE`; the old self-only error occurred later, at dispatch. Both construction tests passed after. The valid PP1 hook-only control still emitted three buckets per rank and retained identical timelines (item 5).

**2. Trigger, emission and wait consumption — PASS.** `TimelinesManager._register_ddp_bucket_finish` and `_consume_pending_ddp_overlap_finish_times` (`simu_engine.py:957`, `:962`) retain rank-scoped bucket identities until a wait consumes them. `_validate_ddp_bucket_replay` (`:633`) compares the original input against the emitted operations and checks both trigger and resolved wait after dispatch. `_validate_trace_overlay_state_consumed` (`:6213`) identifies unmatched triggers at collection. A matching sibling can no longer hide a bad bucket.

| Control (`N=2`) | Before: observed output | After: observed output |
|---|---|---|
| Correct sibling plus absent wait, on ranks 2–3; same output for metadata and native | `completed step=80.48 rank=2 optimizer_start=45.00 fake-r2-b1_finish=80.48` | `ValueError: Unconsumed DDP overlap trace overlay remains for rank 2: bucket fake-r2-b1 (dp_allreduce_iter5_buffer0_bucket1), unresolved wait_cmd_uid=absent` |
| Unlabelled hook wait, keyed | `completed step=49.34 rank=0 optimizer_start=48.84 fake-r0-b2_finish=46.51` | `ValueError: Unconsumed DDP overlap trace overlay remains for rank 0: bucket fake-r0-b0 (dp_allreduce_iter5_buffer0_bucket0), unresolved wait_cmd_uid=wait-r0` |
| Unlabelled hook wait, unassigned | `completed step=49.34 rank=0 optimizer_start=48.84 fake-r0-b2_finish=46.51` | `ValueError: Unconsumed DDP overlap trace overlay remains for rank 0: bucket fake-r0-b0 (dp_allreduce_iter5_buffer0_bucket0), unresolved wait_cmd_uid=None` |

The direct sibling control uses a one-billion-element second bucket to expose the original 45.00 versus 80.48 ms ordering. The persistent regression also catches the stale UID with ordinary equal-sized buckets. All nine item-2 pytest cases failed with `DID NOT RAISE` before and passed after, including duplicate input identity, stale PP1 simulate/profile waits, a missing profile trigger, and a filtered bucket with no emission.

**3. Observation admission — PASS.** `DDP_BUCKET_OBSERVATIONS` and `validate_ddp_bucket_observation` (`simu_engine.py:111`, `:117`) define and enforce domain, Boolean flag and outcome together when `Operation` ingests a bucket. The control calls the real `process_mg_files` parser on a single record, so rejection does not depend on later scheduling.

For `N=3`, the before output was `admitted fake-r0-b0` for **all ten** inputs. The after output remained `admitted fake-r0-b0` for `(actual, False, completed)`, `(metadata_only, True, completed)`, `(metadata_only, True, launch_only)`, and `(domain omitted, True, status omitted)`. The other six after outputs were:

```text
3 ('actual', False, 'failed'): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=actual, metadata_only=False, status=failed
3 ('metadata_only', True, 'failed'): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=metadata_only, metadata_only=True, status=failed
3 ('unknown', False, 'completed'): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=unknown, metadata_only=False, status=completed
3 ('actual', True, 'completed'): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=actual, metadata_only=True, status=completed
3 ('metadata_only', False, 'completed'): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=metadata_only, metadata_only=False, status=completed
3 ('actual', False, None): ValueError: Invalid DDP bucket observation on rank 0: fake-r0-b0 timing_domain=actual, metadata_only=False, status=None
```

Item-3 pytest: **6 failed, 4 passed → 10 passed**. The changed behavior is confined to the six invalid forms exercised here; the four supported forms kept their behavior.

**4. Expanded finalize interval and embedding order — PASS.** `ExpandedDDPWait` and `_ddp_trigger_duration` (`simu_engine.py:133`, `:851`) preserve the captured extent used to place launches even when expansion zeros the scheduled parent duration. `extract_sub_operations` and `add_sub_ops_according_to_profile_dict` (`:5115`, `:5262`) use the child call-entry timestamp, separate the prefix from post-DDP work, and exclude the observed child call interval from trailing compute. `IndividualTimeline` (`:401`) preserves the dependency through the child to the optimizer. No published record field changed.

For `N=4`, **both** before runs produced `ValueError: ddp_grad_comm overlay record dp_allreduce_iter5_buffer0_bucket0 has negative launch offset -0.1`; neither had a valid step time. After stdout was:

```text
4 child-False: step=49.62 rank=2 wait_start=44.61 bucket=[44.71,45.00] offset=0.10 embedding=[45.00,49.10] optimizer_start=49.12
4 child-True: step=49.63 rank=2 wait_start=44.61 bucket=[44.71,45.00] offset=0.10 embedding=[45.00,49.11] optimizer_start=49.13
```

`False` means absent base; `True` means explicit 0.20 ms base. In both, the bucket launches **+0.10 ms** into the wait, the single embedding reduction starts after the bucket finishes, and the optimizer follows the embedding by the recorded **0.02 ms** tail. The two fixtures also differ in domain and observed child duration (0.01 versus 0.00 ms); the 0.01 ms difference between their step times is not a measurement of the effect of the base field alone. Both pytest cases failed before and passed after, with order and multiplicity asserted on all four ranks.

**5. Unchanged complete timelines — PASS.** `sh "$S/run.sh" before 5` and `sh "$S/run.sh" after 5` used the same trace and schedule files. Each digest covers the ordered array of full rank records: every exported compute and communication operation, bucket metadata, rank totals and counts, plus every operation in `final_merge_timeline` in scheduler order. Each merged list was checked against the combined stream counts. Serialization was UTF-8 `json.dumps(..., sort_keys=True, separators=(',', ':'), allow_nan=False)` with array order preserved; hashing was SHA-256. `cmp` returned 0 for each complete serialized timeline and for the two reports of per-rank hashes.

| Input | Step before → after (ms) | SHA-256 before | SHA-256 after |
|---|---:|---|---|
| PP2 hook-triggered metadata | 49.34 → 49.34 | `6d905cb38683ff96fc5d333e34edc44a77972c4b891b9040b86d108a29e506b2` | `6d905cb38683ff96fc5d333e34edc44a77972c4b891b9040b86d108a29e506b2` |
| PP2 clean non-overlap | 49.83 → 49.83 | `0aacff56321692dfb5c70cce8df780b34855de2d94bed9d3c6c6f0fdce1a66ad` | `0aacff56321692dfb5c70cce8df780b34855de2d94bed9d3c6c6f0fdce1a66ad` |
| PP1 hook-only | 125.90 → 125.90 | `7834ec228cdf514c5d424cf4f498afc279b95e5fc788df27d15743650002eeb5` | `7834ec228cdf514c5d424cf4f498afc279b95e5fc788df27d15743650002eeb5` |

| Input | Rank | Finish ms | Operations | Per-rank SHA-256, identical before and after |
|---|---:|---:|---:|---|
| PP2 hook | 0 | 49.34 | 25 | `fe6085bc2a75a305795ed41a27ce7ad3901359961c20bf523bbec8b491fe5172` |
| PP2 hook | 1 | 49.34 | 25 | `59d791e4fde9d5aaa9d39960ee2e0dd9f50fa48562b9e9021b8e33979c38b05d` |
| PP2 hook | 2 | 45.31 | 23 | `c40d42c0dd5745320de5d1553b0798001fb635fc0cb88e5f26ca24b0fb80f02b` |
| PP2 hook | 3 | 45.31 | 23 | `582de6f0eb8594cffbec774f87333daec7efd13d7486b7232bb4a916a45cbc20` |
| PP2 clean | 0 | 49.83 | 22 | `ccafc43261bbc665cfd3ac701fd4dc233e77b64dac48c442efad7dc81aaf1bbb` |
| PP2 clean | 1 | 49.83 | 22 | `a5856d720834b4d3ed66dfa25e50f6ff0710d81dce9fdd81a9cf37227cec39aa` |
| PP2 clean | 2 | 45.83 | 22 | `4b0a5a5283273cd97a5a90b321d1342d8ae23924f0d7877a6f9c7d63e99e0dce` |
| PP2 clean | 3 | 45.83 | 22 | `9c49d71f38d4b27a40766d373d53c4acc0864fc0f1126a7af3b346498bb52e5a` |
| PP1 hook | 0 | 1025.90 | 17 | `8f64c728ec7b2aaeb45d8164f04a64e7c8401fc0774e3640f78ca19c7a9ee880` |
| PP1 hook | 1 | 1125.90 | 17 | `fc5ba14c71d6a3553929ac4d382acf674298b424729ed95b185c87e23d7c7e33` |

PP2 hook bucket counts stayed `3/3/1/1`; clean counts stayed `0/0/0/0`. The PP1 fixture starts its ranks at 1000 and 1100 ms: each rank spans 25.90 ms; the all-rank envelope is 125.90 ms on both sides. Exact comparison commands:

```sh
for t in hook clean pp1-hook; do cmp "$S/output/before/$t.timeline" "$S/output/after/$t.timeline"; done
cmp "$S/transcripts/before-5.out" "$S/transcripts/after-5.out"
(cd "$S/inputs" && sha256sum --check --quiet "$S/input.sha256")
```

**6. Tests — PASS against baseline.** I ran `sh "$S/run.sh" before tests` and `sh "$S/run.sh" after tests` with a byte-identical copy of the edited profiler test file and each side’s own simulator imports. The seven new functions produced `19 failed, 4 passed, 30 deselected, 1 warning` (expected exit 1) and `23 passed, 30 deselected, 1 warning` (exit 0). The baseline failures were 17 `DID NOT RAISE` and two actual `negative launch offset -0.1` errors. Logs: `$S/before-tests.log` and `$S/after-tests.log`.

The broader suites were **not rerun in this turn**. Claude’s supplied result for `pytest tests/unit_tests/profiler -q -p no:randomly --continue-on-collection-errors` was `23 failed, 781 passed, 1 error` before and `23 failed, 804 passed, 1 error` after: the same failures and collection error, plus 23 passes. Claude also reported **90 passed** across the gradient-finalize compute, DDP slowdown integration and unit, and target-overlap profiler files.

**7. Files and scope — PASS.** `git diff --check` passed. `git diff HEAD --name-only -- megatron ':(glob)**/*.json' requirements.md ':(glob)**/requirements.md'` returned no paths. `git status --short --branch` showed the same four modified tracked files and pre-existing untracked task artifacts; the previous executor’s untracked `execution.json` was already present and untouched. The tracked diff remained **309 insertions, 91 deletions**:

| Pre-existing modified file | What Claude should inspect |
|---|---|
| `megatron-sim-engine/src/core/simu_engine.py` | The four behavior changes above, particularly where a wait marks an emitted bucket resolved and how the expanded wait preserves the child-to-optimizer dependency. |
| `megatron-sim-engine/tests/integration/test_simu_engine_ddp_slowdown_integration.py` | The manager fixture uses the new storage; `test_cross_rank_reused_uid_has_rank_local_slowdown_state` at line 771 consumes each rank’s wait and checks its actual finish times. |
| `megatron-sim-engine/tests/unit/test_simu_engine_ddp_slowdown.py` | The offset-based replay test at line 611 verifies the finish returned to the wait rather than inspecting the old private list. |
| `tests/unit_tests/profiler/test_target_overlap_simulation.py` | Seven new test functions beginning at lines 166, 179, 190, 204, 222, 273 and 292 cover the 23 cases compared above. |

**Handoff.** No implementation blocker or new design decision remains for this slice. For a review rerun, use the paired `tests` commands for regression sensitivity and the paired `5` commands plus `cmp` for unchanged timelines. These CPU controls establish replay behavior on the specified inputs. They do not establish the 5% compute or 10% whole-step native accuracy thresholds. Capture-clock alignment (F002), collective peer ordering (F004), the independent wait floor (F006), and pipeline-send ordering (F007) remain outside this assignment. No GPU run, receipt update, commit or task-record update was performed.
