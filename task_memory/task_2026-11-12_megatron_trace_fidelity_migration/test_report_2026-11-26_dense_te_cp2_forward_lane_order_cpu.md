# Test report: `dense_te_cp2` forward lane order and its numerical binding on CPU (ticket 03)

| Date | Change |
| --- | --- |
| 2026-11-26 | First version: lead's acceptance reruns of commits `7352cd5` (lane order) and `8184b8d` (numerical entry point). |

## Scope

Review `0cc4bf8d` finding F004: the simulator composes the two forward attention lanes of a rank
serially in issue order when the measured regime of the run qualifies, and the numerical entry
point applies that policy. Everything here is CPU work on fixtures and on the two real two-step
pilot profiles. **Which serial policy holds natively when a peer is late is not measured**;
review `bf6c98bb` requires a separate native diagnostic for it. No ticket 03 criterion is ticked
by this report.

## Environment

- Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`, commits
  `7352cd5` and `8184b8d`.
- `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B` (Python 3.12.13), `CUDA_VISIBLE_DEVICES=`.
- Variables from `/data/ycfeng/tmp/codex-implement/58b6ee2d-21ee-4568-91e9-b292383636a1/run-env`
  (`W P H I L N`), scratch `S=/data/ycfeng/tmp/cp2-budgets-accept-1125`, `TMPDIR=$S/tmp`.

## Checks rerun by the lead

| # | Command | Passing condition | Actual at `7352cd5` | Actual at `8184b8d` | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | `builtin cd "$TMPDIR"; "$P" -B -u "$H/probe_context_budget.py" --directory "$S/<fresh>" --structural-directory "$N"` | exit 0 | exit 0 | exit 0 | PASS |
| 2 | `REQUEST_LOG="$S/<x>.calls" PYTHONPATH="$I/charge-observer:$PYTHONPATH" "$P" -B "$L/native_replay.py" "$W" "$N" "$S/<fresh>"` | prints the structural step time 411.97 ms | 411.97 | 411.97 | PASS |
| 3 | `"$P" -B -m pytest "$W/tests/unit_tests/performance/test_nsys_launch_oracle.py" "$W/tests/unit_tests/profiler/test_context_attention_simulation.py" -q -p no:randomly -p no:cacheprovider --basetemp=<fresh>` | all pass | 46 passed | 48 passed | PASS |
| 4 | `"$P" -B "$H/context_budget.py" --case dense_te_cp2 --report-only --profile /data/ycfeng/tmp/cp2-pilot-20261125/diag/rank<r>/samples/business.json /data/ycfeng/tmp/cp2-pilot-20261125/diag/rank<r>/diagnostic.sqlite --output <fresh>` for ranks 0 and 3 | exit 0; 64 of 64 forward invocations serial in issue order | exit 0; 64 of 64 on both ranks | not rerun (implementer: unchanged) | PASS |
| 5 | `git diff --check`; changed files inside the assigned list | clean | clean (7 files) | clean (5 files) | PASS |

Logs: `$S/f4a1925-*` (`7352cd5`), `$S/ad2000-*` (`8184b8d`).

## Checks reported by the implementer and not rerun by the lead

| Check | Reported result | Source |
| --- | --- | --- |
| Model fixture (post 2 ms, partials 4/3 ms, corrections 2/1 ms), join for a release at 3 ms / 12 ms | independent streams 9 / 16 ms; queue-held 12 / 18 ms; ready-stream 12 / 16 ms | `codex-implement-c783f587-d316-47c8-9f64-b877f404ec39/implementation.md` |
| Two synthetic four-rank budgets (2,560 forward invocations each) frozen and rebound with different release observations; 160 held-out parent comparisons each | pass | same |
| Both serial budgets through the real numerical entry point: exported policy equals the bound one; 256 forward joins and 256 local correction starts equal an independent calculation; 768 transfers | pass for both policies, early and delayed | `codex-implement-fa360652-16bd-4b1f-aa35-8f24517b60af/implementation.md` |
| Budget without regime, without one rank's release control, with mixed controls | each refused, exit 1, no report (the lead read the refusal log) | same, `refusals.log` |

## Limits

- The replay's dependency on the peer tensor is a stream event wait whose copy always completed
  330 to 778 µs before it was needed, so no measurement here shows behaviour under a late peer.
- Review `bf6c98bb` showed that the present selector accepts three constructed timelines as
  `queue-held` that are really other mechanisms (post-held, host-held at the drain, failed sham).
  A correction is assigned (`codex/assignment_cp2_peer_dependency_edges_1126.md`); until then no
  serial budget may be frozen for formal use.
- Prices are still GPU-active unions (artifact format 4); the elapsed-time price source of review
  `0cc4bf8d` F001 is not connected.
