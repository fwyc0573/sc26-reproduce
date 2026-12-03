# A/B/C consolidation verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded A's47 targeted passes and the reviewed B/F031 resolution, including the sole P2 remediation and narrow verification; retained all measurement/source-admission limits. |

## Stage A into C

Lead command: `git -C .worktrees/trace-fidelity-cp2-consolidation merge --no-ff --no-commit face20a93e885308d38732a88ef4aa2c6bc3ebe9`, starting from C `0c01084`. Expected no double-modified paths from the inspected merge-base; actual merge is conflict-free. This is an intermediate integration step, not F031 acceptance.

Environment: scratch CWD `/data/ycfeng/tmp`; Q `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6); `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. `PYTHONPATH` is the existing `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages` followed by C's integration, simulator and performance directories.

Exact check:

```bash
WC=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
F=$WC/tests/unit_tests/profiler/test_cp_p2p_benchmark.py
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -B -m pytest -p no:cacheprovider -q \
  "$F::test_profile_chain" \
  "$F::test_owned_work_activity_order" \
  "$F::test_explicit_work_instance_history" \
  "$F::test_work_api_and_activity_targets"
```

Expected actual A caller and its causal history contracts remain valid after entering C. Actual **PASS: 47 parametrized cases in 30.07 s**. No broad A/B/C suite, GPU allocation or new hypothetical mutation case was run.

Packaging guard found sixteen historical `codex-*` files already tracked in A that Git automatically staged in the merge. They are excluded from the C index as requested, with their working files and original published A ancestry preserved; none is deleted from disk. The spending-evidence module is newly imported into C with exactly the published A bytes, not edited, and both approval sets remain empty.

The only C file pinned by active B successor calibration is the historical structural submission receipt ending `20261126cp2s4096pp4detinputs.json`, SHA-256 `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`; it must remain unchanged through all integration stages. B worktree itself is not edited by this work.

## Stage B into C — bounded lead acceptance

The existing merge is `git merge --no-ff --no-commit dad3653`, started from A merge `45da2ed`; it was not aborted or replaced. Executor `05f0fb59` resolved the eight actual overlapping files and four direct dependants/tests, preserving both caller timing meanings and exact historical provenance. `test_report_2026-12-03_f031_integration.md` records the exact P/Q commands and results:71 distinct cases,2160/2160 authentic A endpoint comparisons and unchanged CP1/CP2 allocation admission16/56. The long pilot's actual release/qualification path was exercised; a generic short positive does not substitute for that evidence.

Original independent review `351c139b` raised one P2 for four fixed51 manifest assertions, without another evidenced core-contract defect. Its attempted check hit the genuine old-marker guard first; preserve that failure. Executor `ecf72e75` changed only those test assertions and scoped test-local output isolation. The existing Q command for `test_registered_run_freezes_complete_reader_manifest` passed both parameters in8.76s; four static/positive expression checks passed. New narrow verifier `41b44073` inspected only that finding after the original reviewer's session expired and found it resolved. It did not rerun historical mutation cases or the combined review.

**Lead decision:** accept the bounded F031 CPU resolution and P2 closure for normal merge/publication. Do not infer full Criterion2 or any measurement/spending acceptance. The authentic historical A CLI still correctly refuses the merged reader's current-source mismatch; the2160 endpoint comparison is not full CLI admission. A's negative capture, B's negative clock calibration, C5's measured-component bounds and empty approvals remain distinct.

Lead packaging staged47 intended paths, including the twelve scoped resolution/dependant paths and required records. Python3.10.6 parsed all24 staged Python files. Both protected receipts, the unverified `long_fit_pilot2.json`, A-identical spending code, empty approval sets and five checked/four open criteria passed; credential-value/private-key scans and forbidden-path checks passed. The first `git diff --cached --check` refused one extra blank line at the review document's EOF (exit2); removing that blank line alone made the check pass. No production or test behavior changed in this packaging correction.

The existing merge completed as **a16b004b0ed9251ac8cce504307d7003821a3d4b**. B's artifact-only successor entered conflict-free as **2abcc9fb48c7d4060cfc2449261002d06064d828**: exactly10 files, all byte-identical to B, zero test/source difference from a16b004. The index has no unresolved entries and MERGE_HEAD is absent. No broad verification was repeated for artifact-only integration.

Exact Git checks/publication commands, from the repository root with `C=.worktrees/trace-fidelity-cp2-consolidation`:

```bash
git -C "$C" diff --cached --check
git -C "$C" ls-files -u
git -C "$C" commit -m "Merge Track B and reconcile A B C timing and provenance contracts"
git -C "$C" merge --no-ff a40e63d -m "Merge reviewed negative calibration evidence into consolidation"
git -C "$C" diff a16b004 HEAD -- tests
git -C "$C" diff --check 0c01084 HEAD
git -C "$C" push origin HEAD:refs/heads/trace-fidelity-cp2-consolidation
git ls-remote --heads origin refs/heads/sc26-ae-functional refs/heads/t05-p2p-32mib refs/heads/t05-late-peer refs/heads/trace-fidelity-cp2-consolidation
```

Expected: normal ancestry-preserving publication, unchanged main/A/B identities, no prohibited new paths and no tracked working changes. **PASS:** remote C=`2abcc9fb48c7d4060cfc2449261002d06064d828`, B=`a40e63d5a5b8c22c2e08015c897f1e793d0118a6`, A=`face20a93e885308d38732a88ef4aa2c6bc3ebe9`, main=`f43a0510bf2468c615f53e0848041f63c1f74748`. The local main is also unchanged. Original untracked codex/cold1/intermediate files remain on disk and unstaged. A final record-only commit carries this publication evidence; no further GPU work or A-control preparation was performed.
