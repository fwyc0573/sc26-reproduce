## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Completed the single bounded Track C r12 review, including final executor evidence reconciliation and independent read-only P/Q consumer checks. |

# Track C r12 independent review

## Findings and decisions

**No findings. Verdict: `no_findings`.** No demonstrated source, genuine H800/Nsight-evidence, or required operational defect blocks this Track C closure.

1. **Safe to append the formal closure commit and push the approved public development branch: YES.** Preserve published `3cc09ab9e5588833c59b0a1984d20f4ffbfa13f4` as an ancestor; append an ordinary commit and use a non-force push to `origin/trace-fidelity-cp2-consolidation`. Do not reset, replace or amend the WIP, or change `origin/sc26-ae-functional`. The existing candidate is already published; this closure packages the verified supplement, this review, and lead-owned acceptance records, not `codex-*`, `*cold1*`, or unrelated intermediates. This review did not commit or push.
2. **Ticket 05 Criterion 5 allocation-bound closure: PASS.** The existing registry and `unit_contract` admit the genuine all-rank deterministic `op1128a/cold2` evidence: CP1 **16/16** units and CP2 **56/56**, all below **105 minutes**. This is not formal runtime/timing acceptance, spending approval, or completion of Ticket 05.
3. **Demonstrated blockers: NONE.** The expected 25 legacy non-passing tests, the narrowly scoped verifier continuation, and the remaining A/B measurements are described below; none is a new C5 defect. Ticket status remains lead-owned and was not edited by this reviewer.

## Scope, prerequisite and reviewer identity

- Worktree `WC`: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Task directory `T`: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration` under WC.
- Reviewed published WIP: `3cc09ab9e5588833c59b0a1984d20f4ffbfa13f4`, directly over `61310c53f5b1df3f129e677a6731c0f945e724d9`.
- Candidate: the exact 206 paths in `/data/ycfeng/tmp/verify_wc_r12/files206.txt`: 13 test/harness/documentation paths, 192 sealed JSONs and `test_report_2026-11-29_operand_pilot_bounds_cp1_cp2.md`. The other three WIP paths are historical task records, not unreviewed code. Concurrent lead-owned requirements/plan/progress/ticket edits are outside source scope.
- Executor evidence root `S`: `/data/ycfeng/tmp/codex-implement/8938460a-f105-4043-ade5-12be909385f6/r12`.
- Reviewer scratch `R`: `/data/ycfeng/tmp/review_track_c_r12_20261203`.
- The required result file was read after publication: `/home/brainpp/.local/state/codex-implement/requests/8938460a-f105-4043-ade5-12be909385f6/result.json`, followed by `T/codex-implement-8938460a-f105-4043-ade5-12be909385f6/implementation.md`. No final acceptance was inferred while that prerequisite was absent.
- This is the **same single direct `general-purpose` review**, using configured model `custom/gpt-6-astra`, effort **high**, not xhigh. The legacy handoff's references to a subsequent Claude/xhigh review are superseded by the user's local-delegation instruction. No Codex CLI or further delegation was used.

All 13 changed implementation/test paths were inspected in the earlier stable-code phase, including the full test diff. Final reconciliation read the Section 14 supplement, complete `part1.log` and `part2.log`, `part2_tail.log`, `postflight.log`, and the adapted runner/legacy-tail logic. No additional mutation sweep was run.

## Criterion 5 evidence and actual emitted bounds

| Evidence | CP1 deterministic S4096 PP4 | CP2 deterministic S4096 PP4 |
| --- | --- | --- |
| All logical ranks | 0–3 | 0–7 |
| Native recording | `exp-1128-235350-035259` | `exp-1128-234131-228920` |
| CPU qualification | `exp-1129-000003-624024` | `exp-1128-235350-705010` |
| Unique released cold singleton workers | 20, all five modes per rank | 40, all five modes per rank |
| Profile-bearing worker slots | 8 | 16 |
| Admitted units | 16 unsplit | 8 strict + 48 repetition parts = 56 |
| Maximum admitted minutes | **78.93862502301843** | **101.0329101965063** |
| Headroom below 105 minutes | 26.06137497698157 | 3.9670898034937068 |
| Recomputed slowest reader, MB/s | 411.2357150745117 | 144.49991572994924 |
| Independent component arithmetic checks per interpreter | 640 | 1,304 |

Every rank uses its own measured worker role, not short/default-case bounds. CP2 has **24 unsplit repetition units over the cap**, each partitioned into `['off', 'on']` and `['on_nvtx', 'on_nsys']`; the eight strict units remain unsplit. The actual returned contract preserves strict dependencies and the measured partition. Both archived reports remain `blockers={}`, `pilot_steps=2`, `formal_eligible=false`.

The independent check recomputed the reader minimum and every admitted component from the emitted worker measurements: startup, projected operand reads, compute/live checking, metadata and strict-dependency verification, transitions, final-step costs, profile flush, publication, and the 120-second per-unit identity wait. Component inventories and sums matched. It also reopened all worker owner/plan/measurement triplets and native/CPU input receipts, checked their pins and released identities, and reproduced both complete report byte streams through the actual CLI.

Report files under T:

- `target_dense_te_cp1_s4096_pp4_det_operand_pilot2_op1128a_cold2_bounds.json`: **1,226,367 bytes**, SHA-256 `5d220684733cdd965b533dc5ff32d4ce1c4f7254cb428e92293f415407cd7406`; projection SHA-256 `ef287b405e3ce865df0cba0aad865a2480b17e22277bc4192c85497c192af4d2`.
- `target_dense_te_cp2_s4096_pp4_det_operand_pilot2_op1128a_cold2_bounds.json`: **2,600,829 bytes**, SHA-256 `eed28a7de0df5d71b10770b52b8c0d3ee6db73948094e7594345a98dffd0d827`; projection SHA-256 `050c7fbfcc0fc74258288a9da966299e0aabdec721fda0d2ccd0e0399e9cd264`.

Inspected implementation anchors are `tests/integration/megatron_fidelity/target_timing_cases.py` (`SealedAllocationBounds`, `_cold_allocation_bounds`, registry entries), `target_dense_timing_matrix.py` (`unit_contract`), `operand_pilot_evidence.py` (`measured_bound`, `verify_projection`, `CheckoutBinding`), and `operand_pilot_bounds.py` (component projection, split construction and complete stdout write/flush). Evidence is also directly visible at **`S/part1.log:18–30`**, not only in report wording.

## Full verification accounting: completed, but not all green

The full required checks completed across the recorded runs. **The first Part 2 invocation did not pass literally.**

| Check reused from executor evidence | Exact result |
| --- | --- |
| Part 1 | Complete `TRACK_C_R12_PART1_ALL_PASS` at `S/part1.log:186`; genuine P/Q × visible/hidden reads each consumed 192/192 manifest files, 180/180 worker triplet files once, and refused 10/10 excluded case/API combinations. |
| Focused P/Q pytest | Each interpreter: 12 passed / 276 deselected, then 30 passed / 285 deselected. |
| Relocated matrix | 126/288 collected; all eight P/Q × visible/hidden × umask 022/077 runs: **126 passed, 162 deselected** each. |
| Worktree P, both umasks | **315 passed** each. |
| Worktree Q, both umasks | **307 passed, 8 deselected** each. |
| P neighbors and long-context | **527 passed** and **9 passed**. |
| Legacy suite | **8 failed, 91 passed, 17 errors**, expected pytest exit 1. All 25 literal failure/error summary lines match the historical r4 baseline after the legacy-only continuation. |
| Total, 19 final pytest invocations | **2,963 passed, 2,434 deselected, 8 failed, 17 errors**. These are repeated environment invocations, not unique tests; process-level probes are separate. |

`S/part2.log:323–329` preserves the initial legacy comparison failure, `AssertionError: (25, 25)`. Inherited `CI=1` caused pytest to append reason text to its short-summary lines. The continuation used `env -u CI bash "$S/run_part2_legacy_tail.sh"`; it reran only those two legacy files with the historical output format. The **unchanged literal 25-line comparator** passed, then 13/13 hashes passed and the final marker was emitted (`S/part2_tail.log:1–20`). The preceding passing matrix was not repeated for this repair. The reviewer independently compared the final raw 25-line signature with `/data/ycfeng/tmp/verify_wc_r4/pytest_p_legacy.log`; equality was exact.

`S/postflight.log:22–41` enumerates the 19 pytest invocations, aggregate denominator and final candidate integrity. Reviewer reconciliation independently reproduced those totals; it did not replace the expected legacy failures with an all-green claim.

### Strace and output evidence

All **19 executor raw trace hashes** passed recheck. Direct trace inspection confirmed:

- The hidden P file trace contains **61,086 post-exec lines**, with zero mentions of either producer checkout.
- All 18 P/Q open-family traces contain zero `libcuda.so` matches. WC-hidden stages have zero original-WC matches; WC-visible stages intentionally read WC.
- F1001 checked **88 subprocesses**: 48 limited writes returned nonzero with the exact 65,536-byte prefix; 32 exact-capacity writes returned complete pinned bytes; eight tampered reconstructions returned no stdout. Existing evidence covers P/Q, both cases and both checkout views; these historical fault probes were not rerun by the reviewer.

Raw counts and scope are in `S/postflight.log:1–21` and the Section 14 trace table. The fresh synthetic cold3 CP2 result of 32 units is correctly distinguished from the **genuine cold2 result of 56 units**.

## Independent checks run in this review

Exact retained scripts and commands:

```bash
R=/data/ycfeng/tmp/review_track_c_r12_20261203
bash "$R/run_consumer_review.sh"
/data/ycfeng/tmp/stepmind-env/bin/python -B "$R/audit_evidence.py" > "$R/audit_evidence.log" 2>&1
```

`run_consumer_review.sh` records the complete bwrap/strace invocation. It uses the executor's byte-checked package at `/opt`, hides WC, the historical producer checkout and CUDA compat directory, disables network and bytecode, sets `CUDA_VISIBLE_DEVICES=''`, and writes only to R. P is `/data/ycfeng/envs/megatron-core020-cu130/bin/python` **3.12.13**; Q is `/data/ycfeng/tmp/stepmind-env/bin/python` **3.10.6**. The pinned target `/data/ycfeng/tmp/megatron-target-685fb8b` remains first on `PYTHONPATH`. No installs or GPU/cloud operations were performed.

Results:

- `R/consumer_P.json` and `R/consumer_Q.json`: **PASS**. Both cold/warm contracts admitted 16/56 units, with identical maxima and projection digests; all five short/default/other-rung exclusions refused. Four real unbuffered CLI reproductions with `PYTHONIOENCODING=utf-8-sig` and reversed owner arguments emitted exact archive bytes with no BOM and empty stderr.
- `R/consumer_P.strace`: **9,887** open-family trace lines; `R/consumer_Q.strace`: **9,737**. Both have zero producer-checkout, CUDA-library or cloud-path opens.
- `R/audit_evidence.log`: **PASS**. Independently checked 206 candidate paths/modes, all 205 relocated source/JSON overlay byte comparisons, absence of cold1/codex packaging, protected fixture digest/status, exact legacy signature, denominator and raw trace contents.
- `R/pin_checks.log`: all **206 candidate hashes**, **13 implementation/test hashes**, **19 executor trace hashes**, the identical saved 209-path lists and final report/log digests checked successfully. One historical scratch command referencing `.../29b3402b-8ac3-46d1-bd49-60d3247bf77b/protected.before` returned `ENOENT` at review time; that failure is retained. The direct protected-file check in `audit_evidence.py` then confirmed the previously recorded SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3` and `verdict='unverified'`. No protected fixture mismatch was observed.

The executor's sole new repository artifact is `T/test_report_2026-12-03_track_c_r12_allocation_v1.md`, verified SHA-256 **`6f8d3d608e01229a16104c633441e14e03f76926a7f9eb983cca78f8ba24dc75`**. The 206 candidate files remain unchanged from the preflight inventory bound to the published WIP. Reviewer writes are limited to this review and R.

## Nonblocking limitations and closure boundary

- Criterion 5 accepts an evidence-based **allocation projection**, not a newly measured 15-step formal allocation or an unconditional runtime guarantee. CP2's narrowest headroom is approximately 3.97 minutes. No new H800 run or remote evidence reacquisition was performed.
- Authenticity and identity were verified against sealed local native/CPU/worker release records and pinned bytes. This review did not re-query the live platform or reopen large cloud artifacts.
- The 25 legacy failures/errors remain real, unchanged baseline results. Q's eight explicitly deselected target-import nodes are covered by the P suite; Q was not represented as the full target-runtime suite.
- Fresh operational CP2 preparation still needs its real producing checkout and structural mirror. Relocated offline admission does not authorize foreign-checkout live execution; the existing refusal remains intact.
- No spending approval or clock-v2 registration was added. `t05_spending_evidence.py` is absent from this C checkpoint. A's pending Criterion 6 measurement acceptance, F031 reconciliation, other measured criteria and the complete Ticket 05 spending decision are **not C5 blockers and are not closed here**.
- The reviewer ran the required progress self-check: this remained one bounded review, with no extra mutation loop, source edits, task-state changes or publication. The lead may now record Criterion 5 acceptance and append the closure commit while retaining the remaining open criteria.
